"""The learned inference engine: an ensemble of `LatentDynamics` members (Milestone 5).

WHY an ensemble: one context model gives a point estimate of z and of the outcome; the active
loop needs to know where the model is UNSURE. K members trained from different seeds give K
z's per object, K mass estimates and K imagined trajectories; their spread is the uncertainty
signal the disagreement and information-gain strategies steer by (no Bayesian posterior needed).

Belief (`LatentBelief`): per-member z [K, 6, z_dim] plus the experiments it was inferred from
(observations only: `EXPERIMENT_KEYS`). The experiments are kept because the info-gain strategy
re-encodes "past + one imagined experiment" to ask how z would move.

What this engine can and cannot say:
- mass: each member's impulse-response head reads a mass off its z; the estimate is the
  ensemble mean, the uncertainty the across-member std (in mass units).
- friction / elasticity: NaN. The learned model encodes them only implicitly inside z (no head
  reads them out), so it makes no explicit claim and the loop scores them as NaN.
- predictions: start from the PRE-impulse frame; each member applies the impulse with its own
  believed mass (`LatentDynamics.predict_experiment`), so a wrong mass costs error from frame 0.
  Columns 4..7 (angle, angular velocity, shape, size) are carried frozen, as in training.

Everything runs under `torch.no_grad()`; candidate scoring is batched (`predict_batch`: one
rollout per member over all candidates at once).

What the across-member spread is NOT: a posterior. Each member is a point-estimate regressor,
so on an object that was never pushed every member reads the same population-average mass off
its learned prior z, and the spread there is ~0 exactly where the uncertainty is largest. The
strategies therefore use `prior_logmass_var` (the variance of log-mass under the scene
generator) for unpushed objects and the member spread only for pushed ones (`n_pushes`).

Learned alternative (members with `logmass_var_head=True`, stage 4 of
`scripts/train_ensemble_member.py`): each member reports its OWN predictive Gaussian of
log-mass per object, learned from data, wide on a never-pushed object without being told the
mass range. The belief then also holds every member's mean and variance (`logmass_mean`,
`logmass_var`), `total_logmass_var` is the law of total variance over the equal-weight mixture
(mean of member variances + variance of member means), and `logmass_dist_after` re-encodes an
imagined experiment to ask how those distributions would move. Only the `*_learned`
strategies use these; nothing here changes what the old strategies see.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from curio.active.engines import EXPERIMENT_KEYS, Experiment
from curio.env.generator import RANGES
from curio.env.scene import MAX_OBJ, OBS_DIM
from curio.models.latent_dynamics import LatentDynamics, logmass_inputs

NO_VAR_HEAD_MESSAGE: str = (
    "strategy needs members with a learned log-mass variance head (logmass_var_head=True); "
    "these checkpoints have none: train stage 4 with configs/context_var.yaml "
    "(scripts/train_ensemble_member.py --var-steps)"
)


def prior_logmass_variance(preset: str = "train") -> float:
    """Variance of log(mass) under the scene generator's mass distribution for `preset`.

    `curio.env.generator.generate_scene` draws mass uniformly (linear, not log-uniform) on
    `RANGES[preset].mass`; for m ~ U(a, b) the moments of log m are closed form:
    E[log m] = [x log x - x]_a^b / (b - a), E[log^2 m] = [x (log^2 x - 2 log x + 2)]_a^b / (b - a).
    Train (0.5, 2.0): 0.1459 (std 0.382).
    """
    a, b = (float(v) for v in RANGES[preset].mass)
    if not 0.0 < a < b:
        raise ValueError(f"mass range must satisfy 0 < lo < hi, got {(a, b)}")

    def first(x: float) -> float:
        return x * math.log(x) - x

    def second(x: float) -> float:
        lx = math.log(x)
        return x * (lx * lx - 2.0 * lx + 2.0)

    m1 = (first(b) - first(a)) / (b - a)
    m2 = (second(b) - second(a)) / (b - a)
    return m2 - m1 * m1


PRIOR_LOGMASS_VAR: float = prior_logmass_variance("train")
"""Var[log m] of the train generator (~0.146): the "never pushed" uncertainty of one mass."""


def n_pushes(belief: LatentBelief) -> np.ndarray:
    """[MAX_OBJ] int: how many of the belief's experiments pushed each object slot."""
    out = np.zeros(MAX_OBJ, dtype=np.int64)
    for e in belief.experiments:
        out[int(np.asarray(e["action"])[0])] += 1
    return out


@dataclass(frozen=True)
class LatentBelief:
    """Belief of `LatentEnsembleEngine` about one scene."""

    z: np.ndarray
    """[K, MAX_OBJ, belief_dim] each member's z (0 on padded slots; with `mass_evidence`
    members the pooled mass evidence columns follow the encoder's z_dim)."""
    mass: np.ndarray
    """[K, MAX_OBJ] each member's believed mass (NaN on padded slots)."""
    mask: np.ndarray
    """[MAX_OBJ] bool real objects."""
    experiments: tuple[dict[str, np.ndarray], ...] = field(default=())
    """The experiments z was inferred from (observation keys only), oldest first."""
    logmass_mean: np.ndarray | None = None
    """[K, MAX_OBJ] each member's learned mean of log-mass (NaN on padding); None when the
    members have no log-mass variance head."""
    logmass_var: np.ndarray | None = None
    """[K, MAX_OBJ] each member's learned variance of log-mass (NaN on padding); None likewise."""


def _t(x: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def full_frames(post: torch.Tensor, states: torch.Tensor | None) -> torch.Tensor:
    """[B, n_frames, 6, 8] observations from post-impulse frame 0 [B, 6, 8] and predicted states
    [B, n_frames - 1, 6, 4]; columns 4..7 carried frozen from frame 0 (the model's contract)."""
    if states is None:
        return post[:, None]
    rest = post[:, None, :, 4:].expand(-1, states.shape[1], -1, -1)
    return torch.cat([post[:, None], torch.cat([states, rest], dim=-1)], dim=1)


class LatentEnsembleEngine:
    """`InferenceEngine` + `SampleEngine` over K `LatentDynamics` members.

    Members must have an impulse head (`impulse_head=True`): predicting a candidate from the
    pre-impulse state needs a believed mass. All members are put in eval mode.

    `prior_logmass_var` is the log-mass variance assigned to a never-pushed object. It is prior
    knowledge of the mass RANGE handed to the agent (the generator's train range), not learned.
    The fitted-engine strategies get the same knowledge: their spreads are normalised by the
    train-range std (`curio.active.engines.PRIOR_STD`), clipped to the train mass range, and
    they fall back to the train prior mean (`curio.models.fitted_engine.PRIOR_MEAN`); only
    their search bounds (`fitted_engine.BOUNDS`, mass 0.3-6) are wider than the train range.
    `noise_floor` is the smallest log-mass variance a pushed object is credited with, so members
    agreeing on a self-generated outcome cannot manufacture information gain.
    """

    name: str = "latent_ensemble"

    def __init__(
        self,
        members: Sequence[LatentDynamics],
        prior_logmass_var: float = PRIOR_LOGMASS_VAR,
        noise_floor: float = 1e-4,
    ) -> None:
        if len(members) < 1:
            raise ValueError("need at least one member")
        if not prior_logmass_var > 0:
            raise ValueError(f"prior_logmass_var must be > 0, got {prior_logmass_var}")
        if not 0 <= noise_floor < prior_logmass_var:
            raise ValueError(f"noise_floor must be in [0, prior_logmass_var), got {noise_floor}")
        for i, m in enumerate(members):
            if not getattr(m, "impulse_head", False):
                raise ValueError("every member needs impulse_head=True")
            head = m.inv_mass_head
            if not (torch.any(head.weight != 0) or torch.any(head.bias != 0)):
                # Zero init is the head's untrained state: mass 1.0 for every object, whatever z.
                raise ValueError(
                    f"member {i}: inv_mass_head weight and bias are all zero (untrained impulse "
                    "head; it predicts mass 1.0 for everything)"
                )
            m.eval()
        heads = [bool(getattr(m, "logmass_var_head", False)) for m in members]
        if any(heads) and not all(heads):
            raise ValueError(
                f"members mix checkpoints with and without a log-mass variance head ({heads}); "
                "train stage 4 for every member or use none"
            )
        dims = {int(m.belief_dim) for m in members}
        if len(dims) > 1:
            # Beliefs stack every member's z; members with and without the mass-evidence
            # columns (`LatentDynamics.mass_evidence`) cannot share one.
            raise ValueError(
                f"members mix z widths {sorted(dims)} (with and without mass_evidence); "
                "use members of one kind"
            )
        self.members = list(members)
        self.has_logmass_var = all(heads)
        # Used only by the old (prior-variance) strategies; the *_learned ones never read them.
        self.prior_logmass_var = float(prior_logmass_var)
        self.noise_floor = float(noise_floor)

    @classmethod
    def from_checkpoints(cls, paths: Sequence[str | Path], **kwargs: float) -> LatentEnsembleEngine:
        """Load members from `curio.train.trainer` checkpoints (one per member)."""
        from curio.train.trainer import load_checkpoint

        models = []
        for p in paths:
            model, _ = load_checkpoint(p)
            if not isinstance(model, LatentDynamics):
                raise ValueError(f"{p}: not a LatentDynamics checkpoint")
            models.append(model)
        try:
            return cls(models, **kwargs)
        except ValueError as e:
            raise ValueError(f"{e} (checkpoints: {list(map(str, paths))})") from e

    @property
    def k(self) -> int:
        return len(self.members)

    # --- belief ------------------------------------------------------------------------------

    @torch.no_grad()
    def _belief(
        self, zs: list[torch.Tensor], pre_obs: np.ndarray, mask: np.ndarray, exps: tuple
    ) -> LatentBelief:
        obs = _t(pre_obs)[None]
        m = np.asarray(mask, dtype=bool)
        mass = np.stack(
            [
                mem.mass_estimate(z, obs)[0].double().numpy()
                for mem, z in zip(self.members, zs, strict=True)
            ]
        )
        lm_mean = lm_var = None
        if self.has_logmass_var:
            if exps:
                acts = _t(np.stack([np.asarray(e["action"]) for e in exps]))[None]
                e_obs = _t(np.stack([np.asarray(e["obs"]) for e in exps]))[None]
            else:
                acts = torch.zeros(1, 0, 3)
                e_obs = torch.zeros(1, 0, 1, MAX_OBJ, OBS_DIM)
            counts = logmass_inputs(e_obs, acts, _t(m, torch.bool)[None])
            dists = [
                mem.logmass_dist(z, obs, counts) for mem, z in zip(self.members, zs, strict=True)
            ]
            mu = np.stack([d[0][0].double().numpy() for d in dists])
            var = np.stack([d[1][0].double().numpy() for d in dists])
            lm_mean = np.where(m[None], mu, np.nan)
            lm_var = np.where(m[None], var, np.nan)
        return LatentBelief(
            z=np.stack([z[0].double().numpy() for z in zs]),
            mass=np.where(m[None], mass, np.nan),
            mask=m,
            experiments=exps,
            logmass_mean=lm_mean,
            logmass_var=lm_var,
        )

    @torch.no_grad()
    def prior(
        self,
        pre_obs: np.ndarray,
        mask: np.ndarray,
        statics: np.ndarray,
        static_mask: np.ndarray,
    ) -> LatentBelief:
        mk = _t(mask, torch.bool)[None]
        return self._belief([mem.prior_z(mk) for mem in self.members], pre_obs, mask, ())

    @torch.no_grad()
    def update(self, experiments: Sequence[Experiment]) -> LatentBelief:
        if len(experiments) == 0:
            raise ValueError("update needs >= 1 experiment; use prior() before any")
        exps = tuple({k: np.asarray(e[k]) for k in EXPERIMENT_KEYS} for e in experiments)
        zs = [mem.infer_z_from_experiments(exps) for mem in self.members]
        # Masses are read with the pre-impulse shape/size columns, which every frame carries.
        return self._belief(zs, exps[0]["obs"][0], exps[0]["mask"], exps)

    # --- prediction --------------------------------------------------------------------------

    @torch.no_grad()
    def predict_batch(
        self,
        belief: LatentBelief,
        pre_obs: np.ndarray,
        mask: np.ndarray,
        statics: np.ndarray,
        static_mask: np.ndarray,
        actions: np.ndarray,
        n_frames: int,
    ) -> np.ndarray:
        """All members' predictions [K, C, n_frames, 6, 8] for actions [C, 3], one batched
        rollout per member (frame 0 = that member's post-impulse frame)."""
        if n_frames < 1:
            raise ValueError(f"n_frames must be >= 1, got {n_frames}")
        act = _t(np.asarray(actions, dtype=np.float64).reshape(-1, 3))
        c = act.shape[0]
        pre = _t(pre_obs)[None].expand(c, -1, -1)
        mk = _t(mask, torch.bool)[None].expand(c, -1)
        st = _t(statics)[None].expand(c, -1, -1)
        sm = _t(static_mask, torch.bool)[None].expand(c, -1)
        out = []
        for mem, z in zip(self.members, belief.z, strict=True):
            zz = _t(z)[None].expand(c, -1, -1)
            if n_frames == 1:
                post = mem.apply_impulse(pre, act, zz, mk)
                states = None
            else:
                post, states = mem.predict_experiment(pre, st, act, n_frames - 1, mk, sm, zz)
            out.append(full_frames(post, states).double().numpy())
        return np.stack(out)

    def predict_samples(
        self,
        belief: LatentBelief,
        pre_obs: np.ndarray,
        mask: np.ndarray,
        statics: np.ndarray,
        static_mask: np.ndarray,
        action: np.ndarray,
        n_frames: int,
    ) -> np.ndarray:
        """[K, n_frames, 6, 8]: every member's trajectory for one action."""
        a = np.asarray(action)[None]
        return self.predict_batch(belief, pre_obs, mask, statics, static_mask, a, n_frames)[:, 0]

    def predict(
        self,
        belief: LatentBelief,
        pre_obs: np.ndarray,
        mask: np.ndarray,
        statics: np.ndarray,
        static_mask: np.ndarray,
        action: np.ndarray,
        n_frames: int,
    ) -> np.ndarray:
        """Ensemble-mean trajectory [n_frames, 6, 8]."""
        roll = self.predict_samples(belief, pre_obs, mask, statics, static_mask, action, n_frames)
        return roll.mean(axis=0)

    # --- explicit properties -----------------------------------------------------------------

    def samples(self, belief: LatentBelief) -> np.ndarray:
        """[K, 6, z_dim] member z's (the `SampleEngine` latents)."""
        return belief.z.copy()

    def property_estimate(self, belief: LatentBelief) -> np.ndarray:
        """[6, 3]: ensemble-mean mass; friction / elasticity NaN (no explicit estimate); padded
        slots 0."""
        out = np.full((MAX_OBJ, 3), np.nan)
        out[:, 0] = np.nanmean(np.where(belief.mask[None], belief.mass, 0.0), axis=0)
        out[~belief.mask] = 0.0
        return out

    def uncertainty(self, belief: LatentBelief) -> np.ndarray:
        """[6, 3]: across-member std of mass (0 when K = 1); NaN for friction / elasticity."""
        out = np.full((MAX_OBJ, 3), np.nan)
        out[:, 0] = np.where(belief.mask, belief.mass, 0.0).std(axis=0)
        out[~belief.mask] = 0.0
        return out

    # --- learned log-mass distribution -------------------------------------------------------

    def learned_logmass(self, belief: LatentBelief) -> tuple[np.ndarray, np.ndarray]:
        """(mean [K, MAX_OBJ], var [K, MAX_OBJ]) of every member's learned log-mass Gaussian.
        Raises a RuntimeError naming the fix when the members have no variance head."""
        if belief.logmass_mean is None or belief.logmass_var is None:
            raise RuntimeError(NO_VAR_HEAD_MESSAGE)
        return belief.logmass_mean, belief.logmass_var

    def total_logmass_var(self, belief: LatentBelief) -> np.ndarray:
        """[MAX_OBJ] total predictive variance of log-mass, 0 on padding: the law of total
        variance over the equal-weight mixture of the K member Gaussians,
        V = mean_k var_k + (1/K) sum_k (mean_k - mean_bar)^2 (unidentified/aleatoric part +
        epistemic part). No prior is handed in: a never-pushed object is wide only if the
        heads learned so.

        Caveat (kept as specified so every consumer uses one definition): the head's target is
        noise-free, so var_k estimates member k's OWN squared error, which already contains its
        disagreement with the others; as the predictive variance of the mixture mean this V is
        then 2 Var_k(mean_k) too wide. That is negligible on never-pushed objects (member means
        agree to ~0.016 std) and over-disperses pushed ones; `scripts/check_logmass_var.py`
        reports the mixture-mean error variance mean_k var_k - Var_k(mean_k) beside it."""
        mean, var = self.learned_logmass(belief)
        tot = var.mean(axis=0) + mean.var(axis=0)
        return np.where(belief.mask, tot, 0.0)

    # --- imagined context (info gain) --------------------------------------------------------

    def _after_inputs(
        self,
        belief: LatentBelief,
        imagined_obs: np.ndarray,
        actions: np.ndarray,
        horizon: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(experiments obs [N, E+1, H, 6, 8], actions [N, E+1, 3], mask [N, 6]): the belief's
        experiments plus imagined experiment n, for a batched re-encode (see `log_mass_after`)."""
        n = imagined_obs.shape[0]
        past = belief.experiments
        if horizon is None:
            horizon = imagined_obs.shape[1]
            lengths = {np.asarray(e["obs"]).shape[0] for e in past}
            if lengths and lengths != {horizon}:
                raise ValueError(
                    f"imagined experiments have {horizon} frames but the stored ones have "
                    f"{sorted(lengths)}; imagine full-length experiments (set the strategy "
                    "horizon to the loop's n_frames)"
                )
        img = _t(imagined_obs[:, :horizon])[:, None]  # [N, 1, H, 6, 8]
        img_a = _t(actions)[:, None]
        if past:
            p_obs = _t(np.stack([e["obs"][:horizon] for e in past]))[None].expand(n, -1, -1, -1, -1)
            p_act = _t(np.stack([e["action"] for e in past]))[None].expand(n, -1, -1)
            obs = torch.cat([p_obs, img], dim=1)
            act = torch.cat([p_act, img_a], dim=1)
        else:
            obs, act = img, img_a
        mk = _t(belief.mask, torch.bool)[None].expand(n, -1)
        return obs, act, mk

    @torch.no_grad()
    def log_mass_after(
        self,
        belief: LatentBelief,
        statics: np.ndarray,
        static_mask: np.ndarray,
        imagined_obs: np.ndarray,
        actions: np.ndarray,
        horizon: int | None = None,
    ) -> np.ndarray:
        """log-mass [K_enc, N, 6] each member j would believe after the belief's experiments
        PLUS imagined experiment n (`imagined_obs` [N, F, 6, 8], `actions` [N, 3]).

        `horizon=None` (what `EnsembleInfoGainStrategy` uses): nothing is truncated, so the
        "after" belief extends the belief the loop actually holds; the imagined experiments must
        then have as many frames as the stored ones (the encoder needs a common T) or this
        raises. An int truncates every experiment to its first `horizon` frames (the naive
        strategy's behaviour, which compares against `log_mass_now(belief, horizon)`).
        One encoder call per member, batch N.
        """
        n = imagined_obs.shape[0]
        obs, act, mk = self._after_inputs(belief, imagined_obs, actions, horizon)
        st = _t(statics)[None].expand(n, -1, -1)
        sm = _t(static_mask, torch.bool)[None].expand(n, -1)
        out = []
        for mem in self.members:
            z = mem.infer_z(obs, act, st, mk, sm)
            out.append(torch.log(mem.mass_estimate(z, obs[:, 0, 0])).double().numpy())
        return np.stack(out)

    @torch.no_grad()
    def logmass_dist_after(
        self,
        belief: LatentBelief,
        statics: np.ndarray,
        static_mask: np.ndarray,
        imagined_obs: np.ndarray,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """(mean [K_enc, N, 6], var [K_enc, N, 6]) of the learned log-mass Gaussian each member
        j would hold after the belief's experiments PLUS imagined experiment n (`imagined_obs`
        [N, F, 6, 8], full-length like the stored ones; `actions` [N, 3]). The push counts
        include the imagined push, so the head sees that object pushed once more. One encoder
        call per member, batch N. Padded slots hold whatever the head outputs; callers mask."""
        if not self.has_logmass_var:
            raise RuntimeError(NO_VAR_HEAD_MESSAGE)
        n = imagined_obs.shape[0]
        obs, act, mk = self._after_inputs(belief, imagined_obs, actions, None)
        st = _t(statics)[None].expand(n, -1, -1)
        sm = _t(static_mask, torch.bool)[None].expand(n, -1)
        counts = logmass_inputs(obs, act, mk)
        means, variances = [], []
        for mem in self.members:
            z = mem.infer_z(obs, act, st, mk, sm)
            mean, var = mem.logmass_dist(z, obs[:, 0, 0], counts)
            means.append(mean.double().numpy())
            variances.append(var.double().numpy())
        return np.stack(means), np.stack(variances)

    @torch.no_grad()
    def log_mass_now(self, belief: LatentBelief, horizon: int | None = None) -> np.ndarray:
        """log-mass [K, 6] of the belief (0 on padded slots).

        `horizon=None`: the belief's own masses, i.e. what the loop holds. An int re-encodes
        with every experiment truncated to `horizon` frames (kept only for the naive info-gain
        strategy, whose "before" must match its truncated "after")."""
        if horizon is None or not belief.experiments:
            return np.log(np.where(belief.mask[None], belief.mass, 1.0))
        exps = [{**e, "obs": e["obs"][:horizon]} for e in belief.experiments]
        pre = _t(exps[0]["obs"][0])[None]
        return np.stack(
            [
                torch.log(mem.mass_estimate(mem.infer_z_from_experiments(exps), pre))[0]
                .double()
                .numpy()
                for mem in self.members
            ]
        )
