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
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from curio.active.engines import EXPERIMENT_KEYS, Experiment
from curio.env.scene import MAX_OBJ
from curio.models.latent_dynamics import LatentDynamics


@dataclass(frozen=True)
class LatentBelief:
    """Belief of `LatentEnsembleEngine` about one scene."""

    z: np.ndarray
    """[K, MAX_OBJ, z_dim] each member's z (0 on padded slots)."""
    mass: np.ndarray
    """[K, MAX_OBJ] each member's believed mass (NaN on padded slots)."""
    mask: np.ndarray
    """[MAX_OBJ] bool real objects."""
    experiments: tuple[dict[str, np.ndarray], ...] = field(default=())
    """The experiments z was inferred from (observation keys only), oldest first."""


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
    """

    name: str = "latent_ensemble"

    def __init__(self, members: Sequence[LatentDynamics]) -> None:
        if len(members) < 1:
            raise ValueError("need at least one member")
        for m in members:
            if not getattr(m, "impulse_head", False):
                raise ValueError("every member needs impulse_head=True")
            m.eval()
        self.members = list(members)

    @classmethod
    def from_checkpoints(cls, paths: Sequence[str | Path]) -> LatentEnsembleEngine:
        """Load members from `curio.train.trainer` checkpoints (one per member)."""
        from curio.train.trainer import load_checkpoint

        models = []
        for p in paths:
            model, _ = load_checkpoint(p)
            if not isinstance(model, LatentDynamics):
                raise ValueError(f"{p}: not a LatentDynamics checkpoint")
            models.append(model)
        return cls(models)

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
        return LatentBelief(
            z=np.stack([z[0].double().numpy() for z in zs]),
            mass=np.where(m[None], mass, np.nan),
            mask=m,
            experiments=exps,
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

    # --- imagined context (info gain) --------------------------------------------------------

    @torch.no_grad()
    def log_mass_after(
        self,
        belief: LatentBelief,
        statics: np.ndarray,
        static_mask: np.ndarray,
        imagined_obs: np.ndarray,
        actions: np.ndarray,
        horizon: int,
    ) -> np.ndarray:
        """log-mass [K_enc, N, 6] each member j would believe after the belief's experiments
        PLUS imagined experiment n (`imagined_obs` [N, horizon, 6, 8], `actions` [N, 3]).

        All experiments are truncated to their first `horizon` frames so past and imagined
        ones share one tensor (the encoder needs a common T); `log_mass_now` uses the same
        truncation, so "before" and "after" are measured identically. One encoder call per
        member, batch N.
        """
        n = imagined_obs.shape[0]
        mask = belief.mask
        past = belief.experiments
        img = _t(imagined_obs[:, :horizon])[:, None]  # [N, 1, H, 6, 8]
        img_a = _t(actions)[:, None]
        if past:
            p_obs = _t(np.stack([e["obs"][:horizon] for e in past]))[None].expand(n, -1, -1, -1, -1)
            p_act = _t(np.stack([e["action"] for e in past]))[None].expand(n, -1, -1)
            obs = torch.cat([p_obs, img], dim=1)
            act = torch.cat([p_act, img_a], dim=1)
        else:
            obs, act = img, img_a
        st = _t(statics)[None].expand(n, -1, -1)
        sm = _t(static_mask, torch.bool)[None].expand(n, -1)
        mk = _t(mask, torch.bool)[None].expand(n, -1)
        out = []
        for mem in self.members:
            z = mem.infer_z(obs, act, st, mk, sm)
            out.append(torch.log(mem.mass_estimate(z, obs[:, 0, 0])).double().numpy())
        return np.stack(out)

    @torch.no_grad()
    def log_mass_now(self, belief: LatentBelief, horizon: int) -> np.ndarray:
        """log-mass [K, 6] of the belief, re-encoded with experiments truncated to `horizon`
        frames (the prior's own masses when there is no experiment yet)."""
        if not belief.experiments:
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
