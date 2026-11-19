"""Experiment selection with the learned ensemble (`LatentEnsembleEngine`), batched.

Same `Strategy` protocol as `curio.active.strategies`; they need `context.engine` to be a
`LatentEnsembleEngine` and `context.belief` its `LatentBelief`. Like every strategy they see
only observations, the engine and its belief (`ExperimentContext` has no hidden labels and no
simulator handle).

Per-object log-mass uncertainty (`logmass_variance`): the ensemble's members are point-estimate
regressors, so on a never-pushed object they all read the same population-average mass off
their learned prior z and their spread is ~0 exactly where the uncertainty is largest. A
never-pushed object is therefore given the generator's prior variance of log-mass
(`engine.prior_logmass_var`, knowledge of the mass RANGE handed to the agent); a pushed one the
across-member variance, floored at `engine.noise_floor`.

- `EnsembleDisagreementStrategy`: prefer the candidate pushing the object whose mass is most
  uncertain (by the above), with a small, magnitude-free bonus for early outcome disagreement.
- `EnsembleInfoGainStrategy` (Curio's bet, the cheap version): prefer the candidate whose
  imagined outcome, fed back to the context encoders as one more experiment, is expected to
  shrink the summed per-object log-mass variance most.
- `NaiveEnsembleDisagreementStrategy`, `NaiveEnsembleInfoGainStrategy`: the original versions,
  which score by across-member spread alone. Kept as the negative result they produced (both
  lost to random): see their docstrings for why.
- `LearnedDisagreementStrategy`, `LearnedInfoGainStrategy` (`*_learned`): the same two scores
  built ONLY on each member's learned predictive log-mass Gaussian (members with
  `logmass_var_head=True`), total variance = mean of member variances + variance of member
  means. No prior variance or noise floor is handed to them. The strategies read no push count
  themselves, but the head they read DOES take the object's push count and a has-reference
  flag as inputs (next to z), and in distribution its variance is mostly a function of those:
  within a fixed (count, reference, budget) cell its std varies by only ~15-20% and tracks the
  real error weakly (Spearman ~0.1). So on the train range both reduce to "push the least-pushed
  object" until every object has been pushed, like `heuristic`; the driver records how often
  each pick was a least-pushed object (`frac_least_pushed`) so this can be checked per run.
"""

from __future__ import annotations

import numpy as np

from curio.active.learned import LatentBelief, LatentEnsembleEngine, n_pushes
from curio.active.strategies import ExperimentContext, _argmax_ties, _check_candidates
from curio.env.scene import T


def _engine(context: ExperimentContext) -> LatentEnsembleEngine:
    if not isinstance(context.engine, LatentEnsembleEngine):
        raise ValueError("this strategy needs a LatentEnsembleEngine as context.engine")
    return context.engine


def logmass_variance(engine: LatentEnsembleEngine, belief: LatentBelief) -> np.ndarray:
    """[MAX_OBJ] per-object log-mass variance: `engine.prior_logmass_var` if never pushed, else
    max(across-member variance of the belief's log-mass, `engine.noise_floor`); 0 on padding."""
    var = np.log(np.where(belief.mask[None], belief.mass, 1.0)).var(axis=0)
    out = np.where(
        n_pushes(belief) > 0, np.maximum(var, engine.noise_floor), engine.prior_logmass_var
    )
    return np.where(belief.mask, out, 0.0)


class EnsembleDisagreementStrategy:
    """Push the object whose mass is most uncertain; break ties by early outcome disagreement.

    score(a) = u[o(a)] + secondary_weight * D(a), with o(a) the pushed object, u =
    `logmass_variance` (prior variance if never pushed, member variance if pushed) and

        D(a) = sum over real objects of mean over frames 1..early_frames of Var_k[pos_k(a)]
               / (mean over members and those frames of |pos_k(a)[o(a)] - pos_pre[o(a)]|^2 + eps)

    WHY this form: u carries no impulse scale at all (two pushes of one object with different
    |J| score the same primary term). D is the outcome disagreement of ALL objects in the first
    few frames, so a push that would expose something through an early collision still gets
    credit; dividing by the pushed object's own squared displacement removes the |J|^2 (and
    1/m^2) scale of a raw px^2 variance, and stopping at early frames keeps late chaotic
    divergence (which says little about any property) out. `eps` (px^2) keeps a near-zero push
    from blowing the normaliser up. Cost: K batched rollouts of `early_frames + 1` frames over
    all C candidates.
    """

    name: str = "disagreement"

    def __init__(
        self, secondary_weight: float = 0.1, early_frames: int = 5, eps: float = 1.0
    ) -> None:
        if early_frames < 1:
            raise ValueError(f"early_frames must be >= 1, got {early_frames}")
        if secondary_weight < 0 or eps <= 0:
            raise ValueError("need secondary_weight >= 0 and eps > 0")
        self.secondary_weight = secondary_weight
        self.early_frames = early_frames
        self.eps = eps

    def primary(self, candidates: np.ndarray, context: ExperimentContext) -> np.ndarray:
        """[C] log-mass variance of each candidate's pushed object (magnitude-free)."""
        _check_candidates(candidates)
        u = logmass_variance(_engine(context), context.belief)
        return u[candidates[:, 0].astype(np.int64)]

    def secondary(self, candidates: np.ndarray, context: ExperimentContext) -> np.ndarray:
        """[C] early-frame member disagreement of all real objects, scale-normalised (D above)."""
        _check_candidates(candidates)
        roll = _engine(context).predict_batch(
            context.belief,
            context.obs0,
            context.mask,
            context.statics,
            context.static_mask,
            candidates,
            self.early_frames + 1,
        )  # [K, C, F, 6, 8]
        pos = roll[:, :, 1:, :, :2]  # frames 1..early_frames
        var = pos[:, :, :, context.mask].var(axis=0).sum(axis=-1).sum(axis=-1).mean(axis=-1)
        obj = candidates[:, 0].astype(np.int64)
        pushed = pos[:, np.arange(len(obj)), :, obj]  # [C, K, F, 2]
        disp = pushed - np.asarray(context.obs0)[obj, None, None, :2]
        msd = (disp**2).sum(axis=-1).mean(axis=(1, 2))
        return var / (msd + self.eps)

    def scores(self, candidates: np.ndarray, context: ExperimentContext) -> np.ndarray:
        out = self.primary(candidates, context)
        if self.secondary_weight > 0:
            out = out + self.secondary_weight * self.secondary(candidates, context)
        return out

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        return _argmax_ties(self.scores(candidates, context), rng)


class EnsembleInfoGainStrategy:
    """Expected reduction of summed per-object log-mass variance, from imagined experiments.

    For candidate a pushing object o(a):
    1. each member k imagines the outcome y_k(a) (`horizon` frames from the pre-impulse state,
       with its own believed mass; `horizon` must equal the stored experiments' length);
    2. for each k, every member j re-encodes the scene from ALL past experiments + (a, y_k(a))
       and reads its log-mass;
    3. v_after[a, o] = prior variance if o is still unpushed (pushed neither before nor by a),
       else mean over k of max(Var_j[log m_j[o]], noise_floor);
    4. score(a) = sum over real objects of (v_now[o] - v_after[a, o]), v_now = `logmass_variance`
       of the belief the loop holds.

    So the first push of an object is credited with prior_var minus the variance the members
    are left with, which is what the naive version got backwards (see
    `NaiveEnsembleInfoGainStrategy`). Log-mass rather than z: the members' z spaces are not
    aligned, mass is a common physical unit; friction and elasticity count only insofar as they
    are entangled with the mass read-out (a known limitation).

    Cost per round: K rollouts of `horizon` steps over M candidates + K encoder calls of batch
    K * M over (past + 1) full-length experiments (M = `max_candidates`; a fixed-seed subsample
    of the pool when the pool is bigger, the unscored rest get -inf).
    """

    name: str = "info_gain"

    def __init__(self, horizon: int = T, max_candidates: int = 16) -> None:
        if horizon < 2:
            raise ValueError(f"horizon must be >= 2, got {horizon}")
        if max_candidates < 1:
            raise ValueError(f"max_candidates must be >= 1, got {max_candidates}")
        self.horizon = horizon
        self.max_candidates = max_candidates

    def _subset(self, n: int) -> np.ndarray:
        if n <= self.max_candidates:
            return np.arange(n)
        return np.sort(np.random.default_rng(0).choice(n, self.max_candidates, replace=False))

    def scores(self, candidates: np.ndarray, context: ExperimentContext) -> np.ndarray:
        n = _check_candidates(candidates)
        eng = _engine(context)
        idx = self._subset(n)
        cand = candidates[idx]
        belief = context.belief
        m = context.mask
        lengths = {np.asarray(e["obs"]).shape[0] for e in belief.experiments}
        if lengths and lengths != {self.horizon}:
            raise ValueError(
                f"info_gain horizon {self.horizon} != stored experiment length {sorted(lengths)}"
                "; set horizon to the loop's n_frames (past experiments are not truncated)"
            )
        roll = eng.predict_batch(
            belief, context.obs0, m, context.statics, context.static_mask, cand, self.horizon
        )  # [K, M, H, 6, 8]
        k, mm = roll.shape[:2]
        imagined = roll.reshape(k * mm, *roll.shape[2:]).astype(np.float32)
        acts = np.tile(cand, (k, 1))
        after = eng.log_mass_after(
            belief, context.statics, context.static_mask, imagined, acts
        )  # [K_enc, K * M, 6]
        var_after = np.maximum(after.var(axis=0), eng.noise_floor).reshape(k, mm, -1).mean(0)
        pushed_after = n_pushes(belief)[None] > 0  # [1, 6] -> [M, 6]
        pushed_after = pushed_after | (np.arange(m.size)[None] == cand[:, :1].astype(np.int64))
        v_after = np.where(pushed_after, var_after, eng.prior_logmass_var)
        v_now = logmass_variance(eng, belief)
        out = np.full(n, -np.inf)
        out[idx] = (v_now[None, m] - v_after[:, m]).sum(axis=-1)
        return out

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        return _argmax_ties(self.scores(candidates, context), rng)


class NaiveEnsembleDisagreementStrategy:
    """ORIGINAL disagreement (negative result): argmax of across-member position variance.

    Fails because the members agree on never-pushed objects (all read the same prior mass), so
    it steers towards already-pushed ones, and because raw px^2 variance scales with |J|^2 and
    1/m^2 and is dominated by late chaotic frames rather than by what a push identifies.

    score(a) = mean over real objects and frames 0..horizon-1 of sum_{x,y} Var_k[pos_k(a)].
    """

    name: str = "disagreement_naive"

    def __init__(self, horizon: int = 30) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon = horizon

    def scores(self, candidates: np.ndarray, context: ExperimentContext) -> np.ndarray:
        _check_candidates(candidates)
        eng = _engine(context)
        roll = eng.predict_batch(
            context.belief,
            context.obs0,
            context.mask,
            context.statics,
            context.static_mask,
            candidates,
            self.horizon,
        )  # [K, C, H, 6, 8]
        pos = roll[:, :, :, context.mask, :2]
        return pos.var(axis=0).sum(axis=-1).mean(axis=(1, 2))

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        return _argmax_ties(self.scores(candidates, context), rng)


class NaiveEnsembleInfoGainStrategy:
    """ORIGINAL info gain (negative result): shrinkage of across-member log-mass variance.

    Fails because the members agree on never-pushed objects (S_now ~ 0 there) and an imagined
    push makes their posteriors differ, so the FIRST push of an object scores negative; it also
    truncates past experiments to `horizon` frames and re-encodes, so it scores a different
    belief than the loop holds.

    score(a) = S_now - mean_k S_after(k), S = sum over real objects of Var_j[log m_j], all
    experiments truncated to `horizon` frames in both. Unscored candidates (beyond
    `max_candidates`, fixed-seed subsample) get -inf.
    """

    name: str = "info_gain_naive"

    def __init__(self, horizon: int = 50, max_candidates: int = 64) -> None:
        if horizon < 2:
            raise ValueError(f"horizon must be >= 2, got {horizon}")
        if max_candidates < 1:
            raise ValueError(f"max_candidates must be >= 1, got {max_candidates}")
        self.horizon = horizon
        self.max_candidates = max_candidates

    def _subset(self, n: int) -> np.ndarray:
        if n <= self.max_candidates:
            return np.arange(n)
        return np.sort(np.random.default_rng(0).choice(n, self.max_candidates, replace=False))

    def scores(self, candidates: np.ndarray, context: ExperimentContext) -> np.ndarray:
        n = _check_candidates(candidates)
        eng = _engine(context)
        idx = self._subset(n)
        cand = candidates[idx]
        belief = context.belief
        m = context.mask
        roll = eng.predict_batch(
            belief, context.obs0, m, context.statics, context.static_mask, cand, self.horizon
        )  # [K, M, H, 6, 8]
        k, mm = roll.shape[:2]
        imagined = roll.reshape(k * mm, *roll.shape[2:]).astype(np.float32)
        acts = np.tile(cand, (k, 1))
        after = eng.log_mass_after(
            belief, context.statics, context.static_mask, imagined, acts, self.horizon
        )  # [K_enc, K * M, 6]
        s_after = after[:, :, m].var(axis=0).sum(axis=-1).reshape(k, mm).mean(axis=0)
        s_now = float(eng.log_mass_now(belief, self.horizon)[:, m].var(axis=0).sum())
        out = np.full(n, -np.inf)
        out[idx] = s_now - s_after
        return out

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        return _argmax_ties(self.scores(candidates, context), rng)


class LearnedDisagreementStrategy(EnsembleDisagreementStrategy):
    """`disagreement` with the LEARNED total log-mass variance as its primary term.

    score(a) = V_now[o(a)] + secondary_weight * D(a), V_now = `engine.total_logmass_var`
    (mean of the members' learned variances + variance of their means) and D the inherited
    early-frame outcome disagreement. No prior variance or noise floor enters: a never-pushed
    object ranks first only if the members' heads learned that it is uncertain (the heads see
    the push count and a has-reference flag as inputs, so in practice they did, mostly from
    those counts; see the module docstring).
    Needs members with `logmass_var_head=True` (raises a RuntimeError naming the fix if not).
    `secondary_weight=0` is the "learned variance only" ablation.
    """

    name: str = "disagreement_learned"

    def primary(self, candidates: np.ndarray, context: ExperimentContext) -> np.ndarray:
        """[C] learned total log-mass variance of each candidate's pushed object."""
        _check_candidates(candidates)
        v = _engine(context).total_logmass_var(context.belief)
        return v[candidates[:, 0].astype(np.int64)]


class LearnedInfoGainStrategy(EnsembleInfoGainStrategy):
    """Expected entropy reduction of the LEARNED per-object log-mass Gaussians.

    For candidate a (same horizon = the loop's n_frames, `max_candidates` fixed-seed subset and
    -inf for unscored candidates as `info_gain`):
    1. each member k imagines the outcome y_k(a) (`predict_batch`, its own believed mass);
    2. every member j re-encodes past experiments + (a, y_k(a)) and its head reports a log-mass
       Gaussian (mu_j, var_j) per object (`engine.logmass_dist_after`; the push counts include
       the imagined push);
    3. V_after(a, k)[o] = mean_j var_j[o] + Var_j mu_j[o] (law of total variance);
    4. EIG(a) = sum over real o of 0.5 * (log V_now[o] - mean_k log V_after(a, k)[o]),
       V_now = `engine.total_logmass_var(belief)`.

    Step 4 is the Gaussian entropy reduction. Every variance is >= exp(LV_MIN) by construction
    of the head, so no floor is added. Neighbours hit in the imagined collision are credited by
    whatever the heads learned from collision evidence in z. Known limits: the outcomes are
    self-generated, so the "after" member means agree more than they would on real data and
    V_after is dominated by the learned per-member variance (the intent), but a push that would
    reveal model error is not rewarded; and since that variance is set mostly by the push counts
    after the imagined push, the score separates OBJECTS far more than impulses on one object
    (in-distribution probes: EIG spread ~0.04 within an object vs ~0.16 between objects).
    Needs members with `logmass_var_head=True`.
    """

    name: str = "info_gain_learned"

    def scores(self, candidates: np.ndarray, context: ExperimentContext) -> np.ndarray:
        n = _check_candidates(candidates)
        eng = _engine(context)
        belief = context.belief
        v_now = eng.total_logmass_var(belief)  # raises first on checkpoints without the head
        idx = self._subset(n)
        cand = candidates[idx]
        m = context.mask
        lengths = {np.asarray(e["obs"]).shape[0] for e in belief.experiments}
        if lengths and lengths != {self.horizon}:
            raise ValueError(
                f"info_gain_learned horizon {self.horizon} != stored experiment length "
                f"{sorted(lengths)}; set horizon to the loop's n_frames"
            )
        roll = eng.predict_batch(
            belief, context.obs0, m, context.statics, context.static_mask, cand, self.horizon
        )  # [K, M, H, 6, 8]
        k, mm = roll.shape[:2]
        imagined = roll.reshape(k * mm, *roll.shape[2:]).astype(np.float32)
        acts = np.tile(cand, (k, 1))
        mu, var = eng.logmass_dist_after(
            belief, context.statics, context.static_mask, imagined, acts
        )  # [K_enc, K * M, 6] each
        v_after = (var.mean(axis=0) + mu.var(axis=0)).reshape(k, mm, -1)  # [K, M, 6]
        log_after = np.log(v_after[:, :, m]).mean(axis=0)  # [M, n_real]
        out = np.full(n, -np.inf)
        out[idx] = 0.5 * (np.log(v_now[m])[None] - log_after).sum(axis=-1)
        return out
