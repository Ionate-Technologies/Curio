"""Experiment selection with the learned ensemble (`LatentEnsembleEngine`), batched.

Same `Strategy` protocol as `curio.active.strategies`; they need `context.engine` to be a
`LatentEnsembleEngine` and `context.belief` its `LatentBelief`. Like every strategy they see
only observations, the engine and its belief (`ExperimentContext` has no hidden labels and no
simulator handle).

- `EnsembleDisagreementStrategy` (Pathak et al. 2019): prefer the candidate whose outcome the
  members disagree on most. Uncertainty about the OUTCOME, whatever its cause.
- `EnsembleInfoGainStrategy` (Curio's bet, the cheap version): prefer the candidate whose
  imagined outcome, fed back to the context encoders as one more experiment, is expected to
  make the members AGREE most on the hidden properties (here: log-mass, the one property the
  model reads out explicitly). Uncertainty about the PROPERTIES.

Why they differ: members can disagree on a chaotic pile-up whose outcome says little about any
property (disagreement is drawn to it, info gain is not), and can agree on an outcome while
disagreeing on a mass that the experiment would expose (info gain is drawn to it).
"""

from __future__ import annotations

import numpy as np

from curio.active.learned import LatentEnsembleEngine
from curio.active.strategies import ExperimentContext, _argmax_ties, _check_candidates


def _engine(context: ExperimentContext) -> LatentEnsembleEngine:
    if not isinstance(context.engine, LatentEnsembleEngine):
        raise ValueError("this strategy needs a LatentEnsembleEngine as context.engine")
    return context.engine


class EnsembleDisagreementStrategy:
    """argmax over candidates of the across-member variance of predicted positions.

    score(a) = mean over real objects and frames 0..horizon-1 of sum_{x,y} Var_k[pos_k(a)]
    (px^2). Frame 0 already differs between members that disagree on the pushed mass, so a
    push on a mass-uncertain object scores from the start. Cost per round: K batched rollouts
    of `horizon` steps over all C candidates.
    """

    name: str = "disagreement"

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


class EnsembleInfoGainStrategy:
    """Expected shrinkage of the across-member spread of log-mass, from imagined experiments.

    For candidate a:
    1. each member k imagines the outcome y_k(a) (`horizon` frames from the pre-impulse state,
       with its own believed mass);
    2. for each k, every member j re-encodes the scene from past experiments + (a, y_k(a)) and
       reads its log-mass; S_after(k) = sum over real objects of Var_j[log m_j];
    3. score(a) = S_now - mean_k S_after(k), with S_now the same spread from the past
       experiments alone (all experiments truncated to `horizon` frames in both, so the two
       are measured identically).

    A candidate whose imagined outcome does not move any member's z scores exactly 0; one that
    makes members converge scores > 0; one that makes them diverge < 0. Log-mass rather than z:
    the members' z spaces are not aligned (each is only meaningful to its own dynamics model),
    while mass is a common physical unit. Friction and elasticity therefore count only insofar
    as they are entangled with the mass read-out: a known limitation.

    Cost per round: K rollouts of `horizon` steps over M candidates + K * K encoder calls of
    batch M (M = `max_candidates`; a fixed-seed subsample of the pool when the pool is bigger,
    the unscored rest get -inf).
    """

    name: str = "info_gain"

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
