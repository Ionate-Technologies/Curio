"""Inference engines: the agent's model of the world, as seen by the active loop.

WHY an abstraction: the active loop and the strategies must work the same whether the agent's
model is the fitted true simulator (available today) or the learned ensemble + context encoder
(Milestones 4-5). Everything the loop needs from a model is four questions:

- `prior(...)` / `update(...)`: what do I believe about this scene before / after these
  experiments? The belief is opaque to the loop (a fit result, a latent z, ...).
- `predict(belief, pre_obs, ..., action, n_frames)`: what will happen if I run `action`?
- `property_estimate(belief)`: my explicit guess of the hidden properties [6, 3] (None for
  models without explicit properties; the loop then scores property recovery as NaN).
- `uncertainty(belief)`: per-object, per-property spread [6, 3] (None if the model cannot say).

An engine never receives the `Scene`, the simulator or hidden labels. Experiments reach it as
dicts holding only `obs`, `action`, `mask`, `statics`, `static_mask` (`EXPERIMENT_KEYS`).

The pre-impulse observation
---------------------------
`predict` starts from the scene's PRE-impulse observed state `pre_obs` [6, 8]: positions,
velocities, angles, shapes and sizes at t = 0 before any push (`observe_scene` = frame 0 of
`simulate(scene, None, n_frames=1)`). It holds no hidden property, and an experimenter can always
look at the scene before touching it. The engine itself must turn it into the post-impulse frame
0: v(0) = v_pre + J / m for the pushed object, which needs the believed mass, so a wrong mass
belief shows up in every prediction from frame 0 on.

Engines that can draw K belief samples (property hypotheses for the fitted engine, ensemble
members or z samples for a learned model) also implement `SampleEngine`; the generic
disagreement and information-gain strategies need only that.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from curio.env.actions import Action
from curio.env.generator import RANGES
from curio.env.scene import MAX_OBJ, Scene
from curio.env.simulate import simulate
from curio.models.fitted_engine import (
    BOUNDS,
    PRIOR_MEAN,
    FitConfig,
    FitResult,
    fit_scene,
    rollout_hidden,
)

EXPERIMENT_KEYS: tuple[str, ...] = ("obs", "action", "mask", "statics", "static_mask")
"""The only keys an engine ever sees in an experiment (no `hidden`, no seed)."""

Experiment = Mapping[str, np.ndarray]

_TRAIN = RANGES["train"]
PRIOR_STD: np.ndarray = np.array(
    [(hi - lo) / np.sqrt(12.0) for lo, hi in (_TRAIN.mass, _TRAIN.friction, _TRAIN.elasticity)]
)
"""Std of the uniform train prior per property: the "knows nothing" spread, used to normalise
uncertainties so that 1 means "no information" for every property."""


def observe_scene(scene: Scene) -> dict[str, np.ndarray]:
    """The scene as an experimenter sees it before any experiment (no hidden properties).

    Returns `pre_obs` [6, 8] (frame 0 of an action-free simulation: nothing has been stepped,
    so this is exactly the initial state), `mask`, `statics`, `static_mask`. Called by the loop,
    which holds the `Scene`; strategies and engines only ever get this dict.
    """
    tr = simulate(scene, None, n_frames=1)
    return {
        "pre_obs": tr.obs[0].copy(),
        "mask": tr.mask.copy(),
        "statics": tr.statics.copy(),
        "static_mask": tr.static_mask.copy(),
    }


def post_impulse_frame(pre_obs: np.ndarray, action: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Frame 0 after `action` under believed `mass` [6]: v += J / m on the pushed object."""
    out = np.array(pre_obs, dtype=np.float64)
    a = Action.from_array(np.asarray(action, dtype=np.float64))
    if a.object_id >= 0:
        out[a.object_id, 2:4] += np.asarray(a.impulse) / float(mass[a.object_id])
    return out


@runtime_checkable
class InferenceEngine(Protocol):
    """What the active loop and the model-based strategies may ask of the agent's model."""

    name: str

    def prior(
        self,
        pre_obs: np.ndarray,
        mask: np.ndarray,
        statics: np.ndarray,
        static_mask: np.ndarray,
    ) -> Any:
        """Belief before any experiment in this scene."""
        ...

    def update(self, experiments: Sequence[Experiment]) -> Any:
        """Belief after `experiments` (all of them, oldest first; >= 1)."""
        ...

    def predict(
        self,
        belief: Any,
        pre_obs: np.ndarray,
        mask: np.ndarray,
        statics: np.ndarray,
        static_mask: np.ndarray,
        action: np.ndarray,
        n_frames: int,
    ) -> np.ndarray:
        """Predicted observations [n_frames, 6, 8] of running `action` (frame 0 post-impulse)."""
        ...

    def property_estimate(self, belief: Any) -> np.ndarray | None:
        """Hidden properties [6, 3] (mass, friction, elasticity), or None."""
        ...

    def uncertainty(self, belief: Any) -> np.ndarray | None:
        """Spread [6, 3] in property units (0 in padded slots), or None."""
        ...


@runtime_checkable
class SampleEngine(InferenceEngine, Protocol):
    """An engine whose belief can be represented by K samples (particles, ensemble members).

    `samples` returns [K, 6, D] per-object latent values of each sample (properties for the
    fitted engine, z for a learned model) and `predict_samples` the rollout of each sample
    [K, n_frames, 6, 8]; sample k of both must correspond.
    """

    def samples(self, belief: Any) -> np.ndarray: ...

    def predict_samples(
        self,
        belief: Any,
        pre_obs: np.ndarray,
        mask: np.ndarray,
        statics: np.ndarray,
        static_mask: np.ndarray,
        action: np.ndarray,
        n_frames: int,
    ) -> np.ndarray: ...


# --- Fitted engine -------------------------------------------------------------------------------


@dataclass(frozen=True)
class FittedBelief:
    """Belief of `FittedEngineInference`: properties [6, 3] plus their spread [6, 3]."""

    hidden: np.ndarray
    spread: np.ndarray
    mask: np.ndarray
    fit: FitResult | None = None
    """None for the prior belief (no experiment yet)."""


def fitted_spread(fit: FitResult, tol: float) -> np.ndarray:
    """Per-property spread [6, 3] from a fit's identifiability diagnostics.

    WHY this form: `fit_scene` gives no posterior, but it does say which properties the data
    constrains. Mass: 0 when closed-form exact, else the std of a uniform over its hard
    interval [lo, hi] (shrunk by the sensitivity like the others). Friction / elasticity: the
    prior std when not identified; when identified, the prior std times tol / sensitivity (a
    flat loss over the range = no information, a deep valley = little spread). It is a ranking
    signal for experiment choice, not a calibrated posterior.
    """
    est = fit.mass_estimate
    spread = np.zeros((MAX_OBJ, 3))
    for i in np.flatnonzero(fit.mask):
        for p in (1, 2):
            sens = fit.sensitivity[i, p]
            if not fit.identified[i, p] or not np.isfinite(sens) or sens <= 0:
                spread[i, p] = PRIOR_STD[p]
            else:
                spread[i, p] = PRIOR_STD[p] * min(1.0, tol / sens)
        if est.exact[i]:
            continue
        # Interval intersected with the train prior range (the spread is measured against the
        # prior, so an interval wider than the prior must not read as "more uncertain").
        lo, hi = max(est.lo[i], _TRAIN.mass[0]), min(est.hi[i], _TRAIN.mass[1])
        width = max(hi - lo, 0.0) / np.sqrt(12.0)
        sens = fit.sensitivity[i, 0]
        if np.isfinite(sens) and sens > tol:
            width *= tol / sens
        spread[i, 0] = width
    return spread


class FittedEngineInference:
    """`InferenceEngine` (and `SampleEngine`) backed by `fit_scene` and Pymunk rollouts.

    `update` refits from scratch on all experiments (deterministic; `max_sims` caps its cost,
    see `FitConfig`). `predict` rolls the believed properties out from the post-impulse frame
    the belief implies. Samples (for the generic disagreement / info-gain strategies) are
    `n_samples` deterministic property hypotheses spread +-sqrt(3) std around the estimate on a
    low-discrepancy pattern, clipped to the search bounds, sample 0 being the estimate itself.
    """

    name: str = "fitted_engine"

    def __init__(self, max_sims: int = 600, n_samples: int = 6, **fit_kwargs: Any) -> None:
        self.config = FitConfig(max_sims=max_sims, **fit_kwargs)
        self.n_samples = n_samples

    def prior(
        self,
        pre_obs: np.ndarray,
        mask: np.ndarray,
        statics: np.ndarray,
        static_mask: np.ndarray,
    ) -> FittedBelief:
        m = np.asarray(mask, dtype=bool)
        hidden = np.where(m[:, None], PRIOR_MEAN, 0.0)
        spread = np.where(m[:, None], PRIOR_STD, 0.0)
        return FittedBelief(hidden=hidden, spread=spread, mask=m)

    def update(self, experiments: Sequence[Experiment]) -> FittedBelief:
        exps = [{k: np.asarray(e[k]) for k in EXPERIMENT_KEYS} for e in experiments]
        fit = fit_scene(exps, config=self.config)
        spread = fitted_spread(fit, self.config.sensitivity_tol)
        return FittedBelief(hidden=fit.hidden.copy(), spread=spread, mask=fit.mask, fit=fit)

    def _rollout(
        self,
        hidden: np.ndarray,
        pre_obs: np.ndarray,
        mask: np.ndarray,
        statics: np.ndarray,
        static_mask: np.ndarray,
        action: np.ndarray,
        n_frames: int,
    ) -> np.ndarray:
        obs0 = post_impulse_frame(pre_obs, action, hidden[:, 0])
        pre_vel = np.asarray(pre_obs, dtype=np.float64)[:, 2:4]
        obs, _ = rollout_hidden(obs0, mask, statics, static_mask, hidden, n_frames, pre_vel)
        return obs

    def predict(
        self,
        belief: FittedBelief,
        pre_obs: np.ndarray,
        mask: np.ndarray,
        statics: np.ndarray,
        static_mask: np.ndarray,
        action: np.ndarray,
        n_frames: int,
    ) -> np.ndarray:
        return self._rollout(belief.hidden, pre_obs, mask, statics, static_mask, action, n_frames)

    def property_estimate(self, belief: FittedBelief) -> np.ndarray:
        return belief.hidden.copy()

    def uncertainty(self, belief: FittedBelief) -> np.ndarray:
        return belief.spread.copy()

    def samples(self, belief: FittedBelief) -> np.ndarray:
        k = self.n_samples
        # Deterministic stratified offsets in [-1, 1] per (sample, object, property).
        rng = np.random.default_rng(12345)
        u = rng.uniform(-1.0, 1.0, size=(k, MAX_OBJ, 3))
        u[0] = 0.0
        s = belief.hidden[None] + np.sqrt(3.0) * belief.spread[None] * u
        s = np.clip(s, BOUNDS[:, 0], BOUNDS[:, 1])
        return np.where(belief.mask[None, :, None], s, 0.0)

    def predict_samples(
        self,
        belief: FittedBelief,
        pre_obs: np.ndarray,
        mask: np.ndarray,
        statics: np.ndarray,
        static_mask: np.ndarray,
        action: np.ndarray,
        n_frames: int,
    ) -> np.ndarray:
        return np.stack(
            [
                self._rollout(h, pre_obs, mask, statics, static_mask, action, n_frames)
                for h in self.samples(belief)
            ]
        )
