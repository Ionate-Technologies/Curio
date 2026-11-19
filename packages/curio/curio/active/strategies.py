"""Experiment-selection strategies: given candidate impulses, pick which one to run.

Every strategy scores candidates using only what an experimenter could legitimately know: the
observed scene (its pre-impulse state and geometry), the experiments already run in it, and its
own model (`context.engine` with its current `context.belief`). It never sees hidden labels and
never calls the simulator (no peeking at outcomes before choosing). `ExperimentContext` enforces
this by construction: it has no field that could hold either.

Strategies:
- `RandomStrategy`: the control.
- `HeuristicStrategy`: a human rule (push the least-tested object at a neighbour or surface).
  No model.
- `ExpectedInfoStrategy`: model-based, works with ANY `InferenceEngine` exposing `predict` (and
  ideally `uncertainty`): imagine each candidate's outcome under the current belief and prefer
  the one that exercises the least-identified (object, property) pairs. The fitted-engine
  analogue of information gain, without needing a posterior.
- `DisagreementStrategy`, `InfoGainStrategy`: generic over a `SampleEngine` (K belief samples):
  the fitted engine's property hypotheses today, ensemble members / z samples of the learned
  model later. They plug into the same loop unchanged: only the engine differs.
  Disagreement chases uncertainty about the OUTCOME (whatever its source, so it can be drawn to
  chaotic but uninformative pile-ups); info gain chases uncertainty about the PROPERTIES.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from curio.active.engines import PRIOR_STD, InferenceEngine, SampleEngine
from curio.env.actions import Action
from curio.env.scene import FRAME_DT, GRAVITY, MAX_OBJ
from curio.eval.metrics import CONTACT_THRESHOLD, detect_contact_events


@dataclass(frozen=True)
class PastExperiment:
    """One experiment already run in this scene: the action and what was observed."""

    action: np.ndarray
    """[3] object_id, angle, magnitude."""
    obs: np.ndarray
    """[T, MAX_OBJ, OBS_DIM] observations (never hidden properties)."""


@dataclass(frozen=True)
class ExperimentContext:
    """Everything a strategy may use to choose the next experiment in one scene.

    Deliberately excludes the `Scene` object (it carries the hidden properties) and any handle
    to the simulator. `engine` is the agent's own model; `belief` is that engine's current
    belief about this scene (after `past`), opaque to the strategy except through the engine.
    """

    obs0: np.ndarray
    """[MAX_OBJ, OBS_DIM] the scene's observed initial state, before any impulse."""
    mask: np.ndarray
    """[MAX_OBJ] bool, True for real objects."""
    statics: np.ndarray
    """[MAX_STATIC, 5] static geometry."""
    static_mask: np.ndarray
    """[MAX_STATIC] bool."""
    past: tuple[PastExperiment, ...] = ()
    """Experiments already run in this scene, oldest first."""
    engine: InferenceEngine | None = None
    """The agent's model; required by the model-based strategies."""
    belief: Any = None
    """`engine`'s belief after `past` (its prior when `past` is empty)."""

    @property
    def n_objects(self) -> int:
        return int(np.count_nonzero(self.mask))

    def predict(self, action: np.ndarray, n_frames: int) -> np.ndarray:
        """The engine's imagined outcome [n_frames, 6, 8] of `action` under the belief."""
        if self.engine is None:
            raise ValueError("this strategy needs context.engine")
        return self.engine.predict(
            self.belief, self.obs0, self.mask, self.statics, self.static_mask, action, n_frames
        )


@runtime_checkable
class Strategy(Protocol):
    """Chooses one candidate per round of the active loop."""

    name: str

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        """Index into `candidates` [C, 3] of the experiment to run next."""
        ...


def _check_candidates(candidates: np.ndarray) -> int:
    if candidates.ndim != 2 or candidates.shape[1] != 3 or candidates.shape[0] < 1:
        raise ValueError(f"candidates must be [C >= 1, 3], got {candidates.shape}")
    return int(candidates.shape[0])


def _argmax_ties(scores: np.ndarray, rng: np.random.Generator, rel_tol: float = 1e-9) -> int:
    """Argmax with ties (within rel_tol of the max) broken uniformly by `rng`."""
    best = float(np.max(scores))
    tied = np.flatnonzero(scores >= best - rel_tol * max(1.0, abs(best)))
    return int(tied[0]) if tied.size == 1 else int(rng.choice(tied))


class RandomStrategy:
    """Pick a candidate uniformly at random: the control every other strategy must beat.

    Candidates are already random, so this equals "experiment at random". It ignores the
    context entirely and is reproducible given `rng`.
    """

    name: str = "random"

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        return int(rng.integers(0, _check_candidates(candidates)))


# --- Heuristic -----------------------------------------------------------------------------------


def _closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return a + t * ab


def times_tested(context: ExperimentContext) -> np.ndarray:
    """[6] how much each object has been tested: pushes + 0.5 per experiment in which it was not
    pushed but had a contact onset (it was hit or bounced). Observations only."""
    tested = np.zeros(MAX_OBJ)
    for e in context.past:
        obj = int(round(float(e.action[0])))
        if obj >= 0:
            tested[obj] += 1.0
        ev = detect_contact_events(
            np.asarray(e.obs, dtype=np.float64)[None, :, :, :4], context.mask[None]
        )[0]
        hit = ev.any(axis=0)
        if obj >= 0:
            hit[obj] = False
        tested += 0.5 * hit
    return np.where(context.mask, tested, np.inf)


class HeuristicStrategy:
    """ "Push the least-tested object at its nearest neighbour (or a surface)".

    WHY: a hand-written strategy encoding what a sensible human experimenter would do. A push
    reveals the pushed object's mass (impulse / delta v); a collision reveals mass ratios and
    elasticity; a slide along a surface reveals friction. Spreading pushes across objects avoids
    learning one object well and the rest not at all. If a model-based strategy cannot beat
    this, it is not learning anything a person could not write down.

    Rule: among candidates acting on a least-tested object (`times_tested`, observations only),
    score each by how directly its impulse points at a target: max(cos to the nearest other
    object, `surface_weight` * cos to the nearest point of the nearest static surface), plus a
    small bonus for larger impulses (a clearer collision). Ties are broken with `rng`. No model.
    """

    name: str = "heuristic"

    def __init__(self, surface_weight: float = 0.8, magnitude_bonus: float = 0.05) -> None:
        self.surface_weight = surface_weight
        self.magnitude_bonus = magnitude_bonus

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        n = _check_candidates(candidates)
        objs = np.round(candidates[:, 0]).astype(int)
        tested = times_tested(context)
        cand_tested = tested[objs]
        eligible = cand_tested <= cand_tested.min() + 1e-9
        pos = np.asarray(context.obs0, dtype=np.float64)[:, :2]
        real = np.flatnonzero(context.mask)
        st = np.asarray(context.statics, dtype=np.float64)
        scores = np.full(n, -np.inf)
        for c in np.flatnonzero(eligible):
            i = int(objs[c])
            d = np.array([np.cos(candidates[c, 1]), np.sin(candidates[c, 1])])
            best = -1.0
            others = [j for j in real if j != i]
            if others:
                j = min(others, key=lambda j: float(np.linalg.norm(pos[j] - pos[i])))
                v = pos[j] - pos[i]
                best = float(d @ v / max(np.linalg.norm(v), 1e-9))
            surf = [
                _closest_point_on_segment(pos[i], st[s, 1:3], st[s, 3:5])
                for s in np.flatnonzero(context.static_mask)
            ]
            if surf:
                q = min(surf, key=lambda q: float(np.linalg.norm(q - pos[i])))
                v = q - pos[i]
                best = max(best, self.surface_weight * float(d @ v / max(np.linalg.norm(v), 1e-9)))
            scores[c] = best + self.magnitude_bonus * candidates[c, 2] / 800.0
        return _argmax_ties(scores, rng)


# --- Model-based: expected information (any engine) ------------------------------------------


def exercise(
    traj: np.ndarray,
    mask: np.ndarray,
    pushed: int,
    slide_frames: float = 20.0,
    impacts_full: float = 2.0,
    touch_px: float = 4.0,
) -> np.ndarray:
    """[6, 3] in [0, 1]: how strongly a (predicted) trajectory exercises each (object, property).

    - mass: 1 for the pushed object (impulse / delta v); 0.5 for an object with a contact onset
      while touching another object (momentum exchange constrains mass ratios).
    - elasticity: min(1, contact onsets / `impacts_full`), onsets from `detect_contact_events`
      (velocity changes not explained by gravity: impacts, not resting support).
    - friction: min(1, sliding frames / `slide_frames`), a sliding frame being one where the
      object moves (> CONTACT_THRESHOLD px/s) while some contact force acts on it (residual
      acceleration > a third of gravity's per-frame velocity change, i.e. support or rubbing).
    Pure geometry/kinematics on states, so it applies to any model's predicted trajectory.
    """
    s = np.asarray(traj, dtype=np.float64)[:, :, :4]
    m = np.asarray(mask, dtype=bool)
    out = np.zeros((MAX_OBJ, 3))
    onsets = detect_contact_events(s[None], m[None])[0]  # [T, 6]
    g = np.asarray(GRAVITY) * FRAME_DT
    resid = np.linalg.norm(s[1:, :, 2:4] - s[:-1, :, 2:4] - g, axis=-1)  # [T-1, 6]
    speed = np.linalg.norm(s[1:, :, 2:4], axis=-1)
    sliding = (resid > np.linalg.norm(g) / 3.0) & (speed > CONTACT_THRESHOLD)
    size = np.asarray(traj)[0, :, 7]
    for i in np.flatnonzero(m):
        n_on = int(onsets[:, i].sum())
        out[i, 2] = min(1.0, n_on / impacts_full)
        out[i, 1] = min(1.0, float(sliding[:, i].sum()) / slide_frames)
        if i == pushed:
            out[i, 0] = 1.0
            continue
        for t in np.flatnonzero(onsets[:, i]):
            for j in np.flatnonzero(m):
                if j == i:
                    continue
                gap = np.linalg.norm(s[t, i, :2] - s[t, j, :2]) - 1.42 * (size[i] + size[j])
                if gap < touch_px:
                    out[i, 0] = 0.5
    return np.where(m[:, None], out, 0.0)


class ExpectedInfoStrategy:
    """Imagine each candidate under the current belief; prefer exercising unknown properties.

    For candidate a, the engine predicts the outcome under its current belief (no simulator);
    `exercise` turns the imagined trajectory into E[i, p] in [0, 1] (is mass of object i probed
    by a push, does object i bounce, does it slide). The score is

        score(a) = sum_{i, p} U[i, p] * E_a[i, p],   U = engine.uncertainty(belief) / PRIOR_STD

    clipped to [0, 1], so a property counts in proportion to how unidentified it still is (1 =
    no information, 0 = pinned). Pushing an object whose mass is already exact earns nothing for
    mass; making an unidentified-elasticity object bounce earns a lot. If the engine has no
    `uncertainty` (None), U = 1 everywhere (pure "exercise everything"). Ties go to `rng`.

    It queries only `context.engine` / `context.belief` and the observed geometry. It is the
    fitted-engine analogue of information gain: no posterior is needed, only an identifiability
    flag per property and a forward model.
    """

    name: str = "expected_info"

    def __init__(self, horizon: int = 60) -> None:
        if horizon < 2:
            raise ValueError(f"horizon must be >= 2, got {horizon}")
        self.horizon = horizon

    def scores(self, candidates: np.ndarray, context: ExperimentContext) -> np.ndarray:
        n = _check_candidates(candidates)
        if context.engine is None:
            raise ValueError("ExpectedInfoStrategy needs context.engine")
        unc = context.engine.uncertainty(context.belief)
        if unc is None:
            weight = np.ones((MAX_OBJ, 3))
        else:
            weight = np.clip(np.asarray(unc, dtype=np.float64) / PRIOR_STD, 0.0, 1.0)
        weight = np.where(context.mask[:, None], weight, 0.0)
        out = np.zeros(n)
        for c in range(n):
            traj = context.predict(candidates[c], self.horizon)
            pushed = Action.from_array(candidates[c]).object_id
            out[c] = float((weight * exercise(traj, context.mask, pushed)).sum())
        return out

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        return _argmax_ties(self.scores(candidates, context), rng)


# --- Generic sample-based strategies -------------------------------------------------------------


def _sample_rollouts(
    candidates: np.ndarray, context: ExperimentContext, horizon: int
) -> list[np.ndarray]:
    engine = context.engine
    if not isinstance(engine, SampleEngine):
        raise ValueError("this strategy needs an engine with samples/predict_samples")
    return [
        engine.predict_samples(
            context.belief,
            context.obs0,
            context.mask,
            context.statics,
            context.static_mask,
            candidates[c],
            horizon,
        )
        for c in range(candidates.shape[0])
    ]


class DisagreementStrategy:
    """Maximise disagreement between belief samples about the outcome (Pathak et al. 2019).

    For each candidate, every sample k (an ensemble member, or a property hypothesis of the
    fitted engine) predicts `horizon` frames; score = mean over real objects and frames of the
    across-sample variance of predicted positions (px^2). Return argmax. This measures
    uncertainty about the OUTCOME whatever its source, which is why it can be drawn to chaotic
    but uninformative experiments. Needs a `SampleEngine`.
    """

    name: str = "disagreement"

    def __init__(self, horizon: int = 30) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon = horizon

    def scores(self, candidates: np.ndarray, context: ExperimentContext) -> np.ndarray:
        _check_candidates(candidates)
        out = []
        for roll in _sample_rollouts(candidates, context, self.horizon):
            pos = roll[:, :, context.mask, :2]  # [K, T, n, 2]
            out.append(float(pos.var(axis=0).sum(axis=-1).mean()))
        return np.array(out)

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        return _argmax_ties(self.scores(candidates, context), rng)


class InfoGainStrategy:
    """Maximise the expected reduction in the spread of the belief samples (Curio's main bet).

    The belief is represented by K equally weighted samples with latents L_k [6, D]
    (`engine.samples`: properties, or z). For a candidate, each sample k imagines its outcome
    y_k (`predict_samples`). If the true world were sample k, observing y_k would reweight the
    samples by a Gaussian likelihood w_j ∝ exp(-||y_j - y_k||^2 / (2 sigma^2)) (mean squared
    position difference over real objects and frames, sigma = `noise_px`). The score is

        IG(a) = Var_prior(L) - mean_k Var_{w(k)}(L),

    summed over real objects and latent dims after dividing each dim by its prior spread. It
    rewards experiments whose result, whatever it turns out to be, would tell the hypotheses
    apart in the latents, and is indifferent to outcome differences between samples that agree
    on the latents. Needs a `SampleEngine`.
    """

    name: str = "info_gain"

    def __init__(self, horizon: int = 30, noise_px: float = 5.0) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon = horizon
        self.noise_px = noise_px

    def scores(self, candidates: np.ndarray, context: ExperimentContext) -> np.ndarray:
        _check_candidates(candidates)
        engine = context.engine
        if not isinstance(engine, SampleEngine):
            raise ValueError("InfoGainStrategy needs an engine with samples/predict_samples")
        lat = np.asarray(engine.samples(context.belief), dtype=np.float64)[:, context.mask]
        scale = lat.std(axis=0)
        lat = lat / np.where(scale > 1e-12, scale, 1.0)
        prior_var = float(lat.var(axis=0).sum())
        out = []
        for roll in _sample_rollouts(candidates, context, self.horizon):
            pos = roll[:, :, context.mask, :2]
            k = pos.shape[0]
            flat = pos.reshape(k, -1, 2)
            diff = flat[:, None] - flat[None, :]  # [K, K, N, 2]
            d2 = np.mean(np.sum(diff**2, axis=-1), axis=-1)
            logw = -d2 / (2.0 * self.noise_px**2)
            w = np.exp(logw - logw.max(axis=1, keepdims=True))
            w /= w.sum(axis=1, keepdims=True)
            post = 0.0
            for a in range(k):
                mean = np.tensordot(w[a], lat, axes=1)
                post += float(np.tensordot(w[a], (lat - mean) ** 2, axes=1).sum())
            out.append(prior_var - post / k)
        return np.array(out)

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        return _argmax_ties(self.scores(candidates, context), rng)


STRATEGIES: dict[str, type] = {
    "random": RandomStrategy,
    "heuristic": HeuristicStrategy,
    "expected_info": ExpectedInfoStrategy,
    "disagreement": DisagreementStrategy,
    "info_gain": InfoGainStrategy,
}
"""Name -> class, for scripts."""
