"""Experiment-selection strategies: given candidate impulses, pick which one to run.

Every strategy scores candidates using only what an experimenter could legitimately know: the
observed scene, the experiments already run in it, and its own models. It never sees hidden
labels and never calls the simulator (no peeking at outcomes before choosing). `ExperimentContext`
enforces this by construction: it has no field that could hold either.

The two model-based strategies differ in WHAT uncertainty they chase:
- Disagreement picks the experiment whose OUTCOME the ensemble is least sure about. That
  includes outcomes that are unpredictable for reasons unrelated to the hidden properties
  (a chaotic multi-object pile-up, a box landing on a corner), so it can waste budget on noise.
- Information gain picks the experiment expected to make the PROPERTY estimate (z) tightest,
  i.e. the one whose result would best tell the hypotheses about mass/friction/elasticity apart.
  This is Curio's main bet: it should beat disagreement on property recovery per experiment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from curio.models.context_encoder import ContextEncoder
from curio.models.ensemble import Ensemble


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
    to the simulator.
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
    ensemble: Ensemble | None = None
    """Dynamics ensemble (Milestone 5); required by the model-based strategies."""
    encoder: ContextEncoder | None = None
    """Context encoder (Milestone 4); required by `InfoGainStrategy`."""
    z: np.ndarray | None = field(default=None)
    """[MAX_OBJ, z_dim] current z estimate from `encoder` over `past` (None before M4)."""

    @property
    def n_objects(self) -> int:
        return int(np.count_nonzero(self.mask))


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


class HeuristicStrategy:
    """STUB (Milestone 5): "collide the least-tested object with another object".

    WHY: a hand-written strategy encoding what a sensible human experimenter would do. Collisions
    reveal mass ratios and elasticity; spreading pushes across objects avoids learning one object
    well and the rest not at all. If a learned strategy cannot beat this, it is not learning
    anything a person could not write down.

    TODO(Milestone 5): count how often each real object was the pushed object in `context.past`;
    among candidates acting on a least-tested object, return the one whose impulse direction
    points most directly (max cosine) at the nearest other object in `context.obs0`, breaking
    ties with `rng`. No model is needed.
    """

    name: str = "heuristic"

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        raise NotImplementedError("HeuristicStrategy.select is Milestone 5")


class DisagreementStrategy:
    """STUB (Milestone 5): maximise ensemble disagreement about the outcome (Pathak et al. 2019).

    TODO(Milestone 5): for each candidate, roll out every ensemble member from `context.obs0`
    with that action (conditioned on `context.z`) for `horizon` frames; score = mean over real
    objects and frames of the across-member variance of predicted positions (normalised per
    feature). Return argmax. This measures uncertainty about the OUTCOME, whatever its source,
    which is why it can be drawn to chaotic but uninformative experiments.
    """

    name: str = "disagreement"

    def __init__(self, horizon: int = 30) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon = horizon

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        raise NotImplementedError("DisagreementStrategy.select is Milestone 5")


class InfoGainStrategy:
    """STUB (Milestone 5): maximise expected information gain about z (Curio's main bet).

    TODO(Milestone 5): for each candidate,
    1. each ensemble member k imagines the outcome: a rollout of `horizon` frames from
       `context.obs0` with that action (conditioned on `context.z`);
    2. append imagined experiment k to `context.past` and run the context encoder's
       `posterior` on it -> (mean_k, std_k) of z;
    3. score = current z uncertainty minus the expected (mean over k) post-experiment z
       uncertainty, e.g. sum of log std over real objects and z dims (a Gaussian entropy).
    Return argmax. The score rewards experiments whose result, whatever it turns out to be,
    would pin the hidden properties down, and is indifferent to outcome noise that does not
    change z. Note the subtraction matters: just picking the candidate whose imagined z values
    agree across members would favour do-nothing pushes (identical, uninformative outcomes).
    """

    name: str = "info_gain"

    def __init__(self, horizon: int = 30) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon = horizon

    def select(
        self, candidates: np.ndarray, context: ExperimentContext, rng: np.random.Generator
    ) -> int:
        raise NotImplementedError("InfoGainStrategy.select is Milestone 5")
