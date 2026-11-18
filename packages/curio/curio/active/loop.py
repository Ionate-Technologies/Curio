"""STUB (Milestone 5): the active experimentation loop for one fresh scene.

WHY: this is the experiment behind Curio's headline claim. The same scene, the same budget and
the same candidate pools are given to each strategy; afterwards we measure how well the final z
recovers the hidden properties (linear probe) and how well the model predicts held-out
experiments in that scene. Plotted against budget, one line per strategy, mean +- 95% interval
over 5 seeds x 500 scenes.

Per round r = 1..budget:
1. Propose `n_candidates` random impulses (`propose_candidates`, same rng stream for every
   strategy so pools are identical).
2. Score them with the strategy using the MODEL ONLY (`ExperimentContext` has no simulator and
   no hidden labels) and pick one.
3. Run the chosen impulse in Pymunk from the scene's initial state (`simulate(scene, action)`):
   this is the only place the true world is touched.
4. Update z by re-running the context encoder on all experiments so far (a forward pass, no
   gradient steps: the model is frozen during the loop).
5. Record the action, the observed trajectory and the new z; repeat until the budget is spent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from curio.active.candidates import N_CANDIDATES
from curio.active.strategies import Strategy
from curio.env.scene import Scene, T
from curio.models.context_encoder import ContextEncoder
from curio.models.ensemble import Ensemble


@dataclass(frozen=True)
class ActiveRunResult:
    """What one strategy did in one scene. R = number of rounds actually run (<= budget)."""

    strategy: str
    scene_seed: int
    actions: np.ndarray
    """[R, 3] chosen actions, in order."""
    chosen_index: np.ndarray
    """[R] int, index of the chosen action within that round's candidate pool."""
    observations: np.ndarray
    """[R, T, MAX_OBJ, OBS_DIM] observed trajectory of each experiment."""
    z_estimates: np.ndarray
    """[R + 1, MAX_OBJ, z_dim]; row 0 is the prior (before any experiment)."""
    z_std: np.ndarray | None = None
    """[R + 1, MAX_OBJ, z_dim] posterior std of z if the encoder provides it."""


def run_active_loop(
    scene: Scene,
    strategy: Strategy,
    budget: int,
    rng: np.random.Generator,
    *,
    n_candidates: int = N_CANDIDATES,
    ensemble: Ensemble | None = None,
    encoder: ContextEncoder | None = None,
    n_frames: int = T,
) -> ActiveRunResult:
    """Run `budget` (1-10) rounds of propose -> score -> simulate -> update z in `scene`.

    `scene` is held by the loop (it is the "real world"), never passed to the strategy.

    TODO(Milestone 5): implement the 5 steps in the module docstring. Build `ExperimentContext`
    from `simulate(scene, None, n_frames=1)` observations only. Use separate child generators of
    `rng` for candidate proposal and for the strategy, so that strategies with and without
    randomness see the same candidate pools.
    """
    raise NotImplementedError("run_active_loop is Milestone 5")
