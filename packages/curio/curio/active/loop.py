"""The active experimentation loop for one fresh scene.

WHY: this is the experiment behind Curio's headline claim. The same scene, the same budget, the
same candidate pools and the same held-out experiments are given to each strategy; after every
round we measure how well the agent's belief recovers the hidden properties and how well it
predicts held-out experiments in that scene. Plotted against budget, one line per strategy.

Per round r = 1..budget:
1. Propose `n_candidates` random impulses (`propose_candidates`) from a generator seeded by
   (pool seed, r): the pool depends only on the loop's `rng` seed and the round, never on the
   strategy or on earlier choices, so comparisons between strategies are paired.
2. The strategy picks one, given an `ExperimentContext` built from observations only (the
   pre-impulse state, the geometry, past experiments) plus the engine and its current belief.
3. The chosen impulse runs in Pymunk from the scene's initial state (`simulate(scene, action)`):
   the ONLY simulator call made on the agent's behalf.
4. The engine updates its belief from all experiments so far (one refit per round).
5. Scoring (never shown to the strategy or the engine): property error vs the true hidden
   properties, and rollout position error of the engine's predictions of the held-out
   experiments (predicted from the pre-impulse state + the held-out action, so a wrong mass
   belief costs error from frame 0).

The `Scene` (and its hidden properties) stay inside this module; engines receive experiment
dicts with `EXPERIMENT_KEYS` only, strategies receive `ExperimentContext`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from curio.active.candidates import N_CANDIDATES, propose_candidates
from curio.active.engines import EXPERIMENT_KEYS, InferenceEngine, observe_scene
from curio.active.strategies import ExperimentContext, PastExperiment, Strategy
from curio.env.actions import Action, sample_action
from curio.env.scene import Scene, T
from curio.env.simulate import scene_hidden_array, simulate
from curio.utils.seeding import derive_seed

HELDOUT_HORIZONS: tuple[int, ...] = (10, 50)
N_HELDOUT: int = 6


@dataclass(frozen=True)
class ActiveRunResult:
    """What one strategy did in one scene. R = rounds run (= budget). Row 0 of every per-round
    array is the prior (before any experiment)."""

    strategy: str
    scene_seed: int
    actions: np.ndarray
    """[R, 3] chosen actions, in order."""
    chosen_index: np.ndarray
    """[R] int, index of the chosen action within that round's candidate pool."""
    candidates: np.ndarray
    """[R, C, 3] the candidate pool of each round (identical across strategies)."""
    observations: np.ndarray
    """[R, T, MAX_OBJ, OBS_DIM] observed trajectory of each experiment (float32)."""
    estimates: np.ndarray
    """[R + 1, MAX_OBJ, 3] engine property estimates (NaN if the engine has none)."""
    uncertainty: np.ndarray
    """[R + 1, MAX_OBJ, 3] engine spread (NaN if the engine has none)."""
    prop_abs_error: np.ndarray
    """[R + 1, 3] mean |estimate - truth| over real objects per property (scoring only)."""
    mass_rel_error: np.ndarray
    """[R + 1] mean |m_est - m| / m over real objects."""
    heldout_error: np.ndarray
    """[R + 1, len(HELDOUT_HORIZONS)] mean position error (px) at frames 10 / 50 of the
    held-out experiments, over real objects and experiments."""
    heldout_actions: np.ndarray
    """[H, 3] the held-out actions (identical across strategies)."""
    mask: np.ndarray
    """[MAX_OBJ] real objects."""


def heldout_actions_for(scene_seed: int, n: int = N_HELDOUT, n_objects: int = 1) -> np.ndarray:
    """Fixed held-out actions [n, 3] of a scene: a pure function of its seed, so every strategy
    and every loop seed is scored on the same experiments. float32-rounded like candidates."""
    rng = np.random.default_rng(derive_seed(0, "active_heldout", scene_seed))
    rows = np.stack([sample_action(rng, n_objects).to_array() for _ in range(n)])
    return rows.astype(np.float32).astype(np.float64)


def run_experiment(scene: Scene, action: np.ndarray, n_frames: int = T) -> dict[str, np.ndarray]:
    """Simulate one experiment and keep only what an observer sees (float32 like the dataset)."""
    tr = simulate(scene, Action.from_array(action), n_frames=n_frames)
    return {
        "obs": tr.obs.astype(np.float32),
        "action": tr.action.astype(np.float32),
        "mask": tr.mask.copy(),
        "statics": tr.statics.astype(np.float32),
        "static_mask": tr.static_mask.copy(),
    }


def run_active_loop(
    scene: Scene,
    strategy: Strategy,
    budget: int,
    rng: np.random.Generator,
    *,
    engine: InferenceEngine,
    n_candidates: int = N_CANDIDATES,
    heldout_actions: np.ndarray | None = None,
    heldout: Sequence[dict[str, np.ndarray]] | None = None,
    n_frames: int = T,
) -> ActiveRunResult:
    """Run `budget` rounds of propose -> select -> simulate -> update in `scene`.

    `rng` seeds both the candidate pools and the strategy's own randomness, through two
    independent seeds drawn first, so strategies with and without randomness see the same pools.
    `heldout` may pass precomputed held-out experiments (as produced for `heldout_actions`) to
    avoid re-simulating them per strategy; otherwise they are simulated here from
    `heldout_actions` (default `heldout_actions_for(scene.seed)`).
    """
    if budget < 1:
        raise ValueError(f"budget must be >= 1, got {budget}")
    pool_seed, strat_seed = (int(s) for s in rng.integers(0, 2**62, size=2))
    strat_rng = np.random.default_rng(strat_seed)
    view = observe_scene(scene)
    pre, mask, statics, static_mask = (
        view["pre_obs"],
        view["mask"],
        view["statics"],
        view["static_mask"],
    )
    n_obj = scene.n_objects
    truth = scene_hidden_array(scene)  # scoring only
    if heldout is None:
        h_act = (
            heldout_actions_for(scene.seed, n_objects=n_obj)
            if heldout_actions is None
            else np.asarray(heldout_actions, dtype=np.float64)
        )
        heldout = [run_experiment(scene, a, n_frames) for a in h_act]
    h_act = np.stack([np.asarray(h["action"], dtype=np.float64) for h in heldout])
    h_max = max(HELDOUT_HORIZONS)

    def score(belief: object) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        est = engine.property_estimate(belief)
        unc = engine.uncertainty(belief)
        est_a = np.full((len(mask), 3), np.nan) if est is None else np.asarray(est, float)
        unc_a = np.full((len(mask), 3), np.nan) if unc is None else np.asarray(unc, float)
        err = np.abs(est_a[mask] - truth[mask]).mean(axis=0)
        rel = float(np.mean(np.abs(est_a[mask, 0] - truth[mask, 0]) / truth[mask, 0]))
        dists = []
        for h in heldout:
            pred = engine.predict(belief, pre, mask, statics, static_mask, h["action"], h_max + 1)
            true = np.asarray(h["obs"], dtype=np.float64)
            dists.append(
                [
                    np.linalg.norm(pred[k, mask, :2] - true[k, mask, :2], axis=-1).mean()
                    for k in HELDOUT_HORIZONS
                ]
            )
        return est_a, unc_a, err, rel, np.mean(dists, axis=0)

    belief = engine.prior(pre, mask, statics, static_mask)
    experiments: list[dict[str, np.ndarray]] = []
    actions, chosen, pools = [], [], []
    rows = [score(belief)]
    for r in range(1, budget + 1):
        pool = propose_candidates(np.random.default_rng([pool_seed, r]), n_obj, n_candidates)
        context = ExperimentContext(
            obs0=pre,
            mask=mask,
            statics=statics,
            static_mask=static_mask,
            past=tuple(PastExperiment(e["action"], e["obs"]) for e in experiments),
            engine=engine,
            belief=belief,
        )
        idx = int(strategy.select(pool, context, strat_rng))
        if not 0 <= idx < len(pool):
            raise ValueError(f"{strategy.name} returned index {idx} outside [0, {len(pool)})")
        exp = run_experiment(scene, pool[idx], n_frames)
        experiments.append(exp)
        belief = engine.update([{k: exp_k[k] for k in EXPERIMENT_KEYS} for exp_k in experiments])
        actions.append(pool[idx])
        chosen.append(idx)
        pools.append(pool)
        rows.append(score(belief))

    return ActiveRunResult(
        strategy=strategy.name,
        scene_seed=scene.seed,
        actions=np.stack(actions),
        chosen_index=np.array(chosen, dtype=np.int64),
        candidates=np.stack(pools),
        observations=np.stack([e["obs"] for e in experiments]),
        estimates=np.stack([r[0] for r in rows]),
        uncertainty=np.stack([r[1] for r in rows]),
        prop_abs_error=np.stack([r[2] for r in rows]),
        mass_rel_error=np.array([r[3] for r in rows]),
        heldout_error=np.stack([r[4] for r in rows]),
        heldout_actions=h_act,
        mask=mask,
    )
