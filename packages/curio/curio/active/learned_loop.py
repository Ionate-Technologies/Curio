"""`run_active_loop` with batched held-out scoring, for the learned ensemble engine.

WHY a twin: `curio.active.loop.run_active_loop` scores the held-out experiments with one
`engine.predict` call each (K member rollouts of batch 1 per held-out action per round). For the
learned ensemble that scoring dominates the cost of a run. This twin is the SAME protocol (same
candidate pools from (pool seed, round), same strategy rng, same single simulator call per
round, same metrics, same `ActiveRunResult`) but scores all held-out actions in one batched
`predict_batch` per member. `tests/test_learned_active.py` checks it reproduces
`run_active_loop` on a small ensemble. If `run_active_loop` changes its protocol, change this
too (or make the loop accept a batched scorer and delete this file).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from curio.active.candidates import N_CANDIDATES, propose_candidates
from curio.active.engines import EXPERIMENT_KEYS, observe_scene
from curio.active.learned import LatentBelief, LatentEnsembleEngine
from curio.active.loop import (
    HELDOUT_HORIZONS,
    ActiveRunResult,
    heldout_actions_for,
    run_experiment,
)
from curio.active.strategies import ExperimentContext, PastExperiment, Strategy
from curio.env.scene import Scene, T
from curio.env.simulate import scene_hidden_array


def heldout_member_predictions(
    engine: LatentEnsembleEngine,
    belief: LatentBelief,
    view: dict[str, np.ndarray],
    heldout: Sequence[dict[str, np.ndarray]],
) -> np.ndarray:
    """[K, H, max(HELDOUT_HORIZONS) + 1, 6, 8] every member's prediction of every held-out
    experiment, from the pre-impulse state (scoring and calibration only)."""
    acts = np.stack([np.asarray(h["action"], dtype=np.float64) for h in heldout])
    return engine.predict_batch(
        belief,
        view["pre_obs"],
        view["mask"],
        view["statics"],
        view["static_mask"],
        acts,
        max(HELDOUT_HORIZONS) + 1,
    )


def run_learned_loop(
    scene: Scene,
    strategy: Strategy,
    budget: int,
    rng: np.random.Generator,
    *,
    engine: LatentEnsembleEngine,
    n_candidates: int = N_CANDIDATES,
    heldout: Sequence[dict[str, np.ndarray]] | None = None,
    n_frames: int = T,
    keep_member_predictions: bool = False,
    member_log_mass: list[np.ndarray] | None = None,
    member_logmass_dist: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[ActiveRunResult, list[np.ndarray]]:
    """Same as `run_active_loop` (see there). Also returns, per round 0..budget, the members'
    held-out predictions [K, H, F, 6, 8] when `keep_member_predictions` (for calibration;
    empty list otherwise). If `member_log_mass` is a list, each round's member log-masses
    [K, 6] (NaN on padded slots) are appended to it (diagnostics: `ActiveRunResult` only keeps
    the ensemble mean and the std of mass, not the per-member values). If
    `member_logmass_dist` is a list and the engine's members have a learned log-mass variance
    head, each round's (mean [K, 6], var [K, 6]) of the members' log-mass Gaussians is appended
    (calibration of the learned variance; uses no rng, so the protocol is unchanged)."""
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
        held_act = heldout_actions_for(scene.seed, n_objects=n_obj)
        heldout = [run_experiment(scene, a, n_frames) for a in held_act]
    h_act = np.stack([np.asarray(h["action"], dtype=np.float64) for h in heldout])
    kept: list[np.ndarray] = []

    def score(belief: LatentBelief) -> tuple:
        est = engine.property_estimate(belief)
        unc = engine.uncertainty(belief)
        if member_log_mass is not None:
            member_log_mass.append(np.log(belief.mass))
        if member_logmass_dist is not None and engine.has_logmass_var:
            member_logmass_dist.append(engine.learned_logmass(belief))
        err = np.abs(est[mask] - truth[mask]).mean(axis=0)
        rel = float(np.mean(np.abs(est[mask, 0] - truth[mask, 0]) / truth[mask, 0]))
        members = heldout_member_predictions(engine, belief, view, heldout)
        if keep_member_predictions:
            kept.append(members.astype(np.float32))
        pred = members.mean(axis=0)  # [H, F, 6, 8] ensemble mean
        dists = []
        for i, h in enumerate(heldout):
            true = np.asarray(h["obs"], dtype=np.float64)
            dists.append(
                [
                    np.linalg.norm(pred[i, k, mask, :2] - true[k, mask, :2], axis=-1).mean()
                    for k in HELDOUT_HORIZONS
                ]
            )
        return est, unc, err, rel, np.mean(dists, axis=0)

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
        belief = engine.update([{k: e[k] for k in EXPERIMENT_KEYS} for e in experiments])
        actions.append(pool[idx])
        chosen.append(idx)
        pools.append(pool)
        rows.append(score(belief))

    result = ActiveRunResult(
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
    return result, kept
