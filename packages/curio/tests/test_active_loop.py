"""The active loop: determinism, pairing across strategies, no label leakage, end to end."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from curio.active.engines import (
    EXPERIMENT_KEYS,
    FittedEngineInference,
    InferenceEngine,
    observe_scene,
    post_impulse_frame,
)
from curio.active.loop import heldout_actions_for, run_active_loop
from curio.active.strategies import (
    ExpectedInfoStrategy,
    ExperimentContext,
    HeuristicStrategy,
    RandomStrategy,
)
from curio.env.actions import Action
from curio.env.generator import generate_scene
from curio.env.scene import MAX_OBJ, Scene
from curio.env.simulate import scene_hidden_array, simulate

ROOT = Path(__file__).resolve().parents[3]


def _scene(i: int = 3) -> Scene:
    return generate_scene(1000 + i)


class _RecordingEngine:
    """Fake engine: believes the prior forever, predicts a frozen world, records every input."""

    name = "recording"

    def __init__(self) -> None:
        self.inputs: list[Any] = []

    def _rec(self, *args: Any) -> None:
        self.inputs.extend(args)

    def prior(self, *args: Any) -> str:
        self._rec(*args)
        return "prior"

    def update(self, experiments: Any) -> str:
        self._rec(experiments)
        return f"after {len(experiments)}"

    def predict(self, belief: Any, pre_obs: np.ndarray, *rest: Any) -> np.ndarray:
        self._rec(belief, pre_obs, *rest)
        return np.repeat(np.asarray(pre_obs)[None], rest[-1], axis=0)

    def property_estimate(self, belief: Any) -> np.ndarray | None:
        self._rec(belief)
        return None

    def uncertainty(self, belief: Any) -> np.ndarray | None:
        self._rec(belief)
        return None


class _RecordingStrategy:
    name = "rec"

    def __init__(self) -> None:
        self.contexts: list[ExperimentContext] = []
        self.pools: list[np.ndarray] = []

    def select(self, candidates: np.ndarray, context: ExperimentContext, rng: Any) -> int:
        self.contexts.append(context)
        self.pools.append(candidates.copy())
        return int(rng.integers(0, len(candidates)))


def _walk(x: Any) -> list[Any]:
    if isinstance(x, (list, tuple)):
        return [y for v in x for y in _walk(v)]
    if isinstance(x, dict):
        return [x, *(y for v in x.values() for y in _walk(v))]
    return [x]


def test_no_hidden_labels_reach_engine_or_strategy() -> None:
    scene = _scene()
    eng, strat = _RecordingEngine(), _RecordingStrategy()
    assert isinstance(eng, InferenceEngine)
    res = run_active_loop(scene, strat, 3, np.random.default_rng(0), engine=eng, n_candidates=8)
    hidden = scene_hidden_array(scene)
    for item in _walk(eng.inputs):
        assert not isinstance(item, Scene)
        if isinstance(item, dict):
            assert set(item) <= set(EXPERIMENT_KEYS)
        if isinstance(item, np.ndarray) and item.shape == hidden.shape:
            assert not np.allclose(item, hidden)
    for ctx in strat.contexts:
        assert set(ExperimentContext.__dataclass_fields__) == {
            "obs0",
            "mask",
            "statics",
            "static_mask",
            "past",
            "engine",
            "belief",
        }
        for e in ctx.past:
            assert e.obs.shape[-1] == 8  # observations only
    assert len(strat.contexts[2].past) == 2 and strat.contexts[2].belief == "after 2"
    # No property estimate -> recovery is NaN, held-out error is still measured.
    assert np.isnan(res.prop_abs_error).all() and np.isfinite(res.heldout_error).all()


def test_pools_and_heldout_are_shared_and_budget_respected() -> None:
    scene = _scene()
    a, b = _RecordingStrategy(), _RecordingStrategy()
    ra = run_active_loop(scene, a, 4, np.random.default_rng(7), engine=_RecordingEngine())
    rb = run_active_loop(scene, b, 4, np.random.default_rng(7), engine=_RecordingEngine())
    for pa, pb in zip(a.pools, b.pools, strict=True):
        np.testing.assert_array_equal(pa, pb)
    # Same pools even when the strategies choose differently.
    rh = run_active_loop(
        scene, HeuristicStrategy(), 4, np.random.default_rng(7), engine=_RecordingEngine()
    )
    np.testing.assert_array_equal(rh.candidates, ra.candidates)
    np.testing.assert_array_equal(rh.heldout_actions, ra.heldout_actions)
    np.testing.assert_array_equal(
        ra.heldout_actions, heldout_actions_for(scene.seed, n_objects=scene.n_objects)
    )
    assert ra.actions.shape == (4, 3) and ra.observations.shape[0] == 4 and len(a.pools) == 4
    assert ra.heldout_error.shape == (5, 2) and ra.prop_abs_error.shape == (5, 3)
    np.testing.assert_array_equal(ra.actions, rb.actions)
    with pytest.raises(ValueError):
        run_active_loop(scene, a, 0, np.random.default_rng(0), engine=_RecordingEngine())


def test_loop_with_fitted_engine_is_deterministic_and_learns() -> None:
    scene = _scene()
    eng = FittedEngineInference(max_sims=80)
    runs = [
        run_active_loop(
            scene,
            ExpectedInfoStrategy(horizon=30),
            2,
            np.random.default_rng(1),
            engine=eng,
            n_candidates=6,
        )
        for _ in range(2)
    ]
    for f in ("actions", "chosen_index", "estimates", "heldout_error", "prop_abs_error"):
        np.testing.assert_array_equal(getattr(runs[0], f), getattr(runs[1], f))
    r = runs[0]
    assert r.estimates.shape == (3, MAX_OBJ, 3) and np.isfinite(r.prop_abs_error).all()
    pushed = int(r.actions[0, 0])
    # After a push the pushed object's mass interval shrank below the prior spread.
    assert r.uncertainty[1, pushed, 0] < r.uncertainty[0, pushed, 0]


def test_observe_scene_and_post_impulse_frame_match_simulator() -> None:
    scene = _scene()
    view = observe_scene(scene)
    assert set(view) == {"pre_obs", "mask", "statics", "static_mask"}
    action = np.array([0.0, 1.0, 400.0])
    tr = simulate(scene, Action.from_array(action), n_frames=1)
    frame0 = post_impulse_frame(view["pre_obs"], action, scene_hidden_array(scene)[:, 0])
    np.testing.assert_allclose(frame0, tr.obs[0], atol=1e-9)
    # With the true properties the engine reproduces the experiment from the pre-impulse state.
    eng = FittedEngineInference()
    belief = eng.prior(**{k: view[k] for k in view})
    belief = type(belief)(hidden=scene_hidden_array(scene), spread=belief.spread, mask=belief.mask)
    pred = eng.predict(
        belief, view["pre_obs"], view["mask"], view["statics"], view["static_mask"], action, 40
    )
    true = simulate(scene, Action.from_array(action), n_frames=40).obs
    assert np.abs(pred[:, view["mask"], :2] - true[:, view["mask"], :2]).max() < 1e-6


def test_end_to_end_scripts(tmp_path: Path) -> None:
    out = tmp_path / "run"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_active.py"),
        "--scenes",
        "2",
        "--budget",
        "2",
        "--strategies",
        "random,heuristic,expected_info",
        "--seeds",
        "0",
        "--max-sims",
        "40",
        "--n-candidates",
        "6",
        "--n-heldout",
        "2",
        "--out",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, cwd=ROOT)
    rows = list(csv.DictReader((out / "rows.csv").open()))
    assert len(rows) == 2 * 3 * 3
    summary = json.loads((out / "summary.json").read_text())["summary"]
    cell = summary["expected_info"]["heldout@50"]["2"]
    assert {"mean", "ci", "diff", "diff_ci", "n"} <= set(cell) and cell["n"] == 2
    assert summary["random"]["mass_ae"]["0"]["mean"] == summary["heuristic"]["mass_ae"]["0"]["mean"]
    png = out / "headline.png"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "plot_active.py"),
            "--run",
            str(out),
            "--out",
            str(png),
        ],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    assert png.stat().st_size > 10_000


def test_random_strategy_runs_in_loop() -> None:
    r = run_active_loop(
        _scene(1),
        RandomStrategy(),
        2,
        np.random.default_rng(0),
        engine=_RecordingEngine(),
        n_candidates=4,
    )
    assert r.strategy == "random" and (r.chosen_index < 4).all()
