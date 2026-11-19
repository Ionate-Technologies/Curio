"""scripts/export_site_experiments.py: the pure pieces that decide what the experiment page shows.

Fast checks only (no checkpoints): frame layout and rounding, push identity for de-duplication,
the coverage statistics the page's captions rest on, and the scene-selection rule.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "export_site_experiments.py"


@pytest.fixture(scope="module")
def export() -> ModuleType:
    spec = importlib.util.spec_from_file_location("export_site_experiments", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["export_site_experiments"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pose_frames_layout_and_rounding(export: ModuleType) -> None:
    obs = np.zeros((10, 6, 8), dtype=np.float32)
    obs[:, 1, 0] = np.arange(10) + 0.04
    obs[:, 1, 1] = 300.26
    obs[:, 1, 4] = 1.2345
    obs[:, 3, 0] = 7.0
    mask = np.zeros(6, dtype=bool)
    mask[[1, 3]] = True
    frames = export.pose_frames(obs, mask, stride=2)
    assert len(frames) == 5  # frames 0, 2, 4, 6, 8
    assert all(len(f) == 2 for f in frames)  # real objects only, slot order
    assert frames[1][0] == [2.0, 300.3, 1.23]
    assert frames[0][1] == [7.0, 0.0, 0.0]
    assert len(export.pose_frames(obs, mask, stride=1)) == 10


def test_action_key_identifies_equal_pushes(export: ModuleType) -> None:
    a = np.array([2.0, 0.123456789, 150.5], dtype=np.float64)
    b = a.astype(np.float32).astype(np.float64)
    assert export.action_key(a) == export.action_key(b)
    assert export.action_key(a) != export.action_key(np.array([1.0, 0.123456789, 150.5]))
    assert export.action_dict(a) == {"object_id": 2, "angle": 0.123, "magnitude": 150.5}


def test_coverage_counts_repeats_only_while_an_object_is_unpushed(export: ModuleType) -> None:
    c = export.coverage([2, 2, 2, 0, 1, 1], [0, 1, 2])
    assert c.distinct == 3 and c.n_objects == 3
    assert c.repeats_while_unpushed == 2  # rounds 2 and 3; round 6 comes after full coverage
    assert c.all_pushed_by == 5
    assert c.max_share == 0.5
    stuck = export.coverage([1] * 10, [0, 1, 2, 3])
    assert (stuck.distinct, stuck.repeats_while_unpushed, stuck.all_pushed_by) == (1, 9, None)
    assert stuck.max_share == 1.0
    with pytest.raises(ValueError):
        export.coverage([5], [0, 1])


def test_pick_units_takes_the_first_matching(export: ModuleType) -> None:
    assert export.pick_units([2, 4, 2, 3, 3, 4], 2, 3) == [1, 3]
    with pytest.raises(RuntimeError):
        export.pick_units([2, 2, 3], 2, 3)


def test_aggregate_sums_scene_summaries(export: ModuleType) -> None:
    def cell(pushed: list[int], n: int) -> dict:
        c = export.coverage(pushed, list(range(n)))
        return {
            "distinct": c.distinct,
            "repeats_while_unpushed": c.repeats_while_unpushed,
            "all_pushed_by": c.all_pushed_by,
            "max_share": c.max_share,
            "mass_rel_error_first": 0.5,
            "mass_rel_error_last": 0.1,
        }

    entries = [
        {"n_objects": 3, "summary": {"s": cell([0, 1, 2, 0], 3)}},
        {"n_objects": 4, "summary": {"s": cell([3, 3, 3, 3], 4)}},
    ]
    agg = export.aggregate(entries, ["s"])["s"]
    assert agg["distinct_total"] == 4 and agg["objects_total"] == 7
    assert agg["scenes_all_pushed"] == 1
    assert agg["repeats_while_unpushed_total"] == 3
    assert agg["mean_mass_rel_error_last"] == 0.1
