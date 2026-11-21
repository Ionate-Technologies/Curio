"""scripts/export_site_data.py: the pieces that decide what the website shows.

Fast checks only (no checkpoints, no datasets): label stripping, the prediction-file layout,
the calibration-report parser on both report formats, the generic active-loop section and the
JSON safety of the output.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from curio.data.replay import simulate_seed
from curio.eval.runner import LABEL_KEYS
from curio.models.baselines import ConstantVelocity

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "export_site_data.py"


@pytest.fixture(scope="module")
def export() -> ModuleType:
    spec = importlib.util.spec_from_file_location("export_site_data", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["export_site_data"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_model_inputs_carry_no_labels(export: ModuleType) -> None:
    batch = export.model_inputs(simulate_seed(3))
    assert not set(batch) & LABEL_KEYS
    assert set(batch) == {"obs", "mask", "statics", "static_mask", "action"}
    assert batch["obs"].dtype == np.float32 and batch["obs"].shape[0] == 1


def test_rollout_frames_layout(export: ModuleType) -> None:
    traj = simulate_seed(3)
    n = int(traj.mask.sum())
    frames, errors = export.rollout_frames(ConstantVelocity(), traj, history=2)
    assert len(frames) == len(errors) == traj.obs.shape[0]
    assert all(len(f) == n and all(len(o) == 3 for o in f) for f in frames)
    ids = np.flatnonzero(traj.mask)
    for t in (0, 1):  # copied from the truth
        assert frames[t] == [
            [round(float(v), 3) for v in (traj.obs[t, i, 0], traj.obs[t, i, 1], traj.obs[t, i, 4])]
            for i in ids
        ]
        assert errors[t] == 0.0
    # angle carried forward from the last true frame; constant velocity drifts with time
    assert all(frames[t][k][2] == frames[1][k][2] for t in range(2, 100) for k in range(n))
    assert errors[-1] > errors[5] > 0.0


def test_scene_stats_counts_onsets(export: ModuleType) -> None:
    traj = simulate_seed(3)
    s = export.trajectory_stats(traj)
    flags = traj.contacts[:, traj.mask]
    rising = flags & ~np.vstack([np.zeros((1, flags.shape[1]), bool), flags[:-1]])
    assert s.contact_onsets == int(rising.sum())
    assert s.n_objects == int(traj.mask.sum())
    assert s == export.trajectory_stats(simulate_seed(3))  # deterministic


OLD_REPORT = """calibration over 60300 real object-steps
coverage@0.50 0.124  coverage@0.90 0.271 (calibrated = level)
coverage@0.90 per dim: x 0.225  y 0.299  vx 0.248  vy 0.313
reliability: 0.10->0.03  0.50->0.12  0.95->0.32
NLL 222.759 (std floor 0.001)
Spearman(std, error) 0.859 over 60300 points
            std range  mean std  mean err  count
    [0.00064, 0.0568]    0.0202    0.0751   6030
           [4.77, 48]       8.5      61.9   6030"""

NEW_REPORT = (
    "calibration over 100 real object-steps\n"
    "Gaussian mean+-z*std: coverage@0.50 0.200  coverage@0.90 0.400 "
    "(perfectly calibrated K=5: 0.420 / 0.800)\n"
    "t predictive mean+-t*sqrt(1+1/K)*std_ddof1: coverage@0.50 0.300  coverage@0.90 0.600 "
    "(calibrated = level)\n"
    """Gaussian coverage@0.90 per dim: x 0.1  y 0.2  vx 0.3  vy 0.4
reliability: 0.10->0.04
NLL nan (std floor 0.001)
Spearman(std, error) 0.5 over 100 points"""
)


def test_parse_calibration_old_format(export: ModuleType) -> None:
    c = export.parse_calibration(OLD_REPORT)
    assert c["n_points"] == 60300
    assert c["coverage"] == [
        {"method": "gaussian", "level": 0.5, "coverage": 0.124},
        {"method": "gaussian", "level": 0.9, "coverage": 0.271},
    ]
    assert c["per_dim_90"] == {"x": 0.225, "y": 0.299, "vx": 0.248, "vy": 0.313}
    assert c["reliability"][1] == {"level": 0.5, "coverage": 0.12}
    assert c["nll"] == 222.759 and c["spearman"] == {"rho": 0.859, "n": 60300}
    assert len(c["bins"]) == 2 and c["bins"][1]["std_hi"] == 48.0
    assert c["text"] == OLD_REPORT


def test_parse_calibration_new_format(export: ModuleType) -> None:
    c = export.parse_calibration(NEW_REPORT)
    gauss = [x for x in c["coverage"] if x["method"] == "gaussian"]
    t = [x for x in c["coverage"] if x["method"] == "t_predictive"]
    assert [x["reference"] for x in gauss] == [0.42, 0.8] and gauss[0]["reference_k"] == 5
    assert [x["coverage"] for x in t] == [0.3, 0.6]
    assert c["per_dim_90"]["vy"] == 0.4
    assert math.isnan(c["nll"])
    assert export.clean(c)["nll"] is None


def test_active_section_is_generic(export: ModuleType, tmp_path: Path) -> None:
    strategies = ["random", "disagreement_naive", "info_gain_naive"]
    cell = {"mean": 1.0, "ci": 0.1, "n": 3}
    summary = {
        s: {"mass_rel": {str(b): dict(cell, mean=float(b)) for b in (10, 0, 2)}} for s in strategies
    }
    summary["info_gain_naive"]["mass_rel"]["2"]["diff"] = float("nan")
    doc = {
        "meta": {"args": {"scenes": 3, "seeds": "0,1", "budget": 10, "out": "x"}, "n_units": 6},
        "summary": summary,
    }
    (tmp_path / "summary.json").write_text(json.dumps(doc))
    sec = export.active_section(tmp_path, "learned_ensemble")
    assert sec["strategies"] == strategies and sec["metrics"] == ["mass_rel"]
    assert [c["budget"] for c in sec["curves"]["random"]["mass_rel"]] == [0, 2, 10]
    assert sec["seeds"] == [0, 1] and sec["n_units"] == 6 and "out" not in sec["settings"]
    out = tmp_path / "out.json"
    export.write_json(out, export.clean(sec))
    back = json.loads(out.read_text())
    assert back["curves"]["info_gain_naive"]["mass_rel"][1]["diff"] is None


def test_active_section_pairs_against_heuristic_from_rows(
    export: ModuleType, tmp_path: Path
) -> None:
    strategies = ["random", "heuristic", "info_gain"]
    cell = {"mean": 0.0, "ci": 0.0, "n": 2}
    summary = {s: {"mass_rel": {"0": dict(cell), "1": dict(cell)}} for s in strategies}
    diag = [{"round": 0, "std_pushed": float("nan"), "n_pushed": 0.0}]
    doc = {
        "meta": {"args": {"scenes": 2, "seeds": "0", "budget": 1}, "n_units": 2},
        "summary": summary,
        "logmass_diagnostic_random": diag,
    }
    (tmp_path / "summary.json").write_text(json.dumps(doc))
    values = {"random": (5.0, 5.0), "heuristic": (2.0, 4.0), "info_gain": (1.0, 2.0)}
    rows = [
        {"seed": 0, "scene": u, "strategy": s, "round": b, "mass_rel": v[u] + b}
        for s, v in values.items()
        for u in (0, 1)
        for b in (0, 1)
    ]
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    sec = export.active_section(tmp_path, "learned_ensemble")
    paired = sec["paired_against"]
    assert paired["source"].endswith("rows.json") and set(paired) == {"source", "heuristic"}
    cells = paired["heuristic"]["info_gain"]["mass_rel"]
    # per-unit differences (1 - 2, 2 - 4) = (-1, -2): mean -1.5, 1.96 * std / sqrt(2) = 0.98
    assert [c["budget"] for c in cells] == [0, 1]
    assert cells[1]["diff"] == pytest.approx(-1.5) and cells[1]["n"] == 2
    assert cells[1]["diff_ci"] == pytest.approx(1.96 * math.sqrt(0.5) / math.sqrt(2))
    assert "heuristic" not in paired["heuristic"]
    out = export.clean(sec)
    assert out["logmass_diagnostic_random"][0]["std_pushed"] is None


def test_active_ood_section_keys_runs_by_preset(export: ModuleType, tmp_path: Path) -> None:
    cell = {"mean": 0.0, "ci": 0.0, "n": 1}
    dirs = []
    for preset in ("ood_objects", "ood_mass", "train"):
        d = tmp_path / preset
        d.mkdir()
        args = {"scenes": 1, "seeds": "0", "budget": 1, "preset": preset}
        summary = {"random": {"mass_rel": {"0": cell}}}
        doc = {"meta": {"args": args, "n_units": 1}, "summary": summary}
        (d / "summary.json").write_text(json.dumps(doc))
        dirs.append(d)
    sec = export.active_ood_section(dirs[:2], "learned_ensemble")
    assert sec["presets"] == ["ood_objects", "ood_mass"]
    assert sec["runs"]["ood_mass"]["shift"] == [
        {"property": "mass", "train": [0.5, 2.0], "preset": [3.0, 5.0]}
    ]
    assert sec["runs"]["ood_objects"]["shift"][0]["property"] == "n_objects"
    with pytest.raises(FileNotFoundError):
        export.active_ood_section([tmp_path / "missing"], "learned_ensemble")
    with pytest.raises(ValueError):
        export.active_ood_section(dirs[2:], "learned_ensemble")
    with pytest.raises(ValueError):
        export.active_ood_section([dirs[1], dirs[1]], "learned_ensemble")
    default = export.parse_args([]).active_learned_ood
    assert [p.name for p in default] == [f"run4_{p}" for p in export.OOD_PRESETS]


def test_stacked_pairs_needs_contact_rest_and_overlap(export: ModuleType) -> None:
    frame = np.zeros((6, 8))
    mask = np.zeros(6, dtype=bool)
    mask[:2] = True
    frame[:2, 7] = 20.0  # two circles (shape 0) of radius 20
    frame[0, :2] = (400.0, 20.0)
    frame[1, :2] = (405.0, 60.0)  # resting on object 0
    assert export.stacked_pairs(frame, mask) == 1
    moving = frame.copy()
    moving[1, 2] = 50.0
    assert export.stacked_pairs(moving, mask) == 0
    apart = frame.copy()
    apart[1, :2] = (460.0, 20.0)  # side by side on the floor
    assert export.stacked_pairs(apart, mask) == 0


def test_has_feature(export: ModuleType) -> None:
    base = export.SceneStats(3, 0, 10, export.MANY_COLLISIONS, 0, 0)
    assert export.has_feature(base, "collisions")
    assert not export.has_feature(base, "stacked")
    assert export.has_feature(export.SceneStats(3, 0, 10, 1, 0, 1), "stacked")
    with pytest.raises(ValueError):
        export.has_feature(base, "nope")


def test_write_json_refuses_nan(export: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        export.write_json(tmp_path / "x.json", {"a": float("nan")})


def test_logmass_check_section_keeps_both_lookup_numbers(
    export: ModuleType, tmp_path: Path
) -> None:
    """The revised and the original lookup comparison are both copied, with per-member pairs."""
    ens = {"nll_head_same_rows": -0.83, "nll_lookup": -0.81, "nll_lookup_mixture_mean": -0.89}
    doc = {
        "members": ["a\\m1.pt", "m2.pt"],
        "split": "multi_val",
        "scenes": 5,
        "budgets": [0, 1],
        "accepted": True,
        "criteria": [{"name": "4 val NLL", "pass": True, "value": "-0.83 vs -0.81"}],
        "ensemble": {"c0": {"n": 3}, **ens},
        "per_member": [
            {"nll_head_same_rows": -0.80, "nll_lookup": -0.78},
            {"nll_head_same_rows": -0.70, "nll_lookup": -0.69},
        ],
    }
    path = tmp_path / "check.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    out = export.logmass_check_section(path)
    assert out["nll_lookup"] == -0.81
    assert out["nll_lookup_mixture_mean"] == -0.89
    assert out["per_member_nll"][0] == {"member": "a/m1.pt", "nll_head": -0.80, "nll_lookup": -0.78}
    assert out["strata"] == {"c0": {"n": 3}}


def test_mass_diagnosis_section_copies_both_sides(export: ModuleType, tmp_path: Path) -> None:
    def write(name: str, err: float) -> Path:
        doc = {
            "meta": {"members": ["runs\\x.pt"], "wall_seconds": 12.0, "budget": 10},
            "per_preset": {"ood_mass": {"model_rel_err": err}},
            "probe": {"train_fit_on_train": {"rel_err": 0.1}},
        }
        p = tmp_path / name
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p

    out = export.mass_diagnosis_section(write("b.json", 0.39), write("a.json", 0.014))
    assert out["before"]["per_preset"]["ood_mass"]["model_rel_err"] == 0.39
    assert out["after"]["per_preset"]["ood_mass"]["model_rel_err"] == 0.014
    assert "wall_seconds" not in out["after"]["meta"]
    assert out["after"]["meta"]["members"] == ["runs/x.pt"]
