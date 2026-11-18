"""JSON replay export: schema, counts, serialisability, determinism and the hidden-label switch."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from curio.data.replay import REPLAY_VERSION, build_replay, simulate_seed

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "export_replay_json.py"

TOP_KEYS = {"version", "meta", "statics", "objects", "action", "frames", "contacts", "hidden"}
META_KEYS = {
    "seed",
    "preset",
    "dt",
    "record_every",
    "fps",
    "n_frames",
    "world",
    "gravity",
    "engine",
    "engine_version",
}


@pytest.mark.parametrize("seed,preset", [(3, "train"), (4, "ood_objects"), (11, "ood_mass")])
def test_schema_and_counts(seed: int, preset: str) -> None:
    replay = build_replay(seed, preset)
    traj = simulate_seed(seed, preset)
    n_obj = int(traj.mask.sum())

    assert set(replay) == TOP_KEYS
    assert replay["version"] == REPLAY_VERSION
    assert set(replay["meta"]) == META_KEYS
    meta = replay["meta"]
    assert meta["seed"] == seed and meta["preset"] == preset and meta["engine"] == "pymunk"
    assert meta["n_frames"] == traj.obs.shape[0] == len(replay["frames"])
    assert meta["fps"] == pytest.approx(60.0)

    assert len(replay["objects"]) == n_obj == len(replay["hidden"])
    assert [o["id"] for o in replay["objects"]] == list(range(n_obj))
    assert {o["shape"] for o in replay["objects"]} <= {"circle", "box"}
    assert all(
        len(frame) == n_obj and all(len(p) == 3 for p in frame) for frame in replay["frames"]
    )
    assert len(replay["statics"]) == int(traj.static_mask.sum())
    assert all(set(s) == {"kind", "x1", "y1", "x2", "y2"} for s in replay["statics"])
    assert set(replay["action"]) == {"object_id", "angle", "magnitude"}
    assert all(set(h) == {"mass", "friction", "elasticity"} for h in replay["hidden"])
    assert all(0 <= t < meta["n_frames"] and 0 <= i < n_obj for t, i in replay["contacts"])

    # Values match the trajectory up to rounding.
    frames = np.array(replay["frames"])
    np.testing.assert_allclose(frames[..., :2], traj.obs[:, :n_obj, :2], atol=1e-3)
    np.testing.assert_allclose(frames[..., 2], traj.obs[:, :n_obj, 4], atol=1e-3)


def test_json_serialisable_and_deterministic() -> None:
    a = json.dumps(build_replay(7, "train"), allow_nan=False)
    b = json.dumps(build_replay(7, "train"), allow_nan=False)
    assert a == b
    assert json.loads(a)["meta"]["seed"] == 7


def test_optional_fields() -> None:
    replay = build_replay(7, include_hidden=False, include_velocities=True, with_action=False)
    assert "hidden" not in replay
    assert replay["action"] is None
    assert np.array(replay["velocities"]).shape == np.array(replay["frames"]).shape


def test_decimals() -> None:
    replay = build_replay(7, decimals=1)
    x = replay["frames"][10][0][0]
    assert x == round(x, 1)


def test_cli_no_include_hidden_drops_key(tmp_path: Path) -> None:
    with_hidden, without = tmp_path / "a.json", tmp_path / "b.json"
    base = [sys.executable, str(SCRIPT), "--seed", "5", "--preset", "ood_friction"]
    subprocess.run([*base, "--out", str(with_hidden)], check=True, cwd=REPO_ROOT)
    subprocess.run([*base, "--out", str(without), "--no-include-hidden"], check=True, cwd=REPO_ROOT)
    a = json.loads(with_hidden.read_text(encoding="utf-8"))
    b = json.loads(without.read_text(encoding="utf-8"))
    assert "hidden" in a
    assert "hidden" not in b
    assert a["frames"] == b["frames"]
