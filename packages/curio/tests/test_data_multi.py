"""Multi-experiment ("scene-set") datasets: schema, determinism, prefix property, shared
initial state, bit-exact replay, seed disjointness, label hygiene and eval-runner interop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from curio.data.multi import (
    PER_EXPERIMENT,
    PER_SCENE,
    VIEW_KEYS,
    experiment_view,
    flatten_experiments,
    generate_multi_split,
    load_multi_shard,
    load_multi_split,
)
from curio.data.reader import load_shard, load_split
from curio.data.splits import MULTI_SPLITS, SPLITS, scene_seed_for
from curio.data.writer import ROW_SCHEMA, generate_split
from curio.env import RANGES, Action, generate_scene, simulate
from curio.env.scene import MAX_OBJ, MAX_STATIC, OBS_DIM, T
from curio.eval.runner import evaluate_predictor
from curio.models.baselines import ConstantVelocity

N_SCENES = 3
N_EXP = 4
SEED = 11


def _assert_same(a: dict, b: dict) -> None:
    for key in (*PER_EXPERIMENT, *PER_SCENE):
        assert a[key].dtype == b[key].dtype, key
        assert a[key].tobytes() == b[key].tobytes(), key


@pytest.fixture(scope="module")
def multi_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Every multi split with N_SCENES x N_EXP; shard_size=2 exercises concatenation."""
    out = tmp_path_factory.mktemp("multi")
    for name in MULTI_SPLITS:
        generate_multi_split(name, N_SCENES, N_EXP, SEED, out, shard_size=2)
    return out


def test_schema_shapes_dtypes(multi_dir: Path) -> None:
    shards = sorted((multi_dir / "multi_train").glob("shard_*.npz"))
    assert [p.name for p in shards] == ["shard_00000.npz", "shard_00001.npz"]
    raw = load_multi_shard(shards[0])
    assert str(raw["kind"]) == "multi" and int(raw["n_total"]) == N_SCENES
    assert int(raw["n_experiments"]) == N_EXP

    data = load_multi_split(multi_dir, "multi_train")
    assert (data["preset"], data["split"], data["base_seed"]) == ("train", "multi_train", SEED)
    assert data["n_experiments"] == N_EXP
    n, e = N_SCENES, N_EXP
    expected = {
        "obs": ((n, e, T, MAX_OBJ, OBS_DIM), np.float32),
        "action": ((n, e, 3), np.float32),
        "contacts": ((n, e, T, MAX_OBJ), np.bool_),
        "mask": ((n, MAX_OBJ), np.bool_),
        "hidden": ((n, MAX_OBJ, 3), np.float32),
        "scene_seed": ((n,), np.int64),
        "statics": ((n, MAX_STATIC, 5), np.float32),
        "static_mask": ((n, MAX_STATIC), np.bool_),
    }
    for key, (shape, dtype) in expected.items():
        assert data[key].shape == shape and data[key].dtype == dtype, key
    assert data["scene_seed"].tolist() == [
        scene_seed_for(SEED, "multi_train", i) for i in range(N_SCENES)
    ]
    assert np.isfinite(data["obs"]).all()


def test_determinism_shard_size_and_workers(multi_dir: Path, tmp_path: Path) -> None:
    generate_multi_split("multi_train", N_SCENES, N_EXP, SEED, tmp_path, shard_size=5, workers=2)
    _assert_same(
        load_multi_split(multi_dir, "multi_train"), load_multi_split(tmp_path, "multi_train")
    )


def test_prefix_property(multi_dir: Path, tmp_path: Path) -> None:
    """The first k experiments of an E-experiment row equal a k-experiment row."""
    generate_multi_split("multi_val", N_SCENES, 2, SEED, tmp_path, shard_size=2)
    short = load_multi_split(tmp_path, "multi_val")
    full = load_multi_split(multi_dir, "multi_val")
    for key in PER_EXPERIMENT:
        assert full[key][:, :2].tobytes() == short[key].tobytes(), key
    for key in PER_SCENE:
        assert full[key].tobytes() == short[key].tobytes(), key


def test_experiments_share_the_pre_impulse_scene(multi_dir: Path) -> None:
    """Frame 0 of every experiment is the same scene: identical positions, angles and spins;
    velocities differ from the scene's initial ones only for the pushed object."""
    data = load_multi_split(multi_dir, "multi_test_id")
    for i in range(N_SCENES):
        scene = generate_scene(int(data["scene_seed"][i]), RANGES[data["preset"]])
        n = scene.n_objects
        init_vel = np.array([(o.vx, o.vy) for o in scene.objects], dtype=np.float32)
        frame0 = data["obs"][i, :, 0, :n]  # [E, n, 8]
        for e in range(N_EXP):
            np.testing.assert_array_equal(
                frame0[e, :, [0, 1, 4, 5, 6, 7]], frame0[0, :, [0, 1, 4, 5, 6, 7]]
            )
            pushed = int(data["action"][i, e, 0])
            others = [j for j in range(n) if j != pushed]
            np.testing.assert_array_equal(frame0[e, others, 2:4], init_vel[others])
            assert not np.array_equal(frame0[e, pushed, 2:4], init_vel[pushed])
        # Different experiments really are different pushes.
        assert len({data["action"][i, e].tobytes() for e in range(N_EXP)}) == N_EXP


def test_every_experiment_resimulates_bit_exactly(multi_dir: Path) -> None:
    data = load_multi_split(multi_dir, "multi_test_ood_mass")
    for i in range(N_SCENES):
        scene = generate_scene(int(data["scene_seed"][i]), RANGES[data["preset"]])
        for e in range(N_EXP):
            traj = simulate(scene, Action.from_array(data["action"][i, e]))
            np.testing.assert_array_equal(data["obs"][i, e], traj.obs.astype(np.float32))
            np.testing.assert_array_equal(data["contacts"][i, e], traj.contacts)
            np.testing.assert_array_equal(data["action"][i, e].astype(np.float64), traj.action)
            np.testing.assert_array_equal(data["hidden"][i], traj.hidden.astype(np.float32))
            np.testing.assert_array_equal(data["mask"][i], traj.mask)
            np.testing.assert_array_equal(data["statics"][i], traj.statics.astype(np.float32))


def test_multi_seeds_disjoint_from_single_splits() -> None:
    n = 2000
    single = set().union(*({scene_seed_for(0, name, i) for i in range(n)} for name in SPLITS))
    seen: set[int] = set()
    for name in MULTI_SPLITS:
        seeds = {scene_seed_for(0, name, i) for i in range(n)}
        assert len(seeds) == n
        assert not seeds & single, name
        assert not seeds & seen, name
        seen |= seeds


def test_experiment_view_has_no_labels(multi_dir: Path) -> None:
    data = load_multi_split(multi_dir, "multi_train")
    view = experiment_view(data, 1)
    assert len(view) == N_EXP
    for e, exp in enumerate(view):
        assert set(exp) == set(VIEW_KEYS)
        assert "hidden" not in exp and "contacts" not in exp and "scene_seed" not in exp
        assert exp["obs"].shape == (T, MAX_OBJ, OBS_DIM)
        np.testing.assert_array_equal(exp["obs"], data["obs"][1, e])
        np.testing.assert_array_equal(exp["action"], data["action"][1, e])


def test_flatten_feeds_eval_runner(multi_dir: Path) -> None:
    data = load_multi_split(multi_dir, "multi_test_id")
    flat = flatten_experiments(data)
    for key, (shape, dtype) in ROW_SCHEMA.items():
        assert flat[key].shape == (N_SCENES * N_EXP, *shape) and flat[key].dtype == dtype, key
    # Row r is scene r // E, experiment r % E.
    np.testing.assert_array_equal(flat["obs"][N_EXP + 2], data["obs"][1, 2])
    assert flat["scene_seed"][N_EXP + 2] == data["scene_seed"][1]
    metrics = evaluate_predictor(ConstantVelocity(), flat, batch_size=5)
    assert np.isfinite(metrics["pos_mae"]) and metrics["pos_mae"] > 0

    held_out = flatten_experiments(data, experiments=range(2, 4))
    assert held_out["obs"].shape[0] == N_SCENES * 2
    np.testing.assert_array_equal(held_out["action"][1], data["action"][0, 3])
    with pytest.raises(ValueError):
        flatten_experiments(data, experiments=[N_EXP])


@pytest.mark.parametrize("split", sorted(n for n in MULTI_SPLITS if "_ood_" in n))
def test_ood_multi_in_range(multi_dir: Path, split: str) -> None:
    data = load_multi_split(multi_dir, split)
    ranges = RANGES[MULTI_SPLITS[split].preset]
    hidden = data["hidden"][data["mask"]]
    for col, axis in enumerate(("mass", "friction", "elasticity")):
        lo, hi = (np.float32(v) for v in getattr(ranges, axis))
        assert ((hidden[:, col] >= lo) & (hidden[:, col] <= hi)).all(), axis
    n_obj = data["mask"].sum(axis=1)
    assert ((n_obj >= ranges.n_objects[0]) & (n_obj <= ranges.n_objects[1])).all()


def test_wrong_reader_fails_clearly(multi_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="load_split"):
        load_multi_split(multi_dir, "train")
    with pytest.raises(ValueError, match="load_multi_split"):
        load_split(multi_dir, "multi_train")
    # By content too: a shard handed to the wrong per-shard loader.
    with pytest.raises(ValueError, match="load_multi_split"):
        load_shard(multi_dir / "multi_train" / "shard_00000.npz")
    generate_split("val", 1, SEED, tmp_path)
    with pytest.raises(ValueError, match="load_split"):
        load_multi_shard(tmp_path / "val" / "shard_00000.npz")


def test_partial_multi_split_is_rejected(tmp_path: Path) -> None:
    generate_multi_split("multi_val", N_SCENES, 2, SEED, tmp_path, shard_size=1)
    (tmp_path / "multi_val" / "shard_00001.npz").unlink()
    with pytest.raises(ValueError, match="incomplete split"):
        load_multi_split(tmp_path, "multi_val")


def test_missing_multi_split_message(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="--split multi_val"):
        load_multi_split(tmp_path, "multi_val")
