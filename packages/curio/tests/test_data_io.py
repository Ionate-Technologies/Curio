"""Dataset pipeline: shard schema, determinism, split disjointness, replay, config agreement."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from curio.data.reader import iter_batches, load_shard, load_split
from curio.data.splits import MULTI_SPLITS, SPLITS, scene_seed_for
from curio.data.writer import OPTIONAL_META_KEYS, ROW_SCHEMA, generate_split
from curio.env import RANGES, Action, generate_scene, simulate
from curio.env.scene import DT, RECORD_EVERY, T
from curio.utils.config import load_config

REPO = Path(__file__).resolve().parents[3]
N_SMALL = 5
SEED = 7


def _arrays_equal(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> None:
    for key in ROW_SCHEMA:
        assert a[key].dtype == b[key].dtype, key
        assert a[key].tobytes() == b[key].tobytes(), key


@pytest.fixture(scope="module")
def small_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Every split with N_SMALL rows; shard_size=2 so multi-shard concatenation is exercised."""
    out = tmp_path_factory.mktemp("data")
    for name in SPLITS:
        generate_split(name, N_SMALL, SEED, out, shard_size=2)
    return out


def test_roundtrip_schema(small_dir: Path) -> None:
    shards = sorted((small_dir / "train").glob("shard_*.npz"))
    assert [p.name for p in shards] == ["shard_00000.npz", "shard_00001.npz", "shard_00002.npz"]
    raw = load_shard(shards[0])
    assert raw["preset"].shape == () and str(raw["preset"]) == "train"
    assert raw["base_seed"].dtype == np.int64 and int(raw["base_seed"]) == SEED

    data = load_split(small_dir, "train")
    assert (data["preset"], data["split"], data["base_seed"]) == ("train", "train", SEED)
    for key, (row_shape, dtype) in ROW_SCHEMA.items():
        assert data[key].dtype == dtype, key
        assert data[key].shape == (N_SMALL, *row_shape), key
    expected_seeds = [scene_seed_for(SEED, "train", i) for i in range(N_SMALL)]
    assert data["scene_seed"].tolist() == expected_seeds
    assert np.isfinite(data["obs"]).all()
    # Padded slots are all zero, real slots carry positive mass labels.
    assert not data["obs"].transpose(0, 2, 1, 3)[~data["mask"]].any()
    assert (data["hidden"][data["mask"]][:, 0] > 0).all()


def test_obs_matches_simulation_and_has_no_hidden(small_dir: Path) -> None:
    """obs is Trajectory.obs cast to float32, nothing more: no hidden property leaks in."""
    data = load_split(small_dir, "val")
    for i in range(N_SMALL):
        seed, preset = int(data["scene_seed"][i]), data["preset"]
        scene = generate_scene(seed, RANGES[preset])
        traj = simulate(scene, Action.from_array(data["action"][i]))
        np.testing.assert_array_equal(data["obs"][i], traj.obs.astype(np.float32))
        np.testing.assert_array_equal(data["hidden"][i], traj.hidden.astype(np.float32))
        np.testing.assert_array_equal(data["contacts"][i], traj.contacts)
        np.testing.assert_array_equal(data["statics"][i], traj.statics.astype(np.float32))
        # Stored float32 action is exactly the action simulated (no precision lost on disk).
        np.testing.assert_array_equal(data["action"][i].astype(np.float64), traj.action)


def test_regenerate_identical(small_dir: Path, tmp_path: Path) -> None:
    generate_split("test_ood_mass", N_SMALL, SEED, tmp_path, shard_size=2)
    _arrays_equal(load_split(small_dir, "test_ood_mass"), load_split(tmp_path, "test_ood_mass"))


def test_shard_size_and_workers_do_not_change_data(small_dir: Path, tmp_path: Path) -> None:
    generate_split("train", N_SMALL, SEED, tmp_path, shard_size=4, workers=2)
    _arrays_equal(load_split(small_dir, "train"), load_split(tmp_path, "train"))


def test_regenerating_smaller_removes_stale_shards(tmp_path: Path) -> None:
    generate_split("val", 3, SEED, tmp_path, shard_size=1)
    generate_split("val", 1, SEED, tmp_path, shard_size=1)
    assert len(load_split(tmp_path, "val")["scene_seed"]) == 1


def test_old_format_shards_without_new_metadata_still_load(tmp_path: Path) -> None:
    """Shards written before `kind`/`n_total` existed (e.g. a dataset generated with the old
    writer) must load exactly as before."""
    generate_split("val", N_SMALL, SEED, tmp_path / "new", shard_size=2)
    new = load_split(tmp_path / "new", "val")
    old_dir = tmp_path / "old" / "val"
    old_dir.mkdir(parents=True)
    for path in sorted((tmp_path / "new" / "val").glob("shard_*.npz")):
        raw = load_shard(path)
        assert int(raw["n_total"]) == N_SMALL and str(raw["kind"]) == "single"
        legacy = {k: v for k, v in raw.items() if k not in OPTIONAL_META_KEYS}
        np.savez_compressed(old_dir / path.name, **legacy)
    old = load_split(tmp_path / "old", "val")
    _arrays_equal(new, old)
    assert set(old) == set(new)
    assert "n_total" not in load_shard(old_dir / "shard_00000.npz")


@pytest.mark.parametrize("victim", ["shard_00001.npz", "shard_00002.npz"])
def test_partial_split_is_rejected(tmp_path: Path, victim: str) -> None:
    """A missing shard (interrupted run, lost file) must fail loudly, not load short."""
    generate_split("val", N_SMALL, SEED, tmp_path, shard_size=2)
    (tmp_path / "val" / victim).unlink()
    with pytest.raises(ValueError, match="incomplete split.*n_total=5"):
        load_split(tmp_path, "val")


def test_mixed_n_total_is_rejected(tmp_path: Path) -> None:
    generate_split("val", N_SMALL, SEED, tmp_path, shard_size=2)
    path = tmp_path / "val" / "shard_00000.npz"
    raw = load_shard(path)
    np.savez_compressed(path, **{k: v for k, v in raw.items() if k != "n_total"})
    with pytest.raises(ValueError, match="n_total"):
        load_split(tmp_path, "val")


def test_single_reader_rejects_multi_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="load_multi_split"):
        load_split(tmp_path, "multi_val")


def test_split_seeds_disjoint() -> None:
    seeds = {
        name: {scene_seed_for(0, name, i) for i in range(2000)}
        for name in ("train", "val", "test_id")
    }
    assert all(len(s) == 2000 for s in seeds.values())
    assert not seeds["train"] & seeds["val"]
    assert not seeds["train"] & seeds["test_id"]
    assert not seeds["val"] & seeds["test_id"]


@pytest.mark.parametrize("split", sorted(n for n in SPLITS if n.startswith("test_ood")))
def test_ood_hidden_in_range(small_dir: Path, split: str) -> None:
    data = load_split(small_dir, split)
    ranges = RANGES[SPLITS[split].preset]
    hidden = data["hidden"][data["mask"]]
    for col, axis in enumerate(("mass", "friction", "elasticity")):
        lo, hi = (np.float32(v) for v in getattr(ranges, axis))
        assert ((hidden[:, col] >= lo) & (hidden[:, col] <= hi)).all(), axis
    n_obj = data["mask"].sum(axis=1)
    assert ((n_obj >= ranges.n_objects[0]) & (n_obj <= ranges.n_objects[1])).all()


def test_iter_batches(small_dir: Path) -> None:
    data = load_split(small_dir, "train")
    batches = list(iter_batches(data, 2))
    assert [len(b["scene_seed"]) for b in batches] == [2, 2, 1]
    assert (
        np.concatenate([b["scene_seed"] for b in batches]).tolist() == data["scene_seed"].tolist()
    )
    assert batches[0]["preset"] == "train"
    shuffled = list(iter_batches(data, 2, rng=np.random.default_rng(0)))
    got = np.concatenate([b["scene_seed"] for b in shuffled])
    assert sorted(got.tolist()) == sorted(data["scene_seed"].tolist())


def test_missing_split_message(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="scripts/generate_data.py --split val"):
        load_split(tmp_path, "val")


def test_ood_yaml_matches_code() -> None:
    doc = load_config(REPO / "configs" / "ood_splits.yaml")["splits"]
    assert set(doc) == set(SPLITS)
    for name, entry in doc.items():
        preset = SPLITS[name].preset
        assert entry["preset"] == preset, name
        code_ranges = {k: list(v) for k, v in asdict(RANGES[preset]).items()}
        assert entry["ranges"] == code_ranges, name
    multi = load_config(REPO / "configs" / "ood_splits.yaml")["multi_splits"]
    assert multi == {name: spec.preset for name, spec in MULTI_SPLITS.items()}


def test_data_default_yaml_matches_code() -> None:
    cfg = load_config(REPO / "configs" / "data_default.yaml")
    assert cfg["n_train"] == 2000 and cfg["eval_fraction"] == 0.1
    assert cfg["n_experiments"] == 1  # the default invocation stays single-experiment
    sim = cfg["simulator"]
    assert sim["T"] == T and sim["dt"] == DT and sim["record_every"] == RECORD_EVERY
