"""Multi-experiment ("scene-set") datasets: several experiments on the same scene.

Milestones 2-5 need more than one experiment per scene: the fitted-engine baseline fits hidden
properties from a budget of experiments, the context encoder reads an object's history across
experiments, and the active-learning test bed gives an agent 1-10 experiments on a fresh scene
and scores it on held-out experiments in that same scene.

Every experiment of a row starts from the SAME initial scene state with a different impulse:
the scene is reset between experiments rather than carried over from where the last one ended.
That makes the experiments independent (their order does not matter, so any subset is a valid
budget and any other subset a valid held-out set) and exactly reproducible from
(scene_seed, preset, action) alone. Object persistence across experiments is left for v2.

Actions of a scene come from their own stream, `multi_action_rng(scene_seed)`, drawn in order,
so the first k actions of an E-experiment row equal a k-experiment row (budgets nest). The
stream differs from the single-experiment `action_rng`, and multi splits draw scene seeds from
their own namespaces (see `curio.data.splits.MULTI_SPLITS`), so no multi scene appears in any
single-experiment split.

Shard keys, `<out_dir>/<split>/shard_NNNNN.npz` (N scenes, E experiments per scene):
    obs          float32 [N, E, T, MAX_OBJ, OBS_DIM]
    action       float32 [N, E, 3]                  object_id, angle, magnitude
    contacts     bool    [N, E, T, MAX_OBJ]
    mask         bool    [N, MAX_OBJ]               per scene (identical in every experiment)
    hidden       float32 [N, MAX_OBJ, 3]            labels only, per scene
    scene_seed   int64   [N]
    statics      float32 [N, MAX_STATIC, 5]
    static_mask  bool    [N, MAX_STATIC]
    preset, split, kind ("multi")   0-d unicode
    base_seed, n_experiments, n_total (scenes in the whole split)   0-d int64
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from curio.data.reader import check_complete, check_keys, read_npz
from curio.data.splits import get_multi_split, scene_seed_for
from curio.data.writer import (
    KIND_MULTI,
    KIND_SINGLE,
    META_KEYS,
    ROW_SCHEMA,
    SHARD_PATTERN,
    prepare_split_dir,
    shard_meta,
    write_npz,
)
from curio.env.actions import Action, sample_action
from curio.env.generator import RANGES, generate_scene
from curio.env.scene import MAX_OBJ, MAX_STATIC, OBS_DIM, T
from curio.env.simulate import simulate

MULTI_ACTION_SPAWN_KEY: tuple[int, ...] = (2,)
"""Spawn key of the multi-experiment action stream. `action_rng` (single experiments) uses (1,)
and scene generation uses the empty key, so all three streams are independent."""

PER_EXPERIMENT: dict[str, tuple[tuple[int, ...], type[np.generic]]] = {
    "obs": ((T, MAX_OBJ, OBS_DIM), np.float32),
    "contacts": ((T, MAX_OBJ), np.bool_),
    "action": ((3,), np.float32),
}
"""Arrays with an experiment axis: key -> (shape of one experiment, dtype)."""

PER_SCENE: dict[str, tuple[tuple[int, ...], type[np.generic]]] = {
    "mask": ((MAX_OBJ,), np.bool_),
    "hidden": ((MAX_OBJ, 3), np.float32),
    "scene_seed": ((), np.int64),
    "statics": ((MAX_STATIC, 5), np.float32),
    "static_mask": ((MAX_STATIC,), np.bool_),
}
"""Arrays shared by all experiments of a scene: key -> (shape of one scene, dtype)."""

MULTI_META_KEYS: tuple[str, ...] = (*META_KEYS, "kind", "n_experiments", "n_total")
"""0-d metadata; all required (multi shards never existed without them)."""

VIEW_KEYS: tuple[str, ...] = ("obs", "action", "mask", "statics", "static_mask")
"""What `experiment_view` exposes: observations only, never `hidden`, `contacts` or the seed."""

DEFAULT_SHARD_SIZE: int = 100
"""Scenes per shard. A 16-experiment scene is ~16x a single row, so shards hold fewer rows."""


def multi_action_rng(scene_seed: int) -> np.random.Generator:
    """Generator for a scene's experiment actions, independent of scene generation and of the
    single-experiment default action."""
    seq = np.random.SeedSequence(scene_seed, spawn_key=MULTI_ACTION_SPAWN_KEY)
    return np.random.default_rng(seq)


def multi_actions(scene_seed: int, n_objects: int, n_experiments: int) -> list[Action]:
    """The scene's first `n_experiments` actions, drawn in order from `multi_action_rng`.

    Drawing sequentially from one stream is what gives the prefix property: the first k actions
    do not depend on how many are drawn after them. Angle and magnitude are rounded to float32
    before simulating (as in `curio.data.writer.default_action`) so the stored action is exactly
    the impulse that was run and every experiment re-simulates bit-exactly from disk.
    """
    rng = multi_action_rng(scene_seed)
    out: list[Action] = []
    for _ in range(n_experiments):
        a = sample_action(rng, n_objects)
        out.append(Action(a.object_id, float(np.float32(a.angle)), float(np.float32(a.magnitude))))
    return out


def generate_scene_set(scene_seed: int, preset: str, n_experiments: int) -> dict[str, np.ndarray]:
    """One row: the scene for `scene_seed` under `preset`, run with each of its actions.

    Each experiment simulates the freshly built scene (a new Pymunk space every time), i.e. the
    scene is reset between experiments.
    """
    scene = generate_scene(scene_seed, RANGES[preset])
    trajs = [simulate(scene, a) for a in multi_actions(scene_seed, scene.n_objects, n_experiments)]
    first = trajs[0]
    row: dict[str, np.ndarray] = {
        key: np.stack([np.asarray(getattr(tr, key)) for tr in trajs]).astype(dtype)
        for key, (_shape, dtype) in PER_EXPERIMENT.items()
    }
    for key, (_shape, dtype) in PER_SCENE.items():
        row[key] = np.asarray(getattr(first, key)).astype(dtype)
    return row


def _run(job: tuple[int, str, int]) -> dict[str, np.ndarray]:
    """Pool worker; module-level so it pickles under Windows' spawn start method."""
    return generate_scene_set(*job)


def generate_multi_split(
    split: str,
    n_scenes: int,
    n_experiments: int,
    base_seed: int,
    out_dir: str | Path,
    shard_size: int = DEFAULT_SHARD_SIZE,
    workers: int = 1,
) -> list[Path]:
    """Simulate `n_scenes` scenes x `n_experiments` experiments of a multi split; returns shard
    paths in order.

    Row `i` is the scene `scene_seed_for(base_seed, split, i)`, so the data is a pure function
    of (split, n_scenes, n_experiments, base_seed) and independent of shard size and worker
    count. Old shards are removed first and every shard records `n_total`, exactly as in
    `curio.data.writer.generate_split`.
    """
    if n_scenes < 1:
        raise ValueError(f"n_scenes must be >= 1, got {n_scenes}")
    if n_experiments < 1:
        raise ValueError(f"n_experiments must be >= 1, got {n_experiments}")
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}")
    preset = get_multi_split(split).preset
    split_dir = prepare_split_dir(out_dir, split)
    meta = shard_meta(split, preset, base_seed, KIND_MULTI, n_scenes)
    meta["n_experiments"] = np.array(n_experiments, dtype=np.int64)

    pool = multiprocessing.Pool(workers) if workers > 1 else None
    paths: list[Path] = []
    try:
        for k, start in enumerate(range(0, n_scenes, shard_size)):
            stop = min(n_scenes, start + shard_size)
            jobs = [
                (scene_seed_for(base_seed, split, i), preset, n_experiments)
                for i in range(start, stop)
            ]
            if pool is not None:
                rows = pool.map(_run, jobs, chunksize=max(1, len(jobs) // (4 * workers)))
            else:
                rows = [_run(job) for job in jobs]
            arrays = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
            arrays.update(meta)
            path = split_dir / SHARD_PATTERN.format(k)
            write_npz(path, arrays)
            paths.append(path)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return paths


def load_multi_shard(path: str | Path) -> dict[str, np.ndarray]:
    """Read one multi-experiment shard and check keys, dtypes and shapes."""
    path = Path(path)
    data = read_npz(path)
    kind = str(data["kind"]) if "kind" in data else KIND_SINGLE
    if kind != KIND_MULTI:
        raise ValueError(
            f"{path}: this is a {kind}-experiment shard (kind={kind!r}); load it with "
            "curio.data.reader.load_split, not load_multi_split"
        )
    check_keys(path, data, {*PER_EXPERIMENT, *PER_SCENE, *MULTI_META_KEYS}, set())
    for key in MULTI_META_KEYS:
        if data[key].shape != ():
            raise ValueError(f"{path}: {key} must be a 0-d array, got shape {data[key].shape}")
    n = data["scene_seed"].shape[0] if data["scene_seed"].ndim == 1 else -1
    e = int(data["n_experiments"])
    expected = {key: ((n, e, *shape), dtype) for key, (shape, dtype) in PER_EXPERIMENT.items()}
    expected.update({key: ((n, *shape), dtype) for key, (shape, dtype) in PER_SCENE.items()})
    for key, (shape, dtype) in expected.items():
        arr = data[key]
        if arr.dtype != dtype or arr.shape != shape:
            raise ValueError(
                f"{path}: {key} has {arr.dtype}{list(arr.shape)}, "
                f"expected {np.dtype(dtype)}{list(shape)}"
            )
    return data


def load_multi_split(data_dir: str | Path, split: str) -> dict[str, Any]:
    """Concatenate all shards of a multi split in row order.

    Returns the arrays of `PER_EXPERIMENT` and `PER_SCENE` plus `preset`, `split` (str) and
    `base_seed`, `n_experiments` (int). Fails on mixed provenance, on a split that does not
    add up to its recorded `n_total`, and with a pointer to `load_split` for single splits.
    """
    data_dir = Path(data_dir)
    spec = get_multi_split(split)
    split_dir = data_dir / split
    shards = sorted(split_dir.glob("shard_*.npz")) if split_dir.is_dir() else []
    if not shards:
        raise FileNotFoundError(
            f"no shards for split {split!r} in {split_dir}. Generate them with:\n"
            f"  uv run python scripts/generate_data.py --split {split} --out {data_dir}"
        )
    parts = [load_multi_shard(p) for p in shards]
    meta_keys = (*META_KEYS, "n_experiments")
    meta = {key: parts[0][key].item() for key in meta_keys}
    for p, part in zip(shards, parts, strict=True):
        got = {key: part[key].item() for key in meta_keys}
        if got != meta:
            raise ValueError(f"{p}: metadata {got} differs from {shards[0]}: {meta}")
    if meta["split"] != spec.name or meta["preset"] != spec.preset:
        raise ValueError(
            f"{split_dir}: shards say split={meta['split']!r} preset={meta['preset']!r}, "
            f"expected split={spec.name!r} preset={spec.preset!r}"
        )
    check_complete(split_dir, parts)

    out: dict[str, Any] = {
        key: np.concatenate([part[key] for part in parts]) for key in (*PER_EXPERIMENT, *PER_SCENE)
    }
    out["preset"] = str(meta["preset"])
    out["split"] = str(meta["split"])
    out["base_seed"] = int(meta["base_seed"])
    out["n_experiments"] = int(meta["n_experiments"])
    return out


def experiment_view(data: dict[str, Any], scene_idx: int) -> list[dict[str, np.ndarray]]:
    """The experiments of one scene as a list of dicts (`obs [T,6,8]`, `action [3]`, `mask`,
    `statics`, `static_mask`), the input format of `FittedEngine.fit` and context encoders.

    Only observations are exposed: no `hidden` (the labels), no `contacts` (engine ground truth)
    and no `scene_seed` (it regenerates the hidden values), so a consumer of this view cannot
    read the answers by accident.
    """
    n_exp = data["obs"].shape[1]
    return [
        {
            "obs": data["obs"][scene_idx, e],
            "action": data["action"][scene_idx, e],
            "mask": data["mask"][scene_idx],
            "statics": data["statics"][scene_idx],
            "static_mask": data["static_mask"][scene_idx],
        }
        for e in range(n_exp)
    ]


def flatten_experiments(
    data: dict[str, Any], experiments: Sequence[int] | None = None
) -> dict[str, Any]:
    """Multi data in the single-experiment layout (`curio.data.writer.ROW_SCHEMA` keys plus
    `preset`, `split`, `base_seed`), so the eval runner and trainers consume it unchanged.

    Row `r` is scene `r // k`, experiment `experiments[r % k]` (k = number of experiments kept;
    default all). Passing e.g. `range(10, 16)` scores only the held-out experiments of the
    active-learning test bed. Per-scene arrays are repeated for each experiment.
    """
    n_exp = data["obs"].shape[1]
    idx = np.arange(n_exp) if experiments is None else np.asarray(list(experiments), dtype=int)
    if idx.size == 0 or idx.min() < 0 or idx.max() >= n_exp:
        raise ValueError(f"experiments {list(idx)} must be non-empty and lie in [0, {n_exp})")
    k = len(idx)
    out: dict[str, Any] = {}
    for key, (shape, _dtype) in ROW_SCHEMA.items():
        arr = data[key]
        if key in PER_EXPERIMENT:
            out[key] = np.ascontiguousarray(arr[:, idx].reshape(-1, *shape))
        else:
            out[key] = np.repeat(arr, k, axis=0)
    out["preset"] = data["preset"]
    out["split"] = data["split"]
    out["base_seed"] = data["base_seed"]
    return out
