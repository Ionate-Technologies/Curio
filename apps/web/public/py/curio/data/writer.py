"""Generate dataset splits and write them as compressed `.npz` shards.

Layout: `<out_dir>/<split>/shard_00000.npz`, `shard_00001.npz`, ... Each shard holds up to
`shard_size` experiments. Row `i` of a split is always the experiment with scene seed
`scene_seed_for(base_seed, split, i)`, so the data is a pure function of
(split, n, base_seed) and is identical for any `shard_size` or worker count.

Shard keys (see `ROW_SCHEMA` / `META_KEYS`):
    obs          float32 [N, T, MAX_OBJ, OBS_DIM]  copied untouched from Trajectory.obs
    mask         bool    [N, MAX_OBJ]
    contacts     bool    [N, T, MAX_OBJ]
    action       float32 [N, 3]                    object_id, angle, magnitude
    hidden       float32 [N, MAX_OBJ, 3]           mass, friction, elasticity (labels only)
    scene_seed   int64   [N]
    statics      float32 [N, MAX_STATIC, 5]
    static_mask  bool    [N, MAX_STATIC]
    preset, split        0-d unicode arrays
    base_seed            0-d int64
    kind                 0-d unicode "single"   (new shards only, see OPTIONAL_META_KEYS)
    n_total              0-d int64              rows in the whole split (new shards only)

Partial-run safety: shards of a split are written one by one, so a crash midway would leave a
prefix of the split on disk that loads without complaint. Every new shard therefore records
`n_total`, and the readers reject a split whose rows do not add up to it. Shards written before
`n_total` existed lack the key and are still accepted, so existing datasets stay loadable.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from curio.data.splits import get_split, scene_seed_for
from curio.env.actions import Action, sample_action
from curio.env.generator import RANGES, generate_scene
from curio.env.scene import MAX_OBJ, MAX_STATIC, OBS_DIM, T
from curio.env.simulate import Trajectory, simulate
from curio.utils.seeding import action_rng

ROW_SCHEMA: dict[str, tuple[tuple[int, ...], type[np.generic]]] = {
    "obs": ((T, MAX_OBJ, OBS_DIM), np.float32),
    "mask": ((MAX_OBJ,), np.bool_),
    "contacts": ((T, MAX_OBJ), np.bool_),
    "action": ((3,), np.float32),
    "hidden": ((MAX_OBJ, 3), np.float32),
    "scene_seed": ((), np.int64),
    "statics": ((MAX_STATIC, 5), np.float32),
    "static_mask": ((MAX_STATIC,), np.bool_),
}
"""Per-experiment arrays: key -> (shape of one row, dtype). Stored with a leading N axis."""

META_KEYS: tuple[str, ...] = ("preset", "split", "base_seed")
"""0-d arrays describing the whole shard (provenance, not per-row data)."""

OPTIONAL_META_KEYS: tuple[str, ...] = ("kind", "n_total")
"""0-d metadata written by current writers but absent from older shards, so readers accept a
shard without them. `kind` tells single from multi-experiment shards; `n_total` is the split's
row count, used to detect a partially written split."""

KIND_SINGLE = "single"
KIND_MULTI = "multi"

SHARD_PATTERN = "shard_{:05d}.npz"


def _float32_exact(x: float) -> float:
    return float(np.float32(x))


def default_action(scene_seed: int, n_objects: int) -> Action:
    """The experiment's action, drawn from `action_rng(scene_seed)`.

    Angle and magnitude are rounded to float32 *before* simulating, because shards store actions
    as float32: the stored action is then exactly the one that was run, so every row can be
    re-simulated bit-exactly from what is on disk (a float64 action would not survive the cast,
    and contact dynamics would amplify the rounding).
    """
    a = sample_action(action_rng(scene_seed), n_objects)
    return Action(a.object_id, _float32_exact(a.angle), _float32_exact(a.magnitude))


def generate_experiment(scene_seed: int, preset: str) -> Trajectory:
    """Build the scene for `scene_seed` under `preset` and run its default action."""
    scene = generate_scene(scene_seed, RANGES[preset])
    return simulate(scene, default_action(scene_seed, scene.n_objects))


def _run(job: tuple[int, str]) -> Trajectory:
    """Pool worker; module-level so it pickles under Windows' spawn start method."""
    return generate_experiment(*job)


def shard_meta(
    split: str, preset: str, base_seed: int, kind: str, n_total: int
) -> dict[str, np.ndarray]:
    """0-d metadata arrays shared by single and multi-experiment shards."""
    return {
        "preset": np.array(preset),
        "split": np.array(split),
        "base_seed": np.array(base_seed, dtype=np.int64),
        "kind": np.array(kind),
        "n_total": np.array(n_total, dtype=np.int64),
    }


def _stack(
    trajs: list[Trajectory], split: str, preset: str, base_seed: int, n_total: int
) -> dict[str, np.ndarray]:
    """Turn trajectories into shard arrays with the schema's dtypes."""
    arrays: dict[str, np.ndarray] = {
        key: np.stack([np.asarray(getattr(tr, key)) for tr in trajs]).astype(dtype)
        for key, (_shape, dtype) in ROW_SCHEMA.items()
    }
    arrays.update(shard_meta(split, preset, base_seed, KIND_SINGLE, n_total))
    return arrays


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write via a temp file + rename so an interrupted run never leaves a truncated shard."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def prepare_split_dir(out_dir: str | Path, split: str) -> Path:
    """Create `<out_dir>/<split>` and remove old shards (and stray temp files) from it.

    A smaller re-run must not leave stale shards behind that a loader would concatenate; and
    if this run then crashes, the shards it did write carry `n_total`, so the partial split is
    rejected on load instead of being silently short.
    """
    split_dir = Path(out_dir) / split
    split_dir.mkdir(parents=True, exist_ok=True)
    for old in [*split_dir.glob("shard_*.npz"), *split_dir.glob("shard_*.npz.tmp")]:
        old.unlink()
    return split_dir


def _shard_jobs(
    split: str, preset: str, n: int, base_seed: int, shard_size: int
) -> Iterator[list[tuple[int, str]]]:
    """(scene_seed, preset) jobs for each shard, in row order."""
    for start in range(0, n, shard_size):
        stop = min(n, start + shard_size)
        yield [(scene_seed_for(base_seed, split, i), preset) for i in range(start, stop)]


def generate_split(
    split: str,
    n: int,
    base_seed: int,
    out_dir: str | Path,
    shard_size: int = 1000,
    workers: int = 1,
) -> list[Path]:
    """Simulate `n` experiments of `split` and write them as shards; returns shard paths in order.

    Existing shards in `<out_dir>/<split>` are removed first so a smaller re-run cannot leave
    stale shards behind that `load_split` would silently concatenate. With `workers > 1`, an
    order-preserving `Pool.map` is used, so the output does not depend on the worker count.
    Every shard records `n_total = n`, so a run that dies midway is detected on load.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}")
    preset = get_split(split).preset
    split_dir = prepare_split_dir(out_dir, split)

    pool = multiprocessing.Pool(workers) if workers > 1 else None
    paths: list[Path] = []
    try:
        for k, jobs in enumerate(_shard_jobs(split, preset, n, base_seed, shard_size)):
            if pool is not None:
                trajs = pool.map(_run, jobs, chunksize=max(1, len(jobs) // (4 * workers)))
            else:
                trajs = [_run(job) for job in jobs]
            path = split_dir / SHARD_PATTERN.format(k)
            write_npz(path, _stack(trajs, split, preset, base_seed, n))
            paths.append(path)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return paths
