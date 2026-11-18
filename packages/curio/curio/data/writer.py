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


def _stack(
    trajs: list[Trajectory], split: str, preset: str, base_seed: int
) -> dict[str, np.ndarray]:
    """Turn trajectories into shard arrays with the schema's dtypes."""
    arrays: dict[str, np.ndarray] = {
        key: np.stack([np.asarray(getattr(tr, key)) for tr in trajs]).astype(dtype)
        for key, (_shape, dtype) in ROW_SCHEMA.items()
    }
    arrays["preset"] = np.array(preset)
    arrays["split"] = np.array(split)
    arrays["base_seed"] = np.array(base_seed, dtype=np.int64)
    return arrays


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write via a temp file + rename so an interrupted run never leaves a truncated shard."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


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
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}")
    preset = get_split(split).preset
    split_dir = Path(out_dir) / split
    split_dir.mkdir(parents=True, exist_ok=True)
    for old in split_dir.glob("shard_*.npz"):
        old.unlink()

    pool = multiprocessing.Pool(workers) if workers > 1 else None
    paths: list[Path] = []
    try:
        for k, jobs in enumerate(_shard_jobs(split, preset, n, base_seed, shard_size)):
            if pool is not None:
                trajs = pool.map(_run, jobs, chunksize=max(1, len(jobs) // (4 * workers)))
            else:
                trajs = [_run(job) for job in jobs]
            path = split_dir / SHARD_PATTERN.format(k)
            _write_npz(path, _stack(trajs, split, preset, base_seed))
            paths.append(path)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return paths
