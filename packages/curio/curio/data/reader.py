"""Load dataset shards written by `curio.data.writer` and iterate over them in batches.

Every load validates keys, dtypes and shapes against the writer's schema, so a stale or
hand-edited shard fails loudly here instead of producing silently wrong training data.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from curio.data.splits import get_split
from curio.data.writer import META_KEYS, ROW_SCHEMA


def _generate_hint(data_dir: Path, split: str) -> str:
    return f"uv run python scripts/generate_data.py --split {split} --out {data_dir}"


def load_shard(path: str | Path) -> dict[str, np.ndarray]:
    """Read one shard fully into memory and check it against the schema.

    `allow_pickle=False` because shards only ever contain plain arrays; loading pickles from a
    downloaded dataset could execute code.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}

    expected = set(ROW_SCHEMA) | set(META_KEYS)
    if set(data) != expected:
        missing, extra = sorted(expected - set(data)), sorted(set(data) - expected)
        raise ValueError(f"{path}: bad keys (missing {missing}, unexpected {extra})")
    n = data["scene_seed"].shape[0] if data["scene_seed"].ndim == 1 else -1
    for key, (row_shape, dtype) in ROW_SCHEMA.items():
        arr = data[key]
        if arr.dtype != dtype or arr.shape != (n, *row_shape):
            raise ValueError(
                f"{path}: {key} has {arr.dtype}{list(arr.shape)}, "
                f"expected {np.dtype(dtype)}{[n, *row_shape]}"
            )
    for key in META_KEYS:
        if data[key].shape != ():
            raise ValueError(f"{path}: {key} must be a 0-d array, got shape {data[key].shape}")
    return data


def load_split(data_dir: str | Path, split: str) -> dict[str, Any]:
    """Concatenate all shards of `split` in row order.

    Returns the per-row arrays of `ROW_SCHEMA` plus `preset` and `split` as `str` and
    `base_seed` as `int`. Shards that disagree on provenance are rejected, since mixing seeds or
    presets would break the split's guarantees (disjointness, single OOD axis).
    """
    data_dir = Path(data_dir)
    spec = get_split(split)
    split_dir = data_dir / split
    shards = sorted(split_dir.glob("shard_*.npz")) if split_dir.is_dir() else []
    if not shards:
        raise FileNotFoundError(
            f"no shards for split {split!r} in {split_dir}. Generate them with:\n"
            f"  {_generate_hint(data_dir, split)}"
        )

    parts = [load_shard(p) for p in shards]
    meta = {key: parts[0][key].item() for key in META_KEYS}
    for p, part in zip(shards, parts, strict=True):
        got = {key: part[key].item() for key in META_KEYS}
        if got != meta:
            raise ValueError(f"{p}: metadata {got} differs from {shards[0]}: {meta}")
    if meta["split"] != spec.name or meta["preset"] != spec.preset:
        raise ValueError(
            f"{split_dir}: shards say split={meta['split']!r} preset={meta['preset']!r}, "
            f"expected split={spec.name!r} preset={spec.preset!r}"
        )

    out: dict[str, Any] = {key: np.concatenate([part[key] for part in parts]) for key in ROW_SCHEMA}
    out["preset"] = str(meta["preset"])
    out["split"] = str(meta["split"])
    out["base_seed"] = int(meta["base_seed"])
    return out


def iter_batches(
    data: dict[str, Any],
    batch_size: int,
    rng: np.random.Generator | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield dict batches of the per-row arrays; the last batch may be smaller.

    Rows are in stored order unless `rng` is given, in which case one permutation drawn from
    `rng` is used (callers own the generator, so shuffling is reproducible). Metadata entries
    (`preset`, `split`, `base_seed`) are passed through unchanged in every batch.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    n = len(data["scene_seed"])
    order = rng.permutation(n) if rng is not None else np.arange(n)
    meta = {key: data[key] for key in META_KEYS if key in data}
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        batch: dict[str, Any] = {key: data[key][idx] for key in ROW_SCHEMA}
        batch.update(meta)
        yield batch
