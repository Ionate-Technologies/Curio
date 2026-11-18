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
from curio.data.writer import KIND_MULTI, KIND_SINGLE, META_KEYS, OPTIONAL_META_KEYS, ROW_SCHEMA


def _generate_hint(data_dir: Path, split: str) -> str:
    return f"uv run python scripts/generate_data.py --split {split} --out {data_dir}"


def read_npz(path: Path) -> dict[str, np.ndarray]:
    """All arrays of an `.npz`, with `allow_pickle=False` because shards only ever contain plain
    arrays; loading pickles from a downloaded dataset could execute code."""
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def check_keys(
    path: Path, data: dict[str, np.ndarray], required: set[str], optional: set[str]
) -> None:
    """Raise if a required key is missing or an unknown key is present."""
    missing = sorted(required - set(data))
    extra = sorted(set(data) - required - optional)
    if missing or extra:
        raise ValueError(f"{path}: bad keys (missing {missing}, unexpected {extra})")


def check_complete(split_dir: Path, parts: list[dict[str, np.ndarray]]) -> None:
    """Reject a partially written split: rows must add up to the `n_total` every shard records.

    Shards from before `n_total` existed carry no such key and are accepted as they are (there
    is nothing to check them against); a mix of shards with and without it cannot come from one
    run, so it is rejected.
    """
    totals = {int(p["n_total"]) for p in parts if "n_total" in p}
    if not totals:
        return
    if len(totals) > 1 or any("n_total" not in p for p in parts):
        raise ValueError(f"{split_dir}: shards disagree on n_total ({sorted(totals)}); regenerate")
    n_total = totals.pop()
    n_rows = sum(int(p["scene_seed"].shape[0]) for p in parts)
    if n_rows != n_total:
        raise ValueError(
            f"{split_dir}: incomplete split, shards hold {n_rows} rows but the writer recorded "
            f"n_total={n_total} (interrupted run or deleted shard?); regenerate it"
        )


def load_shard(path: str | Path) -> dict[str, np.ndarray]:
    """Read one single-experiment shard fully into memory and check it against the schema.

    Optional metadata (`kind`, `n_total`) is returned when present; older shards without it
    load unchanged.
    """
    path = Path(path)
    data = read_npz(path)
    kind = str(data["kind"]) if "kind" in data else KIND_SINGLE
    if kind == KIND_MULTI:
        raise ValueError(
            f"{path}: this is a multi-experiment shard; load it with "
            "curio.data.multi.load_multi_split, not the single-experiment reader"
        )
    if kind != KIND_SINGLE:
        raise ValueError(f"{path}: unknown shard kind {kind!r}")
    check_keys(path, data, set(ROW_SCHEMA) | set(META_KEYS), set(OPTIONAL_META_KEYS))
    n = data["scene_seed"].shape[0] if data["scene_seed"].ndim == 1 else -1
    for key, (row_shape, dtype) in ROW_SCHEMA.items():
        arr = data[key]
        if arr.dtype != dtype or arr.shape != (n, *row_shape):
            raise ValueError(
                f"{path}: {key} has {arr.dtype}{list(arr.shape)}, "
                f"expected {np.dtype(dtype)}{[n, *row_shape]}"
            )
    for key in (*META_KEYS, *(k for k in OPTIONAL_META_KEYS if k in data)):
        if data[key].shape != ():
            raise ValueError(f"{path}: {key} must be a 0-d array, got shape {data[key].shape}")
    return data


def load_split(data_dir: str | Path, split: str) -> dict[str, Any]:
    """Concatenate all shards of `split` in row order.

    Returns the per-row arrays of `ROW_SCHEMA` plus `preset` and `split` as `str` and
    `base_seed` as `int`. Shards that disagree on provenance are rejected, since mixing seeds or
    presets would break the split's guarantees (disjointness, single OOD axis). A split whose
    shards record `n_total` must contain exactly that many rows (see `check_complete`).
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
    check_complete(split_dir, parts)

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
