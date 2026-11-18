"""Generate Curio dataset splits as .npz shards.

    uv run python scripts/generate_data.py                 # default: 2000 train + 6 x 200 eval
    uv run python scripts/generate_data.py --n 50000       # full-size dataset
    uv run python scripts/generate_data.py --split val --n 500

With `--split all`, `--n` is the TRAIN size and every other split gets
max(1, round(n * eval_fraction)) experiments, so eval sets scale with the training set.

Multi-experiment ("scene-set") splits, several experiments per scene (curio/data/multi.py).
They are selected by a `multi_*` split name, `--split multi_all` / `multi_test`, or
`--experiments E` with E > 1 (which maps a single split name to its multi twin, e.g.
`test_id` -> `multi_test_id`). Their defaults come from configs/data_multi.yaml:

    # Active-learning test bed: 500 fresh scenes x 16 experiments (10 budget + 6 held-out)
    # for each of multi_test_id and the four multi_test_ood_* splits
    uv run python scripts/generate_data.py --split multi_test --workers 8

`--n` counts SCENES for multi splits. `multi_all`: `--n` is the multi_train size (default
n_train_scenes) and every other multi split gets max(1, round(n * eval_fraction)).
`multi_test`: every test split gets `--n` (default round(n_train_scenes * eval_fraction)).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from curio.data.multi import generate_multi_split
from curio.data.splits import MULTI_PREFIX, MULTI_SPLITS, SPLITS
from curio.data.writer import generate_split
from curio.utils.config import load_config

SINGLE_CONFIG = Path("configs/data_default.yaml")
MULTI_CONFIG = Path("configs/data_multi.yaml")
MULTI_GROUPS = ("multi_all", "multi_test")


def split_sizes(split: str, n: int, eval_fraction: float) -> dict[str, int]:
    """Experiments per split for one single-experiment invocation."""
    if split != "all":
        return {split: n}
    n_eval = max(1, round(n * eval_fraction))
    return {name: (n if name == "train" else n_eval) for name in SPLITS}


def is_multi(split: str, experiments: int | None) -> bool:
    """Multi writer when the split is a multi name/group or more than one experiment is asked."""
    return split in MULTI_SPLITS or split in MULTI_GROUPS or (experiments or 1) > 1


def to_multi_split(split: str) -> str:
    """`test_id` -> `multi_test_id`, `all` -> `multi_all`; multi names pass through."""
    if split in MULTI_SPLITS or split in MULTI_GROUPS:
        return split
    return "multi_all" if split == "all" else MULTI_PREFIX + split


def multi_split_sizes(split: str, n: int | None, cfg: dict) -> dict[str, int]:
    """Scenes per multi split (see the module docstring for the rules)."""
    frac = float(cfg["eval_fraction"])
    n_train = n if n is not None else int(cfg["n_train_scenes"])
    n_eval = max(1, round(n_train * frac))
    if split == "multi_all":
        return {name: (n_train if name == "multi_train" else n_eval) for name in MULTI_SPLITS}
    if split == "multi_test":
        n_test = n if n is not None else n_eval
        return {name: n_test for name in MULTI_SPLITS if name.startswith("multi_test")}
    if n is not None:
        return {split: n}
    return {split: n_train if split == "multi_train" else n_eval}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate Curio dataset splits as .npz shards.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"default: {SINGLE_CONFIG} (single) or {MULTI_CONFIG} (multi-experiment)",
    )
    parser.add_argument(
        "--n", type=int, default=None, help="train size (default: config); scenes for multi"
    )
    parser.add_argument(
        "--split", choices=[*SPLITS, "all", *MULTI_SPLITS, *MULTI_GROUPS], default="all"
    )
    parser.add_argument(
        "--experiments",
        type=int,
        default=None,
        help="experiments per scene (default: config; >1 selects the multi writer)",
    )
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=None, help="base seed (default: config, 0)")
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    if args.experiments is not None and args.experiments < 1:
        parser.error("--experiments must be >= 1")
    multi = is_multi(args.split, args.experiments)
    cfg_path = args.config or (MULTI_CONFIG if multi else SINGLE_CONFIG)
    cfg = load_config(cfg_path)
    seed = args.seed if args.seed is not None else int(cfg["base_seed"])
    shard_size = args.shard_size if args.shard_size is not None else int(cfg["shard_size"])
    experiments = (
        args.experiments if args.experiments is not None else int(cfg.get("n_experiments", 1))
    )

    if multi:
        split = to_multi_split(args.split)
        if split != args.split:
            print(f"--experiments {experiments} > 1: writing {split} instead of {args.split}")
        sizes = multi_split_sizes(split, args.n, cfg)
    else:
        if experiments != 1:
            parser.error(f"{cfg_path}: n_experiments must be 1 for single splits")
        n = args.n if args.n is not None else int(cfg["n_train"])
        sizes = split_sizes(args.split, n, float(cfg["eval_fraction"]))

    total_start = time.perf_counter()
    print(f"base_seed={seed} shard_size={shard_size} workers={args.workers} out={args.out}")
    if multi:
        print(f"experiments per scene={experiments}")
    for name, count in sizes.items():
        start = time.perf_counter()
        if multi:
            paths = generate_multi_split(
                name, count, experiments, seed, args.out, shard_size, args.workers
            )
            unit = "scenes"
        else:
            paths = generate_split(name, count, seed, args.out, shard_size, args.workers)
            unit = "exps"
        secs = time.perf_counter() - start
        mb = sum(p.stat().st_size for p in paths) / 1e6
        print(
            f"  {name:<26} {count:>7} {unit}  {secs:6.1f}s  {len(paths)} shard(s)  "
            f"{mb:7.1f} MB  {args.out / name}"
        )
    total = sum(sizes.values())
    unit = f"scenes x {experiments} experiments" if multi else "experiments"
    print(f"total {total} {unit} in {time.perf_counter() - total_start:.1f}s")


if __name__ == "__main__":
    main()
