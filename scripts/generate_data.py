"""Generate Curio dataset splits as .npz shards.

    uv run python scripts/generate_data.py                 # default: 2000 train + 6 x 200 eval
    uv run python scripts/generate_data.py --n 50000       # full-size dataset
    uv run python scripts/generate_data.py --split val --n 500

With `--split all`, `--n` is the TRAIN size and every other split gets
max(1, round(n * eval_fraction)) experiments, so eval sets scale with the training set.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from curio.data.splits import SPLITS
from curio.data.writer import generate_split
from curio.utils.config import load_config


def split_sizes(split: str, n: int, eval_fraction: float) -> dict[str, int]:
    """Experiments per split for one invocation."""
    if split != "all":
        return {split: n}
    n_eval = max(1, round(n * eval_fraction))
    return {name: (n if name == "train" else n_eval) for name in SPLITS}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate Curio dataset splits as .npz shards.")
    parser.add_argument("--config", type=Path, default=Path("configs/data_default.yaml"))
    parser.add_argument("--n", type=int, default=None, help="train size (default: config, 2000)")
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="all")
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=None, help="base seed (default: config, 0)")
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    n = args.n if args.n is not None else int(cfg["n_train"])
    seed = args.seed if args.seed is not None else int(cfg["base_seed"])
    shard_size = args.shard_size if args.shard_size is not None else int(cfg["shard_size"])
    sizes = split_sizes(args.split, n, float(cfg["eval_fraction"]))

    total_start = time.perf_counter()
    print(f"base_seed={seed} shard_size={shard_size} workers={args.workers} out={args.out}")
    for name, count in sizes.items():
        start = time.perf_counter()
        paths = generate_split(name, count, seed, args.out, shard_size, args.workers)
        secs = time.perf_counter() - start
        mb = sum(p.stat().st_size for p in paths) / 1e6
        print(
            f"  {name:<20} {count:>7} exps  {secs:6.1f}s  {len(paths)} shard(s)  "
            f"{mb:7.1f} MB  {args.out / name}"
        )
    print(f"total {sum(sizes.values())} experiments in {time.perf_counter() - total_start:.1f}s")


if __name__ == "__main__":
    main()
