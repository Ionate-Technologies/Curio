"""Failure gallery: the k worst rollouts of one model on one split, as PNGs + index.md + JSON.

    uv run python scripts/make_gallery.py --checkpoint runs/mlp/best.pt --split test_id \
        --k 10 --out results/gallery/mlp --max-n 1000
    uv run python scripts/make_gallery.py --baseline constant_velocity --out results/gallery/cv

Rows are ranked by mean position error over real objects `--horizon` steps after `--start`
(the runner's rollout@h). The model sees only label-stripped batches; labels are used only for
the notes. Numbers quoted on the site must come from the generated gallery.json.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from curio.data.reader import load_split
from curio.data.splits import SPLITS
from curio.eval.gallery import save_gallery, worst_rollouts
from curio.models.baselines import ConstantVelocity, TrajectoryPredictor

BASELINES = {"constant_velocity": ConstantVelocity}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path, help="trained model checkpoint")
    src.add_argument("--baseline", choices=sorted(BASELINES), help="reference predictor")
    p.add_argument("--data", type=Path, default=Path("data"), help="dataset root (default data)")
    p.add_argument("--split", default="test_id", choices=list(SPLITS))
    p.add_argument("--k", type=int, default=10, help="number of worst rollouts (default 10)")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--max-n", type=int, default=None, help="rank only the first N rows")
    p.add_argument("--start", type=int, default=0, help="rollout start frame (default 0)")
    p.add_argument("--horizon", type=int, default=50, help="rollout steps (default 50)")
    p.add_argument("--threads", type=int, default=8, help="torch CPU threads")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    predictor: TrajectoryPredictor
    if args.checkpoint is not None:
        import torch  # lazy: baselines do not need it

        from curio.models.torch_predictor import TorchPredictor

        torch.set_num_threads(max(1, args.threads))
        predictor = TorchPredictor.from_checkpoint(args.checkpoint)
        source = str(args.checkpoint)
    else:
        predictor = BASELINES[args.baseline]()
        source = args.baseline
    try:
        data = load_split(args.data, args.split)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.max_n is not None:
        for key, value in data.items():
            if not isinstance(value, str | int):
                data[key] = value[: args.max_n]
    n = len(data["scene_seed"])
    t0 = time.perf_counter()
    entries = worst_rollouts(predictor, data, k=args.k, start=args.start, horizon=args.horizon)
    meta = {
        "model": predictor.name,
        "source": source,
        "split": args.split,
        "preset": data["preset"],
        "rows_ranked": n,
        "start": args.start,
        "horizon": args.horizon,
        "score": f"mean position error (px) over real objects at frame start+{args.horizon}",
    }
    index = save_gallery(entries, args.out, data, meta=meta)
    print(f"ranked {n} rows in {time.perf_counter() - t0:.1f}s; wrote {index}")
    for i, e in enumerate(entries, start=1):
        print(f"{i:2d}. row {e.row:5d} seed {e.scene_seed:8d} {e.error:8.1f} px  {e.notes[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
