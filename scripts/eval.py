"""Evaluate the baselines on dataset splits and print one table per split.

    uv run python scripts/eval.py                       # test_id
    uv run python scripts/eval.py --split all           # test_id + every OOD axis
    uv run python scripts/eval.py --split all --json results/baselines.json --markdown
    uv run python scripts/eval.py --split all --checkpoint runs/mlp/best.pt   # + learned model

`--split all` prints one table per evaluation split (test_id and the four OOD splits), which is
how generalisation along each OOD axis is read: compare each OOD table with test_id. Numbers on
the site must come from `--json` output, never be typed by hand.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

from curio.data.reader import load_split
from curio.data.splits import SPLITS
from curio.env.scene import WORLD_H, WORLD_W
from curio.eval.runner import (
    CONTACT_TOLERANCE,
    HORIZONS,
    ONE_STEP_STARTS,
    ROLLOUT_STARTS,
    evaluate_all,
    format_table,
)
from curio.models.baselines import ConstantVelocity, FittedEngine, Oracle, TrajectoryPredictor
from curio.models.torch_predictor import TorchPredictor

EVAL_SPLITS: tuple[str, ...] = tuple(s for s in SPLITS if s not in ("train", "val"))
"""Splits `--split all` evaluates: test_id plus one OOD split per shifted axis."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data"), help="dataset root (default data)")
    p.add_argument("--split", default="test_id", choices=[*SPLITS, "all"])
    p.add_argument("--max-n", type=int, default=None, help="evaluate only the first N rows")
    p.add_argument("--json", type=Path, default=None, help="write results to this JSON file")
    p.add_argument("--markdown", action="store_true", help="print Markdown tables")
    p.add_argument("--wandb", action="store_true", help="log metrics to Weights & Biases")
    p.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="trained model checkpoint (repeatable); adds one row per checkpoint",
    )
    p.add_argument("--threads", type=int, default=8, help="torch CPU threads for checkpoint models")
    return p.parse_args(argv)


def log_wandb(report: dict[str, Any]) -> None:
    """Log every metric as `<split>/<model>/<metric>`; wandb is an optional extra."""
    import wandb  # lazy: optional extra, presence checked in main()

    run = wandb.init(project="curio", job_type="eval", config=report["protocol"])
    run.log(
        {
            f"{split}/{model}/{key}": value
            for split, entry in report["splits"].items()
            for model, metrics in entry["results"].items()
            for key, value in metrics.items()
        }
    )
    run.finish()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.wandb and importlib.util.find_spec("wandb") is None:
        # Fail before a long eval rather than after it.
        sys.exit("--wandb needs the optional extra: uv sync --package curio --extra wandb")
    splits = EVAL_SPLITS if args.split == "all" else (args.split,)
    import torch  # lazy: only learned models need it

    torch.set_num_threads(max(1, args.threads))
    learned = [TorchPredictor.from_checkpoint(path) for path in args.checkpoint]
    names = [p.name for p in learned]
    if len(set(names)) != len(names) or {"constant_velocity", "oracle"} & set(names):
        sys.exit(f"checkpoint names must be unique and not clash with baselines: {names}")
    predictors: list[TrajectoryPredictor] = [ConstantVelocity(), *learned, Oracle(), FittedEngine()]
    report: dict[str, Any] = {
        "units": {"position": "px", "velocity": "px/s", "world": [WORLD_W, WORLD_H]},
        "protocol": {
            "one_step_starts": list(ONE_STEP_STARTS),
            "rollout_starts": list(ROLLOUT_STARTS),
            "horizons": list(HORIZONS),
            "contact_tolerance_frames": CONTACT_TOLERANCE,
        },
        "checkpoints": {
            p.name: {
                "path": str(path),
                "step": p.checkpoint["step"] if p.checkpoint else None,
                "model_class": p.checkpoint["model_class"] if p.checkpoint else None,
                "provenance": p.checkpoint["provenance"] if p.checkpoint else None,
            }
            for p, path in zip(learned, args.checkpoint, strict=True)
        },
        "splits": {},
    }
    print(
        f"Units: positions in px, velocities in px/s (world {WORLD_W:.0f}x{WORLD_H:.0f} px). "
        f"1-step errors average starts {list(ONE_STEP_STARTS)}; roll@h = mean position error "
        f"h steps after starts {list(ROLLOUT_STARTS)}; contact F1 within "
        f"+-{CONTACT_TOLERANCE} frames."
    )
    total_start = time.perf_counter()
    for split in splits:
        try:
            data = load_split(args.data, split)
        except FileNotFoundError:
            print(
                f"error: no data for split {split!r} in {args.data}. Generate it with:\n"
                f"  uv run python scripts/generate_data.py --out {args.data}",
                file=sys.stderr,
            )
            return 2
        if args.max_n is not None:
            for key, value in data.items():
                if not isinstance(value, str | int):
                    data[key] = value[: args.max_n]
        n = len(data["scene_seed"])
        start = time.perf_counter()
        results, notes = evaluate_all(predictors, data)
        secs = time.perf_counter() - start
        title = f"{split} (preset {data['preset']}, N={n}, {secs:.1f}s)"
        print()
        print(format_table(results, title, notes=notes, markdown=args.markdown))
        report["splits"][split] = {
            "preset": data["preset"],
            "n": n,
            "results": results,
            "not_implemented": notes,
        }
    print(f"\ntotal eval time {time.perf_counter() - total_start:.1f}s")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    if args.wandb:
        log_wandb(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
