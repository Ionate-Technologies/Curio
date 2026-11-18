"""Export one experiment as a JSON replay for the website (schema: curio/data/replay.py).

    uv run python scripts/export_replay_json.py --seed 3 --out apps/web/public/replays/3.json

`hidden` (mass, friction, elasticity) is included by default because the site's "guess the
hidden mass" page needs the answers. These are ground-truth labels for scoring, never model
inputs; pass `--no-include-hidden` for replays where even the page should not know them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from curio.data.replay import build_replay
from curio.env.generator import RANGES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--seed", type=int, required=True, help="scene seed")
    p.add_argument("--preset", default="train", choices=sorted(RANGES), help="scene ranges")
    p.add_argument("--out", type=Path, required=True, help="output .json path")
    p.add_argument("--decimals", type=int, default=3, help="rounding of floats (default 3)")
    p.add_argument(
        "--include-hidden",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include ground-truth hidden properties (default: include)",
    )
    p.add_argument(
        "--include-velocities",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="include per-frame [vx, vy, omega] (default: omit, keeps files small)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    replay = build_replay(
        args.seed,
        args.preset,
        decimals=args.decimals,
        include_hidden=args.include_hidden,
        include_velocities=args.include_velocities,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Compact separators: replays are fetched by browsers, and whitespace is ~30% of the size.
    args.out.write_text(json.dumps(replay, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
