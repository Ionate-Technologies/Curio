"""View one generated scene in a Pygame window, or render a single frame to a PNG.

    uv run python scripts/view_scene.py --seed 3
    uv run python scripts/view_scene.py --seed 3 --preset ood_mass --overlay pred.npz
    uv run python scripts/view_scene.py --seed 3 --screenshot out.png --frame 30

`--screenshot` renders headlessly (SDL dummy video driver), so it works over SSH and in CI and
is how rendering is checked without a display.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from curio.data.replay import simulate_seed
from curio.env.generator import RANGES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--seed", type=int, required=True, help="scene seed")
    p.add_argument("--preset", default="train", choices=sorted(RANGES), help="scene ranges")
    p.add_argument("--overlay", type=Path, help=".npz with key 'obs' [T,6,>=2] or [K,T,6,>=2]")
    p.add_argument("--no-action", action="store_true", help="simulate without the impulse")
    p.add_argument("--screenshot", type=Path, help="render one frame to this PNG and exit")
    p.add_argument("--frame", type=int, default=0, help="frame for --screenshot (default 0)")
    p.add_argument("--show-hidden", action="store_true", help="screenshot: include ground truth")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.screenshot is not None:
        # Must be set before pygame initialises its video subsystem (i.e. before the import).
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    from curio.env import viewer  # imported late so the env var above takes effect

    traj = simulate_seed(args.seed, args.preset, with_action=not args.no_action)
    overlay = viewer.load_overlay(args.overlay) if args.overlay is not None else None

    if args.screenshot is None:
        title = f"Curio - seed {args.seed} ({args.preset})"
        viewer.run_viewer(traj, overlay, title=title)
        return 0

    n_frames = traj.obs.shape[0]
    if not 0 <= args.frame < n_frames:
        print(f"--frame must be in [0, {n_frames - 1}]", file=sys.stderr)
        return 2
    import pygame

    surface = pygame.Surface((int(viewer.WORLD_W), int(viewer.WORLD_H)))
    viewer.render(surface, traj, args.frame, overlay=overlay, show_hidden=args.show_hidden)
    args.screenshot.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(args.screenshot))
    print(f"wrote {args.screenshot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
