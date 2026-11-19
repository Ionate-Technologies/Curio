"""Browser entry point for live physics on the Playground page (runs inside Pyodide).

The site's loader (apps/web/src/lib/physics.ts) writes the copied `curio` package next to this
file and calls `simulate_json`. Scenes and trajectories come from Curio's own
`generate_scene` / `simulate` / `replay_from_trajectory`, the same code that made the datasets;
this file only parses the request and picks the action.

Hand-written; scripts/export_web_env.py lists it in public/py/manifest.json but never edits it.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pymunk

from curio.data.replay import replay_from_trajectory
from curio.data.writer import default_action
from curio.env import IMPULSE_RANGE, RANGES, Action, generate_scene, simulate

MAX_SEED = 2**63 - 1


def _float32_exact(x: float) -> float:
    """Round to float32 like dataset actions, so the run is reproducible from the stored values."""
    return float(np.float32(x))


def versions_json() -> str:
    return json.dumps(
        {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pymunk": pymunk.version,
            "chipmunk": pymunk.chipmunk_version,
        }
    )


def simulate_json(seed: int, preset: str, action_json: str) -> str:
    """Replay v1 (JSON text, without hidden properties) for one experiment.

    `action_json` is JSON: null (no push), "default" (the dataset's action for this seed), or
    {"object_id": int, "angle": radians, "magnitude": float}; the magnitude is clamped to
    IMPULSE_RANGE and angle and magnitude are rounded to float32 as in the datasets.
    """
    seed = int(seed)
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be in 0..{MAX_SEED}")
    if preset not in RANGES:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(RANGES)}")
    scene = generate_scene(seed, RANGES[preset])
    request = json.loads(action_json)
    if request is None:
        action = None
    elif request == "default":
        action = default_action(seed, scene.n_objects)
    elif isinstance(request, dict):
        object_id = int(request["object_id"])
        if not 0 <= object_id < scene.n_objects:
            raise ValueError(f"object_id must be in 0..{scene.n_objects - 1}")
        angle = float(request["angle"])
        magnitude = float(request["magnitude"])
        if not (math.isfinite(angle) and math.isfinite(magnitude)):
            raise ValueError("angle and magnitude must be finite")
        angle = math.fmod(angle, 2.0 * math.pi)
        if angle < 0.0:
            angle += 2.0 * math.pi
        magnitude = min(max(magnitude, IMPULSE_RANGE[0]), IMPULSE_RANGE[1])
        action = Action(object_id, _float32_exact(angle), _float32_exact(magnitude))
    else:
        raise ValueError('action must be null, "default" or an object')
    replay = replay_from_trajectory(
        simulate(scene, action),
        preset=preset,
        gravity=scene.gravity,
        include_hidden=False,
        include_velocities=True,
    )
    return json.dumps(replay)
