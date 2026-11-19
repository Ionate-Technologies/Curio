"""Browser entry point for live physics on the site (runs inside Pyodide, in a Web Worker).

The site's loader (apps/web/src/lib/physics.worker.ts) writes the copied `curio` package next to
this file and calls `simulate_json`. Scenes and trajectories come from Curio's own
`generate_scene` / `simulate` / `replay_from_trajectory`, the same code that made the datasets;
this file only parses the request, picks the action and, for the What-if page, replaces one
hidden property of one object before simulating.

Hand-written; scripts/export_web_env.py lists it in public/py/manifest.json with its hash but
never edits it. Re-run that script after changing this file so the hash stays correct.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from typing import Any

import numpy as np
import pymunk

from curio.data.replay import replay_from_trajectory
from curio.data.writer import default_action
from curio.env import IMPULSE_RANGE, RANGES, Action, Scene, generate_scene, simulate

MAX_SEED = 2**63 - 1

OVERRIDE_LIMITS: dict[str, tuple[float, float]] = {
    "mass": (0.05, 50.0),
    "friction": (0.0, 2.0),
    "elasticity": (0.0, 1.0),
}
"""Accepted values for an overridden hidden property (inclusive). Elasticity stays at or below 1
so a bounce never adds energy; mass stays positive."""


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


def _parse_action(request: Any, seed: int, scene: Scene) -> Action | None:
    if request is None:
        return None
    if request == "default":
        return default_action(seed, scene.n_objects)
    if not isinstance(request, dict):
        raise ValueError('action must be null, "default" or an object')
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
    return Action(object_id, _float32_exact(angle), _float32_exact(magnitude))


def _apply_override(scene: Scene, request: Any) -> Scene:
    """`scene` with one hidden property of one object replaced (request: dict or None)."""
    if request is None:
        return scene
    if not isinstance(request, dict):
        raise ValueError("override must be null or an object")
    object_id = int(request["object_id"])
    if not 0 <= object_id < scene.n_objects:
        raise ValueError(f"override object_id must be in 0..{scene.n_objects - 1}")
    prop = str(request["property"])
    if prop not in OVERRIDE_LIMITS:
        raise ValueError(f"override property must be one of {sorted(OVERRIDE_LIMITS)}")
    value = float(request["value"])
    lo, hi = OVERRIDE_LIMITS[prop]
    if not (math.isfinite(value) and lo <= value <= hi):
        raise ValueError(f"override value for {prop} must be in {lo}..{hi}")
    objects = list(scene.objects)
    objects[object_id] = replace(objects[object_id], **{prop: value})
    return replace(scene, objects=tuple(objects))


def simulate_json(seed: int, preset: str, action_json: str, options_json: str = "{}") -> str:
    """Replay v1 (JSON text) for one experiment.

    `action_json` is JSON: null (no push), "default" (the dataset's action for this seed), or
    {"object_id": int, "angle": radians, "magnitude": float}; the magnitude is clamped to
    IMPULSE_RANGE and angle and magnitude are rounded to float32 as in the datasets.

    `options_json` is a JSON object with optional keys:
      "hidden": bool (default false), include the hidden properties in the replay;
      "override": null or {"object_id": int, "property": "mass" | "friction" | "elasticity",
                  "value": float}, replace that one property of that one object before the run.
    """
    seed = int(seed)
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be in 0..{MAX_SEED}")
    if preset not in RANGES:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(RANGES)}")
    options = json.loads(options_json)
    if not isinstance(options, dict):
        raise ValueError("options must be a JSON object")
    scene = generate_scene(seed, RANGES[preset])
    action = _parse_action(json.loads(action_json), seed, scene)
    scene = _apply_override(scene, options.get("override"))
    replay = replay_from_trajectory(
        simulate(scene, action),
        preset=preset,
        gravity=scene.gravity,
        include_hidden=bool(options.get("hidden", False)),
        include_velocities=True,
    )
    return json.dumps(replay)
