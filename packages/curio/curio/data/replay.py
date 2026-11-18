"""Compact JSON replays of single experiments, for the website and for later eval scripts.

The site (apps/web) plays replays on a Canvas instead of running physics, so a replay must
carry everything needed to draw a scene: geometry, per-frame poses, the action and contacts.
The schema below is versioned; bump `REPLAY_VERSION` on any breaking change and update
apps/web/README.md, which documents the same schema for the front end.

Schema (version 1)::

    {
      "version": 1,
      "meta": {"seed": int, "preset": str, "dt": float, "record_every": int, "fps": float,
               "n_frames": int, "world": [w, h], "gravity": [gx, gy],
               "engine": "pymunk", "engine_version": str},
      "statics": [{"kind": int, "x1": f, "y1": f, "x2": f, "y2": f}, ...],
                 # kind: 0 floor, 1 wall, 2 ramp, 3 ceiling; world units, y up
      "objects": [{"id": int, "shape": "circle" | "box", "size": f}, ...],
                 # size = radius, or half-extent of the square box
      "action": {"object_id": int, "angle": f, "magnitude": f} | null,   # null = no impulse
      "frames": [[[x, y, angle], ... per object], ... per frame],
      "velocities": [[[vx, vy, omega], ...], ...],        # optional, same layout as frames
      "contacts": [[frame, object_id], ...],             # a collision began before that frame
      "hidden": [{"mass": f, "friction": f, "elasticity": f}, ...]   # optional
    }

Only real (unmasked) objects are listed; `objects[i]`, `frames[t][i]` and `hidden[i]` all refer
to slot i, which is also the colour index of the viewer palette. `hidden` holds ground-truth
labels for scoring guesses (the "guess the hidden mass" page); they are never model inputs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pymunk

from curio.env.actions import Action, sample_action
from curio.env.generator import RANGES, generate_scene
from curio.env.scene import BOX, DT, RECORD_EVERY, WORLD_H, WORLD_W
from curio.env.simulate import Trajectory, simulate
from curio.utils.seeding import action_rng

REPLAY_VERSION: int = 1


def default_action(seed: int, n_objects: int) -> Action:
    """The scene's reproducible default experiment, derived from the scene seed alone."""
    return sample_action(action_rng(seed), n_objects)


def simulate_seed(seed: int, preset: str = "train", *, with_action: bool = True) -> Trajectory:
    """Generate scene `seed` under `preset` and simulate it with its default action (or none)."""
    if preset not in RANGES:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(RANGES)}")
    scene = generate_scene(seed, RANGES[preset])
    action = default_action(seed, scene.n_objects) if with_action else None
    return simulate(scene, action)


def replay_from_trajectory(
    traj: Trajectory,
    *,
    preset: str,
    gravity: tuple[float, float],
    decimals: int = 3,
    include_hidden: bool = True,
    include_velocities: bool = False,
) -> dict[str, Any]:
    """Convert a Trajectory into the replay dict (see module docstring).

    Taking a Trajectory (not a seed) lets eval scripts export model rollouts in the same format.
    """

    def r(v: float) -> float:
        return round(float(v), decimals)

    ids = [int(i) for i in np.flatnonzero(traj.mask)]
    obs = traj.obs
    n_frames = int(obs.shape[0])

    statics = [
        {"kind": int(row[0]), "x1": r(row[1]), "y1": r(row[2]), "x2": r(row[3]), "y2": r(row[4])}
        for row, valid in zip(traj.statics, traj.static_mask, strict=True)
        if valid
    ]
    objects = [
        {"id": i, "shape": "box" if int(obs[0, i, 6]) == BOX else "circle", "size": r(obs[0, i, 7])}
        for i in ids
    ]
    act = Action.from_array(traj.action)
    action = (
        None
        if act.object_id < 0
        else {"object_id": act.object_id, "angle": r(act.angle), "magnitude": r(act.magnitude)}
    )
    frames = [
        [[r(obs[t, i, 0]), r(obs[t, i, 1]), r(obs[t, i, 4])] for i in ids] for t in range(n_frames)
    ]
    contacts = [[int(t), int(i)] for t, i in np.argwhere(traj.contacts) if traj.mask[i]]

    replay: dict[str, Any] = {
        "version": REPLAY_VERSION,
        "meta": {
            "seed": int(traj.scene_seed),
            "preset": preset,
            "dt": DT,
            "record_every": RECORD_EVERY,
            "fps": 1.0 / (DT * RECORD_EVERY),
            "n_frames": n_frames,
            "world": [WORLD_W, WORLD_H],
            "gravity": [float(gravity[0]), float(gravity[1])],
            "engine": "pymunk",
            "engine_version": pymunk.version,
        },
        "statics": statics,
        "objects": objects,
        "action": action,
        "frames": frames,
    }
    if include_velocities:
        replay["velocities"] = [
            [[r(obs[t, i, 2]), r(obs[t, i, 3]), r(obs[t, i, 5])] for i in ids]
            for t in range(n_frames)
        ]
    replay["contacts"] = contacts
    if include_hidden:
        replay["hidden"] = [
            {
                "mass": r(traj.hidden[i, 0]),
                "friction": r(traj.hidden[i, 1]),
                "elasticity": r(traj.hidden[i, 2]),
            }
            for i in ids
        ]
    return replay


def build_replay(
    seed: int,
    preset: str = "train",
    *,
    decimals: int = 3,
    include_hidden: bool = True,
    include_velocities: bool = False,
    with_action: bool = True,
) -> dict[str, Any]:
    """Replay dict for scene `seed` under `preset`, simulated with its default action."""
    if preset not in RANGES:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(RANGES)}")
    scene = generate_scene(seed, RANGES[preset])
    action = default_action(seed, scene.n_objects) if with_action else None
    return replay_from_trajectory(
        simulate(scene, action),
        preset=preset,
        gravity=scene.gravity,
        decimals=decimals,
        include_hidden=include_hidden,
        include_velocities=include_velocities,
    )
