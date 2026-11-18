"""Deterministic Pymunk simulation of one experiment.

Determinism contract: the same `Scene` and `Action` produce bit-identical arrays in any process
on the same platform and pymunk version (pinned exactly). Bodies and shapes are added in scene
order, the solver iteration count is fixed, and nothing reads the clock, the global RNG,
Python `hash()` or dict/set iteration order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pymunk

from curio.env.actions import NO_ACTION_ARRAY, Action
from curio.env.scene import (
    BOX,
    CIRCLE,
    DT,
    MAX_OBJ,
    MAX_STATIC,
    OBS_DIM,
    RECORD_EVERY,
    STATIC_RADIUS,
    Scene,
    T,
)

SOLVER_ITERATIONS: int = 20
"""Fixed explicitly (Pymunk default is 10) so results never depend on a library default and
stacked/bouncing contacts stay stiff."""
STATIC_FRICTION: float = 1.0
STATIC_ELASTICITY: float = 1.0
"""Pymunk combines contact coefficients by multiplication (a.friction * b.friction). With 1.0 on
every static segment, an object's hidden friction/elasticity is exactly its effective
coefficient against the world, which makes the hidden labels physically meaningful."""

_STATIC_COLLISION_TYPE: int = 0
"""Dynamic object in slot i gets collision_type i + 1, so callbacks map shapes to slots without
any lookup table."""


@dataclass(frozen=True)
class Trajectory:
    """Recorded experiment, padded to MAX_OBJ / MAX_STATIC slots.

    obs        [T, MAX_OBJ, OBS_DIM] float64  x, y, vx, vy, angle, angular_velocity, shape, size
    mask       [MAX_OBJ] bool                  True for real objects (slots 0..n-1)
    contacts   [T, MAX_OBJ] bool               a collision began during the steps before frame t
    hidden     [MAX_OBJ, 3] float64            mass, friction, elasticity (zeros when padded)
    statics    [MAX_STATIC, 5] float64         kind, x1, y1, x2, y2
    static_mask [MAX_STATIC] bool
    action     [3] float64                     object_id, angle, magnitude ([-1, 0, 0] if none)
    """

    obs: np.ndarray
    mask: np.ndarray
    contacts: np.ndarray
    hidden: np.ndarray
    statics: np.ndarray
    static_mask: np.ndarray
    action: np.ndarray
    scene_seed: int


def scene_statics_array(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    """Static geometry as padded rows (kind, x1, y1, x2, y2) plus a validity mask."""
    if len(scene.statics) > MAX_STATIC:
        raise ValueError(f"scene has {len(scene.statics)} statics > MAX_STATIC={MAX_STATIC}")
    statics = np.zeros((MAX_STATIC, 5), dtype=np.float64)
    mask = np.zeros(MAX_STATIC, dtype=bool)
    for j, s in enumerate(scene.statics):
        statics[j] = (s.kind, s.x1, s.y1, s.x2, s.y2)
        mask[j] = True
    return statics, mask


def scene_hidden_array(scene: Scene) -> np.ndarray:
    """Hidden properties [MAX_OBJ, 3] (mass, friction, elasticity), zero-padded."""
    hidden = np.zeros((MAX_OBJ, 3), dtype=np.float64)
    for i, o in enumerate(scene.objects):
        hidden[i] = (o.mass, o.friction, o.elasticity)
    return hidden


def build_space(scene: Scene) -> tuple[pymunk.Space, list[pymunk.Body]]:
    """Create a fresh Pymunk space for `scene`; bodies are returned in slot order."""
    if not 1 <= scene.n_objects <= MAX_OBJ:
        raise ValueError(f"scene must have 1..{MAX_OBJ} objects, got {scene.n_objects}")
    space = pymunk.Space()
    space.gravity = scene.gravity
    space.iterations = SOLVER_ITERATIONS

    for s in scene.statics:
        seg = pymunk.Segment(space.static_body, (s.x1, s.y1), (s.x2, s.y2), STATIC_RADIUS)
        seg.friction = STATIC_FRICTION
        seg.elasticity = STATIC_ELASTICITY
        seg.collision_type = _STATIC_COLLISION_TYPE
        space.add(seg)

    bodies: list[pymunk.Body] = []
    for i, o in enumerate(scene.objects):
        shape: pymunk.Shape
        if o.shape_type == CIRCLE:
            body = pymunk.Body(o.mass, pymunk.moment_for_circle(o.mass, 0.0, o.size))
            shape = pymunk.Circle(body, o.size)
        elif o.shape_type == BOX:
            side = 2.0 * o.size
            body = pymunk.Body(o.mass, pymunk.moment_for_box(o.mass, (side, side)))
            shape = pymunk.Poly.create_box(body, (side, side))
        else:
            raise ValueError(f"unknown shape_type {o.shape_type}")
        body.position = (o.x, o.y)
        body.angle = o.angle
        body.velocity = (o.vx, o.vy)
        body.angular_velocity = o.angular_velocity
        shape.friction = o.friction
        shape.elasticity = o.elasticity
        shape.collision_type = i + 1
        space.add(body, shape)
        bodies.append(body)
    return space, bodies


def _record(obs_t: np.ndarray, bodies: list[pymunk.Body]) -> None:
    for i, b in enumerate(bodies):
        p, v = b.position, b.velocity
        obs_t[i, 0] = p.x
        obs_t[i, 1] = p.y
        obs_t[i, 2] = v.x
        obs_t[i, 3] = v.y
        obs_t[i, 4] = b.angle
        obs_t[i, 5] = b.angular_velocity


def simulate(scene: Scene, action: Action | None, n_frames: int = T) -> Trajectory:
    """Apply `action` at t=0, then record `n_frames` frames, RECORD_EVERY physics steps apart.

    Frame 0 is recorded after the impulse but before any physics step, so it already shows the
    post-impulse velocity: the instantaneous response (delta v = impulse / mass) is observable.
    Mass, friction and elasticity are never written to `obs`; they only appear in `hidden`.
    """
    space, bodies = build_space(scene)
    n = len(bodies)

    if action is not None:
        if not 0 <= action.object_id < n:
            raise ValueError(f"action.object_id {action.object_id} not in [0, {n})")
        target = bodies[action.object_id]
        target.apply_impulse_at_world_point(action.impulse, target.position)
        action_arr = action.to_array()
    else:
        action_arr = NO_ACTION_ARRAY.copy()

    began = np.zeros(MAX_OBJ, dtype=bool)

    def on_begin(arbiter: pymunk.Arbiter, _space: pymunk.Space, _data: object) -> None:
        for shape in arbiter.shapes:
            if shape.collision_type != _STATIC_COLLISION_TYPE:
                began[shape.collision_type - 1] = True

    space.on_collision(begin=on_begin)

    obs = np.zeros((n_frames, MAX_OBJ, OBS_DIM), dtype=np.float64)
    contacts = np.zeros((n_frames, MAX_OBJ), dtype=bool)
    for i, o in enumerate(scene.objects):
        obs[:, i, 6] = o.shape_type
        obs[:, i, 7] = o.size

    _record(obs[0], bodies)
    for t in range(1, n_frames):
        began[:] = False
        for _ in range(RECORD_EVERY):
            space.step(DT)
        contacts[t] = began
        _record(obs[t], bodies)

    mask = np.zeros(MAX_OBJ, dtype=bool)
    mask[:n] = True
    statics, static_mask = scene_statics_array(scene)
    return Trajectory(
        obs=obs,
        mask=mask,
        contacts=contacts,
        hidden=scene_hidden_array(scene),
        statics=statics,
        static_mask=static_mask,
        action=action_arr,
        scene_seed=scene.seed,
    )
