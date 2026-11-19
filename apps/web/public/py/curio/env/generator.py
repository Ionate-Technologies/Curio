"""Seeded procedural scene generation.

The integer seed alone defines a scene: every random quantity is drawn from one
`np.random.default_rng(seed)` in a fixed order, and every loop is bounded, so the same seed
gives the same scene on any machine. Out-of-distribution presets shift exactly one axis so a
failure on an OOD split can be attributed to that axis alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from curio.env.scene import (
    BOX,
    CEILING,
    CIRCLE,
    FLOOR,
    RAMP,
    STATIC_RADIUS,
    WALL,
    WORLD_H,
    WORLD_W,
    ObjectSpec,
    Scene,
    StaticSpec,
)

FloatRange = tuple[float, float]
IntRange = tuple[int, int]

START_SPEED: float = 50.0
"""Max |vx|, |vy| at t=0: small, so the agent's impulse dominates the experiment."""
START_SPIN: float = 1.0
"""Max |angular velocity| at t=0 (rad/s)."""
RAMP_LENGTH: FloatRange = (150.0, 300.0)
RAMP_GAP: float = 80.0
"""Minimum distance between two ramps so they never cross or form a closed pocket."""
PLACE_GAP: float = 2.0
"""Clearance between objects/statics at t=0, so no contact exists before the experiment."""
PLACE_TRIES: int = 200
GRID_STEP: float = 5.0


@dataclass(frozen=True)
class SceneRanges:
    """Sampling ranges for every random axis of a scene (all inclusive)."""

    mass: FloatRange = (0.5, 2.0)
    friction: FloatRange = (0.1, 0.6)
    elasticity: FloatRange = (0.1, 0.7)
    n_objects: IntRange = (2, 4)
    size: FloatRange = (15.0, 40.0)
    n_ramps: IntRange = (0, 2)
    ramp_angle_deg: FloatRange = (10.0, 35.0)


_TRAIN = SceneRanges()
RANGES: dict[str, SceneRanges] = {
    "train": _TRAIN,
    "ood_mass": replace(_TRAIN, mass=(3.0, 5.0)),
    "ood_friction": replace(_TRAIN, friction=(0.8, 1.0)),
    "ood_elasticity": replace(_TRAIN, elasticity=(0.8, 0.95)),
    "ood_objects": replace(_TRAIN, n_objects=(5, 6)),
}


def boundary_statics() -> tuple[StaticSpec, ...]:
    """Floor, walls and ceiling: a closed box, so no experiment can launch an object out of view."""
    return (
        StaticSpec(FLOOR, 0.0, 0.0, WORLD_W, 0.0),
        StaticSpec(WALL, 0.0, 0.0, 0.0, WORLD_H),
        StaticSpec(WALL, WORLD_W, 0.0, WORLD_W, WORLD_H),
        StaticSpec(CEILING, 0.0, WORLD_H, WORLD_W, WORLD_H),
    )


def point_segment_distance(px: float, py: float, s: StaticSpec) -> float:
    """Euclidean distance from a point to a segment's centre line."""
    dx, dy = s.x2 - s.x1, s.y2 - s.y1
    length_sq = dx * dx + dy * dy
    t = 0.0 if length_sq == 0.0 else ((px - s.x1) * dx + (py - s.y1) * dy) / length_sq
    t = min(1.0, max(0.0, t))
    return math.hypot(px - (s.x1 + t * dx), py - (s.y1 + t * dy))


def _segments_intersect(a: StaticSpec, b: StaticSpec) -> bool:
    def orient(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    d1 = orient(b.x1, b.y1, b.x2, b.y2, a.x1, a.y1)
    d2 = orient(b.x1, b.y1, b.x2, b.y2, a.x2, a.y2)
    d3 = orient(a.x1, a.y1, a.x2, a.y2, b.x1, b.y1)
    d4 = orient(a.x1, a.y1, a.x2, a.y2, b.x2, b.y2)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


def segment_distance(a: StaticSpec, b: StaticSpec) -> float:
    """Distance between two segments' centre lines (0 if they cross)."""
    if _segments_intersect(a, b):
        return 0.0
    return min(
        point_segment_distance(a.x1, a.y1, b),
        point_segment_distance(a.x2, a.y2, b),
        point_segment_distance(b.x1, b.y1, a),
        point_segment_distance(b.x2, b.y2, a),
    )


def ramp_angle_deg(s: StaticSpec) -> float:
    """Inclination of a segment from horizontal, in degrees within [0, 90]."""
    return math.degrees(math.atan2(abs(s.y2 - s.y1), abs(s.x2 - s.x1)))


def _sample_ramp(rng: np.random.Generator, ranges: SceneRanges) -> StaticSpec:
    """One ramp; its horizontal extent is at most 300 px, so it never spans the 800 px width."""
    theta = math.radians(rng.uniform(*ranges.ramp_angle_deg))
    length = rng.uniform(*RAMP_LENGTH)
    tilt = 1.0 if rng.random() < 0.5 else -1.0
    hdx, hdy = 0.5 * length * math.cos(theta), 0.5 * length * math.sin(theta)
    cx = rng.uniform(60.0 + hdx, WORLD_W - 60.0 - hdx)
    # Bottom stays >= ~120 px above the floor and top <= ~450 px, leaving room to pass under
    # and to place objects above.
    cy = rng.uniform(120.0 + hdy, WORLD_H - 150.0 - hdy)
    return StaticSpec(RAMP, cx - hdx, cy - tilt * hdy, cx + hdx, cy + tilt * hdy)


def _sample_ramps(rng: np.random.Generator, ranges: SceneRanges) -> list[StaticSpec]:
    n_ramps = int(rng.integers(ranges.n_ramps[0], ranges.n_ramps[1] + 1))
    ramps: list[StaticSpec] = []
    for _ in range(n_ramps):
        # Bounded rejection sampling; if no non-crossing spot is found the ramp is dropped,
        # which is still a pure function of the seed.
        for _attempt in range(50):
            candidate = _sample_ramp(rng, ranges)
            if all(segment_distance(candidate, r) >= RAMP_GAP for r in ramps):
                ramps.append(candidate)
                break
    return ramps


def _fits(
    x: float,
    y: float,
    radius: float,
    placed: list[tuple[float, float, float]],
    ramps: list[StaticSpec],
) -> bool:
    wall_clear = radius + STATIC_RADIUS + PLACE_GAP
    if x < wall_clear or x > WORLD_W - wall_clear:
        return False
    if y < wall_clear or y > WORLD_H - wall_clear:
        return False
    if any(point_segment_distance(x, y, r) < wall_clear for r in ramps):
        return False
    return all(math.hypot(x - px, y - py) >= radius + pr + PLACE_GAP for px, py, pr in placed)


def _place(
    rng: np.random.Generator,
    radius: float,
    placed: list[tuple[float, float, float]],
    ramps: list[StaticSpec],
) -> tuple[float, float]:
    """Rejection-sample a free position; fall back to a deterministic grid scan.

    The rng is always advanced by exactly 2 * PLACE_TRIES draws so that a hard placement for one
    object does not change how many numbers later objects consume.
    """
    lo = radius + STATIC_RADIUS + PLACE_GAP
    xs = rng.uniform(lo, WORLD_W - lo, size=PLACE_TRIES)
    ys = rng.uniform(lo, WORLD_H - lo, size=PLACE_TRIES)
    for x, y in zip(xs, ys, strict=True):
        if _fits(float(x), float(y), radius, placed, ramps):
            return float(x), float(y)
    for gy in np.arange(lo, WORLD_H - lo, GRID_STEP):
        for gx in np.arange(lo, WORLD_W - lo, GRID_STEP):
            if _fits(float(gx), float(gy), radius, placed, ramps):
                return float(gx), float(gy)
    raise RuntimeError("scene generator could not place an object (should be impossible)")


def generate_scene(seed: int, ranges: SceneRanges = _TRAIN) -> Scene:
    """Build the scene defined by `seed` under `ranges`.

    Draw order: object count, ramps, then per-object properties (shape, size, mass, friction,
    elasticity, angle, velocity, spin) for all objects, then positions. Drawing properties
    before positions keeps them independent of how hard placement was.
    """
    rng = np.random.default_rng(seed)
    n_objects = int(rng.integers(ranges.n_objects[0], ranges.n_objects[1] + 1))
    ramps = _sample_ramps(rng, ranges)

    drafts: list[ObjectSpec] = []
    for _ in range(n_objects):
        shape_type = BOX if rng.random() < 0.5 else CIRCLE
        drafts.append(
            ObjectSpec(
                shape_type=shape_type,
                size=float(rng.uniform(*ranges.size)),
                x=0.0,
                y=0.0,
                mass=float(rng.uniform(*ranges.mass)),
                friction=float(rng.uniform(*ranges.friction)),
                elasticity=float(rng.uniform(*ranges.elasticity)),
                angle=float(rng.uniform(0.0, 2.0 * math.pi)),
                vx=float(rng.uniform(-START_SPEED, START_SPEED)),
                vy=float(rng.uniform(-START_SPEED, START_SPEED)),
                angular_velocity=float(rng.uniform(-START_SPIN, START_SPIN)),
            )
        )

    # Place large objects first: they are hardest to fit. Sorting by (radius, index) is a total
    # order, so it is deterministic; slot order in the scene stays the draw order.
    order = sorted(range(n_objects), key=lambda i: (-drafts[i].bounding_radius, i))
    positions: dict[int, tuple[float, float]] = {}
    placed: list[tuple[float, float, float]] = []
    for i in order:
        x, y = _place(rng, drafts[i].bounding_radius, placed, ramps)
        positions[i] = (x, y)
        placed.append((x, y, drafts[i].bounding_radius))

    objects = tuple(replace(d, x=positions[i][0], y=positions[i][1]) for i, d in enumerate(drafts))
    return Scene(seed=seed, objects=objects, statics=boundary_statics() + tuple(ramps))
