"""Scene constants and plain, immutable scene descriptions.

A `Scene` is pure data (no Pymunk objects) so it can be hashed, pickled, stored next to a
dataset and rebuilt into an identical physics space at any time. Everything a later stage
needs to re-simulate an experiment is the `Scene` plus an `Action`.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- Time ---------------------------------------------------------------------------------
DT: float = 1.0 / 120.0
"""Physics step. At the largest impulse on the lightest object (~1800 px/s) a body moves about
15 px per step, roughly the smallest radius: fast impacts can overlap for a few frames before
the solver separates them, but nothing tunnels through the 3 px-thick statics in testing."""
RECORD_EVERY: int = 2
"""Physics steps between recorded frames (recorded rate = 60 Hz)."""
FRAME_DT: float = DT * RECORD_EVERY
"""Time between two recorded frames; every model predicts state deltas over this interval."""
T: int = 100
"""Recorded frames per trajectory (frame 0 is the post-impulse initial state)."""

# --- Padding / tensor layout ----------------------------------------------------------------
MAX_OBJ: int = 6
MAX_STATIC: int = 6
"""Floor + left wall + right wall + ceiling + up to 2 ramps."""
OBS_DIM: int = 8
OBS_FEATURES: tuple[str, ...] = (
    "x",
    "y",
    "vx",
    "vy",
    "angle",
    "angular_velocity",
    "shape_type",
    "size",
)
HIDDEN_FEATURES: tuple[str, ...] = ("mass", "friction", "elasticity")
"""Properties the agent must infer. They are never part of the observation."""

# --- World --------------------------------------------------------------------------------
WORLD_W: float = 800.0
WORLD_H: float = 600.0
GRAVITY: tuple[float, float] = (0.0, -900.0)
"""Pixel-like units: Pymunk's defaults (collision slop, bias) are tuned for this scale. y is up."""
STATIC_RADIUS: float = 3.0
"""Thickness (radius) of static segments; gives the narrow-phase some margin against tunnelling."""

# --- Enumerations ---------------------------------------------------------------------------
CIRCLE: int = 0
BOX: int = 1

FLOOR: int = 0
WALL: int = 1
RAMP: int = 2
CEILING: int = 3


@dataclass(frozen=True)
class ObjectSpec:
    """Initial state and hidden properties of one dynamic object.

    `size` is the radius for circles and the half-extent of a square for boxes; using squares
    lets one scalar describe both shapes so OBS_DIM stays at 8.
    """

    shape_type: int
    size: float
    x: float
    y: float
    vx: float
    vy: float
    angle: float
    angular_velocity: float
    mass: float
    friction: float
    elasticity: float

    @property
    def bounding_radius(self) -> float:
        """Radius of a circle that contains the shape at any rotation (used for overlap tests)."""
        return self.size * (2.0**0.5) if self.shape_type == BOX else self.size


@dataclass(frozen=True)
class StaticSpec:
    """A static segment from (x1, y1) to (x2, y2); `kind` is FLOOR, WALL, RAMP or CEILING."""

    kind: int
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class Scene:
    """A complete, deterministic description of an experiment's world before any action.

    Gravity is a field (not a hard-coded constant) so tests can build zero-gravity scenes in
    which a free object's motion is analytically predictable.
    """

    seed: int
    objects: tuple[ObjectSpec, ...]
    statics: tuple[StaticSpec, ...]
    gravity: tuple[float, float] = GRAVITY

    @property
    def n_objects(self) -> int:
        return len(self.objects)
