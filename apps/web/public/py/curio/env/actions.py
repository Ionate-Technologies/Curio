"""Experiments: a single impulse applied to one object at t=0.

One impulse per experiment keeps the action space small (object, direction, strength) while
still letting the agent probe each hidden property: a push reveals mass through the resulting
velocity, friction through how fast it slides to rest, elasticity through how it bounces.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

IMPULSE_RANGE: tuple[float, float] = (100.0, 800.0)
"""Impulse magnitude bounds (mass * px/s). 800 on the lightest object gives 1600 px/s."""


@dataclass(frozen=True)
class Action:
    """An impulse of `magnitude` in direction `angle` (radians) at `object_id`'s centre of mass.

    Applying at the centre of mass means the impulse changes linear velocity only, so the
    instantaneous response is exactly impulse / mass.
    """

    object_id: int
    angle: float
    magnitude: float

    @property
    def impulse(self) -> tuple[float, float]:
        return (self.magnitude * math.cos(self.angle), self.magnitude * math.sin(self.angle))

    def to_array(self) -> np.ndarray:
        """[object_id, angle, magnitude] as float64 (object_id is integral)."""
        return np.array([self.object_id, self.angle, self.magnitude], dtype=np.float64)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> Action:
        a = np.asarray(arr, dtype=np.float64).reshape(3)
        return cls(object_id=int(round(a[0])), angle=float(a[1]), magnitude=float(a[2]))


NO_ACTION_ARRAY: np.ndarray = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
"""Array form used when a trajectory was simulated without any action (passive observation)."""


def sample_action(rng: np.random.Generator, n_objects: int) -> Action:
    """Uniform random experiment: object, direction in [0, 2pi), magnitude in IMPULSE_RANGE."""
    if n_objects < 1:
        raise ValueError("n_objects must be >= 1")
    object_id = int(rng.integers(0, n_objects))
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    magnitude = float(rng.uniform(*IMPULSE_RANGE))
    return Action(object_id=object_id, angle=angle, magnitude=magnitude)
