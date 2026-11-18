"""Per-feature standardisation.

Models train on normalised inputs and targets: positions (hundreds of px), velocities
(up to ~10^3 px/s) and angles (~1 rad) differ by orders of magnitude, which would otherwise
dominate the loss. Statistics are stored with the model so predictions can be inverted to
physical units.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Normalizer:
    """`(x - mean) / std` over trailing feature axes.

    `mean`/`std` have the shape of `x` with the fitted `axis` reduced, so they broadcast against
    any array whose trailing dimensions match the feature dimensions.
    """

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, axis: int | tuple[int, ...] = 0, eps: float = 1e-6) -> Normalizer:
        """Fit on `x`, reducing over `axis` (the leading/sample axes).

        `std` is floored at `eps` so constant features (e.g. shape_type in a one-shape dataset)
        do not produce a division by zero. Exclude padded slots before fitting.
        """
        x = np.asarray(x, dtype=np.float64)
        mean = x.mean(axis=axis)
        std = np.maximum(x.std(axis=axis), eps)
        return cls(mean=mean, std=std)

    def apply(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def invert(self, z: np.ndarray) -> np.ndarray:
        return z * self.std + self.mean

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Normalizer:
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float64), std=np.asarray(d["std"], dtype=np.float64)
        )
