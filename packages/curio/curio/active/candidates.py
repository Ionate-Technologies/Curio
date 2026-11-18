"""Candidate experiments for one round of the active loop.

WHY random proposals: the strategies differ in how they *score* experiments, not in what they
may choose from. Giving every strategy the same uniformly random pool (same rng -> same pool)
keeps the comparison about selection alone. 64 candidates is enough to contain informative
pushes (towards another object, into a wall, along the floor) without making scoring slow.
"""

from __future__ import annotations

import numpy as np

from curio.env.actions import sample_action

N_CANDIDATES: int = 64


def propose_candidates(
    rng: np.random.Generator, n_objects: int, n: int = N_CANDIDATES
) -> np.ndarray:
    """`n` random impulses as rows [object_id, angle, magnitude], float64 [n, 3].

    Drawn with `curio.env.actions.sample_action`, so ranges match the dataset exactly; the
    result is a pure function of the rng state. Angle and magnitude are rounded to float32
    values (as the dataset writer does) so a chosen candidate survives float32 storage and can
    be re-simulated bit-exactly from what is saved.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    rows = np.stack([sample_action(rng, n_objects).to_array() for _ in range(n)])
    return rows.astype(np.float32).astype(np.float64)
