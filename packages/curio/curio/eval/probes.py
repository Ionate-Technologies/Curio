"""STUB (Milestone 4): linear probes from the latent z to the true hidden properties.

WHY this is a gate, not a nice-to-have: a z-conditioned model can lower rollout error for the
wrong reasons (z memorising scene layout, or acting as extra capacity). If a LINEAR map from z to
mass/friction/elasticity explains little variance on held-out scenes, z has not learned the
properties, and the active loop's "property recovery" would be measuring nothing. Linear on
purpose: it asks whether the information is readily available in z, not whether a powerful
probe can dig it out.

Milestone 4 GATE: R^2 for mass clearly above zero (aim >= `MASS_R2_TARGET`) AND z improves
rollout error. If either fails, stop and diagnose before Milestone 5.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from curio.env.scene import HIDDEN_FEATURES

MASS_R2_TARGET: float = 0.8
"""Target held-out R^2 for mass at the Milestone 4 gate (anything near 0 is a hard fail)."""


@dataclass(frozen=True)
class ProbeResult:
    """Held-out R^2 per hidden property (keys = `HIDDEN_FEATURES`) and probe weights."""

    r2: dict[str, float]
    weights: np.ndarray
    """[z_dim + 1, 3] linear map (last row = bias) from z to (mass, friction, elasticity)."""
    n_train: int
    n_test: int

    def passes_gate(self) -> bool:
        """True if mass R^2 reaches `MASS_R2_TARGET` (the rollout half of the gate is separate)."""
        return self.r2[HIDDEN_FEATURES[0]] >= MASS_R2_TARGET


def fit_linear_probe(
    z: np.ndarray,
    hidden: np.ndarray,
    mask: np.ndarray,
    *,
    test_fraction: float = 0.2,
    ridge: float = 1e-3,
    rng: np.random.Generator | None = None,
) -> ProbeResult:
    """Fit ridge regression z -> hidden on real objects and report held-out R^2 per property.

    Shapes: `z` [N, MAX_OBJ, z_dim], `hidden` [N, MAX_OBJ, 3], `mask` [N, MAX_OBJ] (N scenes).

    TODO(Milestone 4):
    - Split by SCENE, not by object (objects of one scene share an episode; splitting objects
      would leak), using `rng` for the permutation.
    - Standardise z on the train part; closed-form ridge; R^2 = 1 - SSE/SST on the test part.
    - Report R^2 on log(mass) too: mass acts multiplicatively (dv = J / m), so z may encode it
      linearly in log space.
    - Also report the probe on the prior z (E = 0) as the chance-level reference.
    """
    raise NotImplementedError("fit_linear_probe is Milestone 4")
