"""Property-recovery metrics: how well fitted hidden properties match the truth.

WHY a separate module: the fitted engine, the context encoder's probes and the active loop all
need the same answer to "which properties did the experiments reveal, and how accurately?".
Pooling objects across scenes and reporting identified vs. not identified separately keeps a
good mean from hiding properties that were simply never exercised.
"""

from __future__ import annotations

import numpy as np

from curio.env.scene import HIDDEN_FEATURES


def r2_score(true: np.ndarray, pred: np.ndarray) -> float:
    """Coefficient of determination over a flat sample (NaN if the truth is constant)."""
    true = np.asarray(true, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    ss_tot = float(np.sum((true - true.mean()) ** 2)) if true.size else 0.0
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - float(np.sum((true - pred) ** 2)) / ss_tot


def property_recovery(
    true: np.ndarray,
    pred: np.ndarray,
    identified: np.ndarray | None = None,
) -> dict[str, float]:
    """Recovery metrics for objects pooled over scenes: `true`, `pred` are [N_obj, 3].

    Per property p in (mass, friction, elasticity): `{p}_mae`, `{p}_median_ae`, `{p}_r2`, and
    with `identified` [N_obj, 3]: `{p}_ident` (fraction flagged identified), `{p}_mae_ident` and
    `{p}_mae_unident` (NaN when empty). Mass also gets `mass_rel` = mean |pred - true| / true,
    because a 0.2 error means something different at mass 0.5 and at mass 5.
    """
    true = np.asarray(true, dtype=np.float64).reshape(-1, 3)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 3)
    out: dict[str, float] = {}
    for p, name in enumerate(HIDDEN_FEATURES):
        err = np.abs(pred[:, p] - true[:, p])
        out[f"{name}_mae"] = float(err.mean()) if err.size else float("nan")
        out[f"{name}_median_ae"] = float(np.median(err)) if err.size else float("nan")
        out[f"{name}_r2"] = r2_score(true[:, p], pred[:, p])
        if identified is not None:
            ident = np.asarray(identified, dtype=bool).reshape(-1, 3)[:, p]
            out[f"{name}_ident"] = float(ident.mean()) if ident.size else float("nan")
            out[f"{name}_mae_ident"] = float(err[ident].mean()) if ident.any() else float("nan")
            out[f"{name}_mae_unident"] = (
                float(err[~ident].mean()) if (~ident).any() else float("nan")
            )
    out["mass_rel"] = float(np.mean(np.abs(pred[:, 0] - true[:, 0]) / true[:, 0]))
    return out
