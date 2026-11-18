"""Linear probes from the latent z to the true hidden properties (the Milestone 4 gate).

WHY this is a gate, not a nice-to-have: a z-conditioned model can lower rollout error for the
wrong reasons (z memorising scene layout, or acting as extra capacity). If a LINEAR map from z to
mass/friction/elasticity explains little variance on held-out scenes, z has not learned the
properties, and the active loop's "property recovery" would be measuring nothing. Linear on
purpose: it asks whether the information is readily available in z, not whether a powerful
probe can dig it out. The flip side, which the tests document: a z that encodes a property only
non-linearly (e.g. |friction - 0.5|) scores ~0 here even though the information is present.

Milestone 4 GATE: R^2 for mass clearly above zero (bootstrap 95% CI lower bound > 0), aiming
for >= `MASS_R2_TARGET`, AND z improves rollout error (checked elsewhere). If either fails, stop
and diagnose before Milestone 5.

Protocol choices:
- The caller passes TRAIN and TEST scenes separately (e.g. latents inferred on the train and
  test_id splits). Splitting by scene, never by object, matters: objects of one scene share an
  episode, so an object-level split would leak scene-specific structure into the test set.
- The headline is held-out R^2. Train R^2 is reported only to diagnose overfitting (a large
  train/test gap with many z dimensions and few scenes).
- A shuffled-label control refits the probe after permuting the train labels across objects.
  It must come out ~0 (slightly negative); anything clearly positive means leakage or a bug in
  the pipeline, not a good z.
- A "prior" reference (probing z inferred with no experiments) is just another call to
  `fit_linear_probe` on those latents; it is not built in because only the caller has them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from curio.env.scene import HIDDEN_FEATURES

MASS_R2_TARGET: float = 0.8
"""Target held-out R^2 for mass at the Milestone 4 gate (anything near 0 is a hard fail)."""

PROBE_TARGETS: tuple[str, ...] = ("mass", "log_mass", "friction", "elasticity")
"""Probed quantities. log(mass) is probed as well as mass because mass acts multiplicatively
(dv = J / m): a z can encode it linearly in log space and look mediocre on raw mass."""

DEFAULT_RIDGE: float = 1e-3
DEFAULT_BOOTSTRAP: int = 1000
_STD_FLOOR: float = 1e-8
"""Standardisation floor so a constant z dimension yields a zero weight, not a division by 0."""


@dataclass(frozen=True)
class ProbeResult:
    """Probe scores per target in `PROBE_TARGETS`; every R^2 except `r2_train` is held-out."""

    r2: dict[str, float]
    """Held-out (test-scene) R^2: the headline."""
    r2_train: dict[str, float]
    """In-sample R^2, for overfitting diagnosis only."""
    r2_shuffled: dict[str, float]
    """Held-out R^2 of a probe fitted on permuted train labels: should be ~0."""
    ci95: dict[str, tuple[float, float]]
    """Bootstrap 95% interval of the held-out R^2, resampling TEST SCENES with replacement."""
    weights: np.ndarray
    """[z_dim + 1, len(PROBE_TARGETS)] map in raw z units, last row = bias (see `predict`)."""
    n_train: int
    """Real objects used to fit."""
    n_test: int
    """Real objects scored."""
    n_test_scenes: int
    r2_by_group: dict[str, dict[str, float]] = field(default_factory=dict)
    """Held-out R^2 per group label (e.g. "circle"/"box"): same probe, that group's test objects;
    each also carries "n", the number of objects in the group."""

    def predict(self, z: np.ndarray) -> np.ndarray:
        """Probe outputs [..., len(PROBE_TARGETS)] for latents z [..., z_dim]."""
        return np.asarray(z, dtype=np.float64) @ self.weights[:-1] + self.weights[-1]

    def clearly_above_zero(self, target: str = "mass") -> bool:
        """True if the bootstrap 95% CI of the held-out R^2 lies entirely above 0."""
        return bool(self.ci95[target][0] > 0.0)

    def passes_gate(self, target: str = "mass", r2_target: float = MASS_R2_TARGET) -> bool:
        """Probe half of the Milestone 4 gate: held-out R^2 >= `r2_target` and CI above zero.

        Defaults to raw mass, as the gate is documented; pass `target="log_mass"` to apply it in
        log space, but say so when reporting (choosing the better of two after looking is a
        mild form of the garden of forking paths).
        """
        return bool(self.r2[target] >= r2_target and self.clearly_above_zero(target))


def _targets(hidden: np.ndarray) -> np.ndarray:
    """[n, 3] hidden rows (mass, friction, elasticity) -> [n, 4] in `PROBE_TARGETS` order."""
    mass = hidden[:, 0]
    return np.stack([mass, np.log(np.maximum(mass, 1e-12)), hidden[:, 1], hidden[:, 2]], axis=1)


def _real(
    z: np.ndarray, hidden: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Real objects only, selected BEFORE any arithmetic so padded garbage (even NaN) never
    enters; also returns the scene index of each object, for scene-level bootstrap."""
    z = np.asarray(z, dtype=np.float64)
    hidden = np.asarray(hidden, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if z.ndim != 3 or hidden.shape[:2] != z.shape[:2] or hidden.shape[2] != len(HIDDEN_FEATURES):
        raise ValueError(
            f"need z [N,MAX_OBJ,D] and hidden [N,MAX_OBJ,3], got {z.shape} {hidden.shape}"
        )
    if m.shape != z.shape[:2]:
        raise ValueError(f"mask must be {z.shape[:2]}, got {m.shape}")
    scene = np.broadcast_to(np.arange(z.shape[0])[:, None], m.shape)[m]
    return z[m], _targets(hidden[m]), scene


def _fit(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    """Closed-form ridge on standardised x with an unpenalised bias; weights in raw x units.

    The penalty is applied to (X^T X / n), i.e. relative to unit-variance features, so `ridge`
    means the same thing whatever the number of objects or the scale of z.
    """
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), _STD_FLOOR)
    xs = (x - mu) / sd
    ymu = y.mean(axis=0)
    n, d = xs.shape
    gram = xs.T @ xs / n + ridge * np.eye(d)
    w_std = np.linalg.solve(gram, xs.T @ (y - ymu) / n)  # [d, P]
    w = w_std / sd[:, None]
    bias = ymu - mu @ w
    return np.vstack([w, bias[None]])


def _r2(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Per-column R^2 = 1 - SSE/SST around the evaluated set's own mean (NaN if SST = 0)."""
    sse = ((y - pred) ** 2).sum(axis=0)
    sst = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sst > 0, 1.0 - sse / sst, np.nan)


def _bootstrap_ci(
    y: np.ndarray, pred: np.ndarray, scene: np.ndarray, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    """[P, 2] percentile 95% CI of R^2 resampling whole test scenes (the independent unit).

    Per-scene sufficient statistics (n, sum y, sum y^2, SSE) make each replicate a sum over
    resampled scenes, so 1000 replicates cost one fancy-indexing pass.
    """
    _, inv = np.unique(scene, return_inverse=True)
    s = int(inv.max()) + 1
    p = y.shape[1]
    cnt = np.bincount(inv, minlength=s).astype(np.float64)
    sy = np.stack([np.bincount(inv, y[:, j], s) for j in range(p)], axis=1)
    syy = np.stack([np.bincount(inv, y[:, j] ** 2, s) for j in range(p)], axis=1)
    sse = np.stack([np.bincount(inv, (y[:, j] - pred[:, j]) ** 2, s) for j in range(p)], axis=1)
    idx = rng.integers(0, s, size=(n_boot, s))
    n_b = cnt[idx].sum(axis=1)[:, None]
    sst_b = syy[idx].sum(axis=1) - sy[idx].sum(axis=1) ** 2 / n_b
    with np.errstate(divide="ignore", invalid="ignore"):
        r2_b = np.where(sst_b > 1e-12, 1.0 - sse[idx].sum(axis=1) / sst_b, np.nan)
    return np.nanpercentile(r2_b, [2.5, 97.5], axis=0).T


def fit_linear_probe(
    z_train: np.ndarray,
    hidden_train: np.ndarray,
    mask_train: np.ndarray,
    z_test: np.ndarray,
    hidden_test: np.ndarray,
    mask_test: np.ndarray,
    *,
    ridge: float = DEFAULT_RIDGE,
    groups_test: np.ndarray | None = None,
    group_names: Mapping[int, str] | None = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
) -> ProbeResult:
    """Fit ridge z -> hidden on real objects of the train scenes; score on the test scenes.

    Shapes: `z_*` [N, MAX_OBJ, z_dim], `hidden_*` [N, MAX_OBJ, 3] (mass, friction, elasticity),
    `mask_*` [N, MAX_OBJ]. `groups_test` [N_test, MAX_OBJ] holds optional integer labels for a
    per-group breakdown (e.g. the shape column of obs frame 0); `group_names` maps them to names.
    `seed` drives the label shuffle and the bootstrap, so a result is reproducible.
    """
    if ridge < 0:
        raise ValueError(f"ridge must be >= 0, got {ridge}")
    x_tr, y_tr, _ = _real(z_train, hidden_train, mask_train)
    x_te, y_te, scene_te = _real(z_test, hidden_test, mask_test)
    if x_tr.shape[1] != x_te.shape[1]:
        raise ValueError(f"z_dim differs: train {x_tr.shape[1]}, test {x_te.shape[1]}")
    if len(x_tr) < 2 or len(x_te) < 2:
        raise ValueError(f"need >= 2 real objects per side, got {len(x_tr)} / {len(x_te)}")
    rng = np.random.default_rng(seed)

    w = _fit(x_tr, y_tr, ridge)
    pred_tr = x_tr @ w[:-1] + w[-1]
    pred_te = x_te @ w[:-1] + w[-1]
    w_shuf = _fit(x_tr, y_tr[rng.permutation(len(y_tr))], ridge)
    pred_shuf = x_te @ w_shuf[:-1] + w_shuf[-1]
    ci = _bootstrap_ci(y_te, pred_te, scene_te, n_bootstrap, rng)

    def named(vals: np.ndarray) -> dict[str, float]:
        return {t: float(v) for t, v in zip(PROBE_TARGETS, vals, strict=True)}

    by_group: dict[str, dict[str, float]] = {}
    if groups_test is not None:
        g = np.asarray(groups_test)[np.asarray(mask_test, dtype=bool)]
        for label in np.unique(g):
            sel = g == label
            name = (group_names or {}).get(int(label), str(int(label)))
            by_group[name] = named(_r2(y_te[sel], pred_te[sel]))
            by_group[name]["n"] = float(sel.sum())

    return ProbeResult(
        r2=named(_r2(y_te, pred_te)),
        r2_train=named(_r2(y_tr, pred_tr)),
        r2_shuffled=named(_r2(y_te, pred_shuf)),
        ci95={t: (float(lo), float(hi)) for t, (lo, hi) in zip(PROBE_TARGETS, ci, strict=True)},
        weights=w,
        n_train=len(x_tr),
        n_test=len(x_te),
        n_test_scenes=len(np.unique(scene_te)),
        r2_by_group=by_group,
    )


def probe_report(result: ProbeResult) -> str:
    """Plain-text table: held-out R^2 with CI, train R^2, shuffled control, then the gate."""
    lines = [
        f"linear probe: {result.n_train} train objects, {result.n_test} test objects "
        f"({result.n_test_scenes} test scenes)",
        f"{'target':<11} {'test R2':>8} {'95% CI':>17} {'train R2':>9} {'shuffled':>9}",
    ]
    for t in PROBE_TARGETS:
        lo, hi = result.ci95[t]
        lines.append(
            f"{t:<11} {result.r2[t]:>8.3f} {f'[{lo:.3f}, {hi:.3f}]':>17} "
            f"{result.r2_train[t]:>9.3f} {result.r2_shuffled[t]:>9.3f}"
        )
    for name, vals in result.r2_by_group.items():
        cells = "  ".join(f"{t} {vals[t]:.3f}" for t in PROBE_TARGETS)
        lines.append(f"  group {name} (n={int(vals['n'])}): {cells}")
    verdict = "PASS" if result.passes_gate() else "FAIL"
    lines.append(
        f"gate (mass R2 >= {MASS_R2_TARGET} and CI > 0): {verdict}; "
        f"mass clearly above zero: {result.clearly_above_zero()}"
    )
    return "\n".join(lines)
