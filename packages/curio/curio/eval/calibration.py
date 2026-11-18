"""Is the ensemble's uncertainty trustworthy? (Milestone 5 diagnostics.)

WHY: the disagreement and information-gain strategies spend the experiment budget according to
the ensemble's std. If that std is not calibrated (too small where the model is wrong, or
unrelated to error), the strategies are steering by a broken compass, and a "win" for active
selection could be luck. These checks are reported alongside every active-loop result.

All functions take `mean`, `std`, `target` of shape [B, ..., MAX_OBJ, 4] (any number of middle
axes, e.g. rollout steps; last axis = x, y, vx, vy) and `mask` [B, MAX_OBJ]; padded slots never
count, whatever they hold (they are dropped before any arithmetic, so NaN there is harmless).

The intervals are Gaussian (mean +- z * std). An ensemble's spread is not literally Gaussian,
but a Gaussian reading is what the information-gain strategy assumes, so it is the reading to
check. The reliability curve over many levels shows where the Gaussian reading breaks (e.g.
heavy tails: fine at 50%, under-covering at 95%).
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

STATE_NAMES: tuple[str, ...] = ("x", "y", "vx", "vy")
RELIABILITY_LEVELS: tuple[float, ...] = tuple(round(0.1 + 0.05 * i, 2) for i in range(18))
"""Nominal levels 0.10, 0.15, ..., 0.95 for the reliability curve."""
DEFAULT_MIN_STD: float = 1e-3
"""NLL std floor (in the data's units, px or px/s). WHY: K members can agree exactly (padded or
resting objects, identical initialisation), and log(0) is -inf; without a floor a single exact
hit would dominate the mean. 1e-3 sits just above float32 storage resolution of positions in an
800 px world (~6e-5), so it never flatters a std that the data could not distinguish from 0."""


def _gaussian_z(level: float) -> float:
    """Half-width in stds of the central `level` interval: Phi^-1((1 + level) / 2)."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    return NormalDist().inv_cdf((1.0 + level) / 2.0)


def _real(
    mean: np.ndarray, std: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten to [n_real, F] rows over real objects (all middle axes kept as rows)."""
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if not mean.shape == std.shape == target.shape or mean.ndim < 3:
        raise ValueError(
            f"mean/std/target must share a [B,...,MAX_OBJ,F] shape, got "
            f"{mean.shape} {std.shape} {target.shape}"
        )
    m = np.asarray(mask, dtype=bool)
    if m.shape != (mean.shape[0], mean.shape[-2]):
        raise ValueError(f"mask must be {(mean.shape[0], mean.shape[-2])}, got {m.shape}")
    full = np.broadcast_to(
        m.reshape(m.shape[0], *([1] * (mean.ndim - 3)), m.shape[1]), mean.shape[:-1]
    )
    return mean[full], std[full], target[full]


@dataclass(frozen=True)
class CoverageResult:
    """Empirical coverage of Gaussian intervals; a calibrated ensemble has coverage ~ level."""

    level: float
    coverage: float
    """Fraction of real coordinates (all features) inside the `level` interval."""
    per_dim: dict[str, float]
    """Same, per state feature (x, y, vx, vy): position and velocity are often off differently."""
    levels: np.ndarray
    """Nominal levels of the reliability curve (`RELIABILITY_LEVELS`)."""
    curve: np.ndarray
    """Empirical coverage at each nominal level (plot against `levels`; diagonal = calibrated)."""
    n: int
    """Real coordinates per feature that were scored."""


def interval_coverage(
    mean: np.ndarray,
    std: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    level: float = 0.9,
) -> CoverageResult:
    """Fraction of real coordinates whose target lies in the central `level` Gaussian interval.

    A calibrated ensemble gives ~`level` (0.9 -> mean +- 1.645 std). Lower means over-confident
    (the usual failure of small ensembles), higher means needlessly cautious. A coordinate with
    std 0 counts as covered only if the prediction is exact.
    """
    mu, sd, y = _real(mean, std, target, mask)
    if mu.shape[0] == 0:
        raise ValueError("mask selects no real objects")
    ratio = np.abs(y - mu)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(sd > 0, ratio / sd, np.where(ratio == 0, 0.0, np.inf))
    inside = ratio <= _gaussian_z(level)
    levels = np.asarray(RELIABILITY_LEVELS)
    curve = np.array([float(np.mean(ratio <= _gaussian_z(lv))) for lv in levels])
    names = STATE_NAMES if mu.shape[1] == len(STATE_NAMES) else tuple(map(str, range(mu.shape[1])))
    return CoverageResult(
        level=level,
        coverage=float(inside.mean()),
        per_dim={n: float(v) for n, v in zip(names, inside.mean(axis=0), strict=True)},
        levels=levels,
        curve=curve,
        n=int(mu.shape[0]),
    )


def ensemble_nll(
    mean: np.ndarray,
    std: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    min_std: float = DEFAULT_MIN_STD,
) -> float:
    """Mean Gaussian negative log-likelihood of the targets under N(mean, max(std, min_std)^2).

    Rewards both accuracy and honest uncertainty in one number; lower is better. Averaged over
    real coordinates. See `DEFAULT_MIN_STD` for why the floor exists.
    """
    if min_std <= 0:
        raise ValueError(f"min_std must be > 0, got {min_std}")
    mu, sd, y = _real(mean, std, target, mask)
    if mu.shape[0] == 0:
        return float("nan")
    s2 = np.maximum(sd, min_std) ** 2
    return float(np.mean(0.5 * np.log(2.0 * np.pi * s2) + (y - mu) ** 2 / (2.0 * s2)))


def rankdata(x: np.ndarray) -> np.ndarray:
    """1-based ranks with ties sharing their average rank (as scipy's `rankdata` 'average')."""
    x = np.asarray(x, dtype=np.float64).ravel()
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)  # rank of the last member of each tie group
    return (upper - (counts - 1) / 2.0)[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation (Pearson on average ranks); NaN if < 2 points or no spread."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} vs {b.shape}")
    if a.size < 2:
        return float("nan")
    ra, rb = rankdata(a) - (a.size + 1) / 2.0, rankdata(b) - (b.size + 1) / 2.0
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


@dataclass(frozen=True)
class ErrorDisagreement:
    """Does the ensemble disagree more where it is more wrong?"""

    spearman: float
    """Rank correlation between position std norm and position error norm (1 = perfect order)."""
    n: int
    """Number of (real object, middle-axis index) points."""
    bins: list[dict[str, float]]
    """Equal-count bins of std: `std_lo`, `std_hi`, `mean_std`, `mean_error`, `count`, for an
    error-vs-std plot. For a calibrated isotropic Gaussian (std s per coordinate, so
    ||std_xy|| = s * sqrt(2)) the expected error norm is s * sqrt(pi / 2), i.e.
    mean_error ~ (sqrt(pi) / 2) * mean_std ~ 0.89 * mean_std."""


def error_disagreement_correlation(
    mean: np.ndarray,
    std: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    *,
    n_bins: int = 10,
) -> ErrorDisagreement:
    """Spearman correlation, over real objects, between position error and position std.

    The property the strategies actually rely on: where the ensemble disagrees more, is the
    model really more wrong? Rank correlation, because only the ordering matters for selection
    (and it is robust to the heavy tails of rollout errors). Error = ||target_xy - mean_xy||,
    uncertainty = ||std_xy||, one point per real object per middle-axis index.
    """
    mu, sd, y = _real(mean, std, target, mask)
    err = np.linalg.norm(y[:, :2] - mu[:, :2], axis=1)
    unc = np.linalg.norm(sd[:, :2], axis=1)
    bins: list[dict[str, float]] = []
    if unc.size:
        order = np.argsort(unc, kind="stable")
        for chunk in np.array_split(order, min(n_bins, unc.size)):
            if chunk.size == 0:
                continue
            bins.append(
                {
                    "std_lo": float(unc[chunk].min()),
                    "std_hi": float(unc[chunk].max()),
                    "mean_std": float(unc[chunk].mean()),
                    "mean_error": float(err[chunk].mean()),
                    "count": float(chunk.size),
                }
            )
    return ErrorDisagreement(spearman=spearman(unc, err), n=int(unc.size), bins=bins)


def calibration_report(
    mean: np.ndarray,
    std: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    *,
    min_std: float = DEFAULT_MIN_STD,
) -> str:
    """Plain-text summary: coverage at 50/90%, per-dim coverage, NLL, Spearman, binned table."""
    c50 = interval_coverage(mean, std, target, mask, level=0.5)
    c90 = interval_coverage(mean, std, target, mask, level=0.9)
    nll = ensemble_nll(mean, std, target, mask, min_std=min_std)
    ed = error_disagreement_correlation(mean, std, target, mask)
    dims = "  ".join(f"{k} {v:.3f}" for k, v in c90.per_dim.items())
    lines = [
        f"calibration over {c90.n} real object-steps",
        f"coverage@0.50 {c50.coverage:.3f}  coverage@0.90 {c90.coverage:.3f} (calibrated = level)",
        f"coverage@0.90 per dim: {dims}",
        "reliability: "
        + "  ".join(f"{lv:.2f}->{cv:.2f}" for lv, cv in zip(c90.levels, c90.curve, strict=True)),
        f"NLL {nll:.3f} (std floor {min_std:g})",
        f"Spearman(std, error) {ed.spearman:.3f} over {ed.n} points",
        f"{'std range':>21} {'mean std':>9} {'mean err':>9} {'count':>6}",
    ]
    for b in ed.bins:
        rng = f"[{b['std_lo']:.3g}, {b['std_hi']:.3g}]"
        lines.append(
            f"{rng:>21} {b['mean_std']:>9.3g} {b['mean_error']:>9.3g} {int(b['count']):>6}"
        )
    return "\n".join(lines)
