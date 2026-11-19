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

Small-K caveat (pass `n_members`): with K members, `std` is a K-sample estimate and the target
is a fresh draw, so even a PERFECTLY calibrated ensemble (members and target i.i.d. from the
same Gaussian) under-covers the Gaussian interval: ~0.75 at the 0.90 level for K = 5. The
honest reference is then `reference_coverage(level, K)`, and the proper interval is the
Student-t predictive one, mean +- t_{K-1,(1+level)/2} * sqrt(1 + 1/K) * std_ddof1, which a
perfect K-member ensemble covers at exactly `level`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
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


def t_abs_cdf(a: float, df: int) -> float:
    """P(|T| <= a) for Student t with `df` degrees of freedom.

    Numpy only (scipy is not a dependency): Simpson integration of the density on [0, a] with a
    fine fixed grid, accurate to ~1e-9 for the arguments used here."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if a <= 0:
        return 0.0
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    x = np.linspace(0.0, a, 20001)
    f = c * (1.0 + x * x / df) ** (-(df + 1) / 2)
    h = x[1] - x[0]
    integral = h / 3.0 * (f[0] + f[-1] + 4.0 * f[1:-1:2].sum() + 2.0 * f[2:-1:2].sum())
    return float(min(1.0, 2.0 * integral))


@lru_cache(maxsize=256)
def t_half_width(level: float, df: int) -> float:
    """Central-interval half-width t_{df,(1+level)/2} (the t analogue of `_gaussian_z`), by
    bisection on `t_abs_cdf`."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    lo, hi = 0.0, 1.0
    while t_abs_cdf(hi, df) < level:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if t_abs_cdf(mid, df) < level else (lo, mid)
    return 0.5 * (lo + hi)


def reference_coverage(level: float, n_members: int) -> float:
    """Coverage a PERFECTLY calibrated `n_members`-member ensemble shows under the Gaussian
    construction mean +- z * std (std = population std over members, ddof 0, as `np.std`).

    Closed form: with members and target i.i.d. N(mu, s^2), (y - mean) / (std_ddof1 *
    sqrt(1 + 1/K)) ~ t_{K-1}, and std_ddof0 = std_ddof1 * sqrt((K - 1) / K), so the interval
    covers iff |t_{K-1}| <= z * sqrt((K - 1) / (K + 1)). K = 5, level 0.9 -> ~0.75."""
    if n_members < 2:
        raise ValueError(f"n_members must be >= 2, got {n_members}")
    k = n_members
    return t_abs_cdf(_gaussian_z(level) * math.sqrt((k - 1) / (k + 1)), k - 1)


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
    n_members: int | None = None
    """Ensemble size K, when given; the two fields below are None without it."""
    reference: float | None = None
    """Gaussian-interval coverage a perfectly calibrated K-member ensemble would show at `level`
    (`reference_coverage`): the number to compare `coverage` with, not `level`."""
    t_coverage: float | None = None
    """Coverage of the Student-t predictive interval at `level`; calibrated = `level`."""


def interval_coverage(
    mean: np.ndarray,
    std: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    level: float = 0.9,
    n_members: int | None = None,
) -> CoverageResult:
    """Fraction of real coordinates whose target lies in the central `level` Gaussian interval.

    An infinitely large calibrated ensemble gives ~`level` (0.9 -> mean +- 1.645 std). Lower
    means over-confident, higher means needlessly cautious. A coordinate with std 0 counts as
    covered only if the prediction is exact.

    With `n_members` = K (>= 2; `std` must then be the population std over the K members, ddof
    0, as `np.std` gives) the result also carries the K-member reference coverage and the
    coverage of the t predictive interval (see the module docstring).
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
    reference = t_cov = None
    if n_members is not None:
        k = int(n_members)
        reference = reference_coverage(level, k)
        # ratio is |y - mean| / std_ddof0; the t interval is t * sqrt(1 + 1/K) * std_ddof1.
        half = t_half_width(level, k - 1) * math.sqrt((k + 1) / k) * math.sqrt(k / (k - 1))
        t_cov = float(np.mean(ratio <= half))
    return CoverageResult(
        level=level,
        coverage=float(inside.mean()),
        per_dim={n: float(v) for n, v in zip(names, inside.mean(axis=0), strict=True)},
        levels=levels,
        curve=curve,
        n=int(mu.shape[0]),
        n_members=n_members,
        reference=reference,
        t_coverage=t_cov,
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
    n_members: int | None = None,
) -> str:
    """Plain-text summary: coverage at 50/90%, per-dim coverage, NLL, Spearman, binned table.

    With `n_members` (K; `std` = population std over members) the Gaussian coverages are shown
    next to what a perfectly calibrated K-member ensemble would give, plus the coverage of the
    t predictive interval (calibrated = level)."""
    c50 = interval_coverage(mean, std, target, mask, level=0.5, n_members=n_members)
    c90 = interval_coverage(mean, std, target, mask, level=0.9, n_members=n_members)
    nll = ensemble_nll(mean, std, target, mask, min_std=min_std)
    ed = error_disagreement_correlation(mean, std, target, mask)
    dims = "  ".join(f"{k} {v:.3f}" for k, v in c90.per_dim.items())
    if c50.reference is None or c90.reference is None:
        cov = [
            f"coverage@0.50 {c50.coverage:.3f}  coverage@0.90 {c90.coverage:.3f}"
            " (calibrated infinite ensemble = level)"
        ]
    else:
        cov = [
            f"Gaussian mean+-z*std: coverage@0.50 {c50.coverage:.3f}  coverage@0.90 "
            f"{c90.coverage:.3f} (perfectly calibrated K={n_members}: {c50.reference:.3f} / "
            f"{c90.reference:.3f})",
            f"t predictive mean+-t*sqrt(1+1/K)*std_ddof1: coverage@0.50 {c50.t_coverage:.3f}  "
            f"coverage@0.90 {c90.t_coverage:.3f} (calibrated = level)",
        ]
    lines = [
        f"calibration over {c90.n} real object-steps",
        *cov,
        f"Gaussian coverage@0.90 per dim: {dims}",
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


LOGMASS_GROUPS: tuple[str, ...] = ("pushed", "unpushed")
LOGMASS_SUM_KEYS: tuple[str, ...] = (
    "n",
    "in50",
    "in90",
    "s",
    "s_alea",
    "s_epi",
    "e2",
    "abs_e",
    "nll",
)


def logmass_interval_sums(
    mean: np.ndarray,
    var: np.ndarray,
    true_logm: np.ndarray,
    mask: np.ndarray,
    pushed: np.ndarray,
) -> dict[str, float]:
    """Sums, per group g in {pushed, unpushed}, scoring an ensemble of learned log-mass
    Gaussians (member means `mean` [K, O] and variances `var` [K, O]) against the true log-mass
    `true_logm` [O] (evaluation only) over real objects (`mask` [O]); `pushed` [O] bool splits
    the groups. Keys `<key>_<g>` for key in `LOGMASS_SUM_KEYS`:

    n; in50 / in90: |e| <= z * s for the central 50% / 90% Gaussian interval, e = true - mu,
    mu = mean_k mean, V = mean_k var + var_k mean (moment-matched mixture), s = sqrt(V);
    s; s_alea = sqrt(mean_k var) (the heads' own part); s_epi = std_k mean (member spread);
    e2; abs_e; nll = 0.5 log(2 pi V) + e^2 / (2 V).

    Sums rather than means so units (scenes, rounds) pool exactly; divide by n to read them.
    Calibrated: in50/n ~ 0.5, in90/n ~ 0.9, sqrt(e2/n) ~ s/n.
    """
    mean = np.asarray(mean, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    p = np.asarray(pushed, dtype=bool)
    if mean.shape != var.shape or mean.ndim != 2 or mean.shape[1] != m.size:
        raise ValueError(f"mean/var must be [K, {m.size}], got {mean.shape} {var.shape}")
    mu = mean.mean(axis=0)
    v_alea = var.mean(axis=0)
    v_epi = mean.var(axis=0)
    v_tot = v_alea + v_epi
    e = np.asarray(true_logm, dtype=np.float64) - mu
    out: dict[str, float] = {}
    z50, z90 = _gaussian_z(0.5), _gaussian_z(0.9)
    for g, sel in (("pushed", m & p), ("unpushed", m & ~p)):
        if not sel.any():
            for key in LOGMASS_SUM_KEYS:
                out[f"{key}_{g}"] = 0.0
            continue
        vv, ee = v_tot[sel], e[sel]
        s = np.sqrt(vv)
        out[f"n_{g}"] = float(sel.sum())
        out[f"in50_{g}"] = float((np.abs(ee) <= z50 * s).sum())
        out[f"in90_{g}"] = float((np.abs(ee) <= z90 * s).sum())
        out[f"s_{g}"] = float(s.sum())
        out[f"s_alea_{g}"] = float(np.sqrt(v_alea[sel]).sum())
        out[f"s_epi_{g}"] = float(np.sqrt(v_epi[sel]).sum())
        out[f"e2_{g}"] = float((ee**2).sum())
        out[f"abs_e_{g}"] = float(np.abs(ee).sum())
        out[f"nll_{g}"] = float((0.5 * np.log(2.0 * np.pi * vv) + ee**2 / (2.0 * vv)).sum())
    return out
