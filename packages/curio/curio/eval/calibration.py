"""STUB (Milestone 5): is the ensemble's uncertainty trustworthy?

WHY: the disagreement and information-gain strategies spend the experiment budget according to
the ensemble's std. If that std is not calibrated (too small where the model is wrong, or
unrelated to error), the strategies are steering by a broken compass, and a "win" for active
selection could be luck. These three checks are reported alongside every active-loop result.

All functions take `mean`, `std`, `target` of shape [B, ..., MAX_OBJ, 4] (any number of middle
axes, e.g. rollout steps) and `mask` [B, MAX_OBJ]; padded slots never count.
"""

from __future__ import annotations

import numpy as np


def interval_coverage(
    mean: np.ndarray,
    std: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    level: float = 0.9,
) -> float:
    """Fraction of real coordinates whose target lies in the central `level` Gaussian interval.

    A calibrated ensemble gives ~`level` (0.9 -> mean +- 1.645 std). Lower means over-confident.

    TODO(Milestone 5): z = Phi^-1((1 + level) / 2); count |target - mean| <= z * std over real
    objects; report per feature group (position, velocity) as well.
    """
    raise NotImplementedError("interval_coverage is Milestone 5")


def ensemble_nll(
    mean: np.ndarray,
    std: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    min_std: float = 1e-6,
) -> float:
    """Mean Gaussian negative log-likelihood of the targets under N(mean, std^2).

    Rewards both accuracy and honest uncertainty in one number; lower is better.

    TODO(Milestone 5): std floored at `min_std` (a K-member ensemble can agree exactly);
    0.5 * log(2 pi s^2) + (y - mu)^2 / (2 s^2), averaged over real coordinates.
    """
    raise NotImplementedError("ensemble_nll is Milestone 5")


def error_disagreement_correlation(
    mean: np.ndarray,
    std: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Spearman rank correlation, over real objects, between actual error and predicted std.

    The property the strategies actually rely on: where the ensemble disagrees more, is the
    model really more wrong? Rank correlation, because only the ordering matters for selection.

    TODO(Milestone 5): per real object, error = position error norm, uncertainty = position std
    norm; Spearman over all of them (NaN if fewer than 2 objects).
    """
    raise NotImplementedError("error_disagreement_correlation is Milestone 5")
