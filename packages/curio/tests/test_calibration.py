"""Ensemble calibration diagnostics on synthetic Gaussian data with known calibration."""

from __future__ import annotations

import numpy as np
import pytest

from curio.env.scene import MAX_OBJ
from curio.eval.calibration import (
    RELIABILITY_LEVELS,
    calibration_report,
    ensemble_nll,
    error_disagreement_correlation,
    interval_coverage,
    rankdata,
    spearman,
)

B, S = 400, 5  # scenes, rollout steps (a middle axis)


def _gaussian(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Targets drawn exactly from N(mean, std^2): a perfectly calibrated ensemble."""
    rng = np.random.default_rng(seed)
    mean = rng.normal(0, 50, (B, S, MAX_OBJ, 4))
    std = rng.uniform(0.5, 20.0, (B, S, MAX_OBJ, 4))
    target = mean + std * rng.normal(size=mean.shape)
    mask = np.arange(MAX_OBJ)[None] < rng.integers(1, MAX_OBJ + 1, B)[:, None]
    return mean, std, target, mask


def test_calibrated_coverage_matches_level() -> None:
    mean, std, target, mask = _gaussian()
    for level in (0.5, 0.9):
        cov = interval_coverage(mean, std, target, mask, level=level)
        assert abs(cov.coverage - level) < 0.01
        assert all(abs(v - level) < 0.02 for v in cov.per_dim.values())
        assert set(cov.per_dim) == {"x", "y", "vx", "vy"}
    np.testing.assert_allclose(cov.levels, RELIABILITY_LEVELS)
    assert cov.levels[0] == 0.1 and cov.levels[-1] == 0.95
    np.testing.assert_allclose(cov.curve, cov.levels, atol=0.015)
    assert cov.n == int(mask.sum()) * S


def test_overconfident_ensemble_under_covers() -> None:
    mean, std, target, mask = _gaussian()
    cov = interval_coverage(mean, std / 2, target, mask, level=0.9)
    assert abs(cov.coverage - 0.59) < 0.02  # P(|N(0,1)| <= 1.645 / 2) = 0.590
    assert np.all(cov.curve < cov.levels)
    calibrated = ensemble_nll(mean, std, target, mask)
    assert ensemble_nll(mean, std / 2, target, mask) > calibrated
    assert ensemble_nll(mean, std * 2, target, mask) > calibrated


def test_nll_value_and_floor() -> None:
    mean = np.zeros((1, 1, MAX_OBJ, 4))
    mask = np.ones((1, MAX_OBJ), dtype=bool)
    nll = ensemble_nll(mean, np.ones_like(mean), mean, mask)
    assert nll == pytest.approx(0.5 * np.log(2 * np.pi))
    # Members agreeing exactly (std 0) give a finite NLL thanks to the floor.
    assert np.isfinite(ensemble_nll(mean, np.zeros_like(mean), mean + 1.0, mask))
    with pytest.raises(ValueError):
        ensemble_nll(mean, mean, mean, mask, min_std=0.0)


def test_masked_entries_ignored() -> None:
    mean, std, target, mask = _gaussian(1)
    ref_cov = interval_coverage(mean, std, target, mask).coverage
    ref_nll = ensemble_nll(mean, std, target, mask)
    ref_rho = error_disagreement_correlation(mean, std, target, mask).spearman
    pad = ~mask[:, None, :, None] & np.ones_like(mean, dtype=bool)
    mean2, std2, target2 = mean.copy(), std.copy(), target.copy()
    mean2[pad], std2[pad], target2[pad] = np.nan, 0.0, 1e9
    assert interval_coverage(mean2, std2, target2, mask).coverage == ref_cov
    assert ensemble_nll(mean2, std2, target2, mask) == ref_nll
    assert error_disagreement_correlation(mean2, std2, target2, mask).spearman == ref_rho


def test_correlation_high_when_error_tracks_std_and_zero_when_independent() -> None:
    rng = np.random.default_rng(3)
    mean = np.zeros((B, S, MAX_OBJ, 4))
    std = rng.uniform(0.1, 10.0, mean.shape)
    std[..., 1] = std[..., 0]
    mask = np.ones((B, MAX_OBJ), dtype=bool)
    # Error exactly proportional to the std: perfect ordering.
    target = 3.0 * std
    ed = error_disagreement_correlation(mean, std, target, mask)
    assert ed.spearman == pytest.approx(1.0)
    errs = [b["mean_error"] for b in ed.bins]
    assert errs == sorted(errs) and sum(b["count"] for b in ed.bins) == ed.n == B * S * MAX_OBJ
    # Error independent of the std: no ordering.
    target = rng.normal(0, 5.0, mean.shape)
    assert abs(error_disagreement_correlation(mean, std, target, mask).spearman) < 0.03
    # Calibrated Gaussian: positive but imperfect (noise blurs the ordering).
    rho = error_disagreement_correlation(mean, std, std * rng.normal(size=mean.shape), mask)
    assert 0.3 < rho.spearman < 0.9


def test_rankdata_and_spearman_ties() -> None:
    np.testing.assert_array_equal(rankdata(np.array([10.0, 20.0, 20.0, 5.0])), [2, 3.5, 3.5, 1])
    assert np.isnan(spearman(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0])))
    assert spearman(np.array([1.0, 2.0, 2.0, 4.0]), np.array([1.0, 3.0, 3.0, 9.0])) == 1.0
    assert spearman(np.arange(5.0), -np.arange(5.0)) == pytest.approx(-1.0)
    assert np.isnan(spearman(np.array([1.0]), np.array([2.0])))


def test_report_and_validation() -> None:
    mean, std, target, mask = _gaussian(2)
    text = calibration_report(mean, std, target, mask)
    assert "coverage@0.90" in text and "Spearman" in text and "NLL" in text
    with pytest.raises(ValueError):
        interval_coverage(mean, std, target, mask, level=1.0)
    with pytest.raises(ValueError):
        interval_coverage(mean, std, target, mask[:, :3])
    with pytest.raises(ValueError):
        interval_coverage(mean, std[..., :2], target, mask)
