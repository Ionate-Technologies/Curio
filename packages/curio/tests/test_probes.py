"""Linear probe z -> hidden properties on synthetic latents with known structure."""

from __future__ import annotations

import numpy as np
import pytest

from curio.env.scene import MAX_OBJ
from curio.eval.probes import (
    MASS_R2_TARGET,
    PROBE_TARGETS,
    ProbeResult,
    fit_linear_probe,
    probe_report,
)


def _scenes(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Hidden [n, MAX_OBJ, 3] in plausible ranges, and a mask with 2..MAX_OBJ real objects."""
    rng = np.random.default_rng(seed)
    hidden = np.stack(
        [
            rng.uniform(0.5, 5.0, (n, MAX_OBJ)),
            rng.uniform(0.1, 0.9, (n, MAX_OBJ)),
            rng.uniform(0.1, 0.9, (n, MAX_OBJ)),
        ],
        axis=-1,
    )
    n_obj = rng.integers(2, MAX_OBJ + 1, n)
    mask = np.arange(MAX_OBJ)[None] < n_obj[:, None]
    return hidden, mask


def _linear_z(hidden: np.ndarray, seed: int, noise: float = 0.0) -> np.ndarray:
    """z (D=8) = a fixed random linear mix of (mass, log mass, friction, elasticity) + noise."""
    rng = np.random.default_rng(seed)
    feats = np.stack([hidden[..., 0], np.log(hidden[..., 0]), hidden[..., 1], hidden[..., 2]], -1)
    mix = np.random.default_rng(123).normal(size=(4, 8))
    return feats @ mix + noise * rng.normal(size=(*hidden.shape[:2], 8))


def _fit(z_tr, h_tr, m_tr, z_te, h_te, m_te, **kw) -> ProbeResult:  # noqa: ANN001
    return fit_linear_probe(z_tr, h_tr, m_tr, z_te, h_te, m_te, n_bootstrap=300, **kw)


def test_linear_encoding_is_recovered() -> None:
    h_tr, m_tr = _scenes(300, 0)
    h_te, m_te = _scenes(100, 1)
    res = _fit(_linear_z(h_tr, 2, 0.01), h_tr, m_tr, _linear_z(h_te, 3, 0.01), h_te, m_te)
    for t in PROBE_TARGETS:
        assert res.r2[t] > 0.99, (t, res.r2)
        # Control is noisier here: 8 near-collinear dims (rank 4 + tiny noise) let a shuffled
        # fit chase noise directions. Still nowhere near the real probe.
        assert abs(res.r2_shuffled[t]) < 0.15, (t, res.r2_shuffled)
        lo, hi = res.ci95[t]
        assert lo <= res.r2[t] <= hi and lo > 0.9
    assert res.passes_gate() and res.clearly_above_zero()
    assert res.n_train == int(m_tr.sum()) and res.n_test == int(m_te.sum())
    assert res.n_test_scenes == 100
    np.testing.assert_allclose(
        res.predict(_linear_z(h_te, 3, 0.01)[m_te])[:, 0], h_te[m_te][:, 0], atol=0.2
    )
    assert "PASS" in probe_report(res)


def test_random_z_scores_zero_and_fails_gate() -> None:
    h_tr, m_tr = _scenes(300, 0)
    h_te, m_te = _scenes(100, 1)
    rng = np.random.default_rng(9)
    res = _fit(
        rng.normal(size=(300, MAX_OBJ, 8)),
        h_tr,
        m_tr,
        rng.normal(size=(100, MAX_OBJ, 8)),
        h_te,
        m_te,
    )
    for t in PROBE_TARGETS:
        assert abs(res.r2[t]) < 0.05, (t, res.r2)
        assert abs(res.r2_shuffled[t]) < 0.05, (t, res.r2_shuffled)
        lo, hi = res.ci95[t]
        assert lo < 0.0 < hi, (t, res.ci95[t])  # CI covers zero
        assert res.r2_train[t] > res.r2[t]  # in-sample is optimistic, hence not the headline
    assert not res.passes_gate() and not res.clearly_above_zero()
    assert res.r2["mass"] < MASS_R2_TARGET
    assert "FAIL" in probe_report(res)


def test_nonlinear_only_encoding_is_invisible_to_a_linear_probe() -> None:
    """Documents the probe's scope: z = (friction - 0.5)^2 holds friction's information up to
    sign, but no linear map can read it, so the probe reports ~0. A low probe R^2 therefore means
    "not linearly available", not "absent"."""
    h_tr, m_tr = _scenes(400, 0)
    h_te, m_te = _scenes(200, 1)
    z_tr = ((h_tr[..., 1:2] - 0.5) ** 2) * np.ones((1, 1, 4))
    z_te = ((h_te[..., 1:2] - 0.5) ** 2) * np.ones((1, 1, 4))
    res = _fit(z_tr, h_tr, m_tr, z_te, h_te, m_te)
    assert abs(res.r2["friction"]) < 0.05


def test_masked_slots_are_ignored_even_if_garbage() -> None:
    h_tr, m_tr = _scenes(200, 0)
    h_te, m_te = _scenes(80, 1)
    z_tr, z_te = _linear_z(h_tr, 2, 0.1), _linear_z(h_te, 3, 0.1)
    clean = _fit(z_tr, h_tr, m_tr, z_te, h_te, m_te)
    z_tr2, z_te2, h_tr2, h_te2 = z_tr.copy(), z_te.copy(), h_tr.copy(), h_te.copy()
    z_tr2[~m_tr], z_te2[~m_te] = np.nan, 1e9
    h_tr2[~m_tr], h_te2[~m_te] = -7.0, np.nan
    dirty = _fit(z_tr2, h_tr2, m_tr, z_te2, h_te2, m_te)
    assert dirty.r2 == clean.r2 and dirty.ci95 == clean.ci95
    np.testing.assert_array_equal(dirty.weights, clean.weights)


def test_deterministic_and_seeded() -> None:
    h_tr, m_tr = _scenes(150, 0)
    h_te, m_te = _scenes(60, 1)
    args = (_linear_z(h_tr, 2, 1.0), h_tr, m_tr, _linear_z(h_te, 3, 1.0), h_te, m_te)
    a, b = _fit(*args, seed=4), _fit(*args, seed=4)
    assert a.r2 == b.r2 and a.ci95 == b.ci95 and a.r2_shuffled == b.r2_shuffled
    c = _fit(*args, seed=5)
    assert c.r2 == a.r2 and c.ci95 != a.ci95  # only the resampling depends on the seed


def test_group_breakdown_and_validation() -> None:
    h_tr, m_tr = _scenes(200, 0)
    h_te, m_te = _scenes(80, 1)
    groups = np.tile(np.array([0, 1, 0, 1, 0, 1]), (80, 1))
    res = _fit(
        _linear_z(h_tr, 2, 0.01),
        h_tr,
        m_tr,
        _linear_z(h_te, 3, 0.01),
        h_te,
        m_te,
        groups_test=groups,
        group_names={0: "circle", 1: "box"},
    )
    assert set(res.r2_by_group) == {"circle", "box"}
    assert sum(g["n"] for g in res.r2_by_group.values()) == res.n_test
    assert res.r2_by_group["box"]["mass"] > 0.99
    assert "group circle" in probe_report(res)
    with pytest.raises(ValueError):
        _fit(
            np.zeros((3, MAX_OBJ, 4)),
            h_tr[:3],
            m_tr[:3],
            np.zeros((3, MAX_OBJ, 5)),
            h_te[:3],
            m_te[:3],
        )
    with pytest.raises(ValueError):
        _fit(
            np.zeros((3, MAX_OBJ, 4)),
            h_tr[:3],
            m_tr[:3, :5],
            np.zeros((3, MAX_OBJ, 4)),
            h_te[:3],
            m_te[:3],
        )
