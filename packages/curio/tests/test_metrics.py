"""Metrics on hand-built arrays whose correct values can be checked by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest

from curio.env import FRAME_DT, MAX_OBJ
from curio.eval.metrics import (
    contact_event_f1,
    detect_contact_events,
    one_step_errors,
    rollout_position_error,
)

G_STEP = 900.0 * FRAME_DT  # 15 px/s of downward velocity gained per frame in free fall
GARBAGE = 1e9


def _mask(*real: int, batch: int = 1) -> np.ndarray:
    m = np.zeros((batch, MAX_OBJ), dtype=bool)
    m[:, list(real)] = True
    return m


def test_one_step_known_values_and_masking() -> None:
    pred = np.full((1, MAX_OBJ, 4), GARBAGE)  # padded slots hold huge garbage
    target = np.zeros((1, MAX_OBJ, 4))
    pred[0, 0] = (1.0, -3.0, 2.0, 0.0)
    pred[0, 1] = (0.0, 0.0, 0.0, 4.0)
    out = one_step_errors(pred, target, _mask(0, 1))
    # position errors 1, 3, 0, 0; velocity errors 2, 0, 0, 4
    assert out["pos_mae"] == pytest.approx(1.0)
    assert out["pos_rmse"] == pytest.approx(math.sqrt(10.0 / 4.0))
    assert out["vel_mae"] == pytest.approx(1.5)
    assert out["vel_rmse"] == pytest.approx(math.sqrt(20.0 / 4.0))


def test_one_step_identical_is_zero() -> None:
    x = np.random.default_rng(0).normal(size=(3, MAX_OBJ, 4))
    out = one_step_errors(x, x.copy(), _mask(0, 1, 2, batch=3))
    assert all(v == 0.0 for v in out.values())


def test_rollout_horizons_index_the_right_step() -> None:
    s = 50
    target = np.zeros((1, s, MAX_OBJ, 4))
    pred = np.full((1, s, MAX_OBJ, 4), GARBAGE)
    k = np.arange(1, s + 1, dtype=float)
    pred[0, :, 0, 0] = 3.0 * k  # a 3-4-5 triangle: error at step h is exactly 5h
    pred[0, :, 0, 1] = 4.0 * k
    out = rollout_position_error(pred, target, _mask(0))
    assert out == {1: 5.0, 5: 25.0, 10: 50.0, 50: 250.0}
    assert rollout_position_error(pred, target, _mask(0), horizons=(2,)) == {2: 10.0}
    with pytest.raises(ValueError):
        rollout_position_error(pred[:, :10], target[:, :10], _mask(0))


def _falling(n: int, vy0: float = 0.0) -> np.ndarray:
    """vy of an object in free fall for n frames (only velocities matter to the detector)."""
    return vy0 - G_STEP * np.arange(n)


def _states(vy: np.ndarray, vx: float = 30.0) -> np.ndarray:
    s = np.zeros((1, len(vy), MAX_OBJ, 4))
    s[0, :, 0, 2] = vx
    s[0, :, 0, 3] = vy
    s[0, :, 1:, :] = np.random.default_rng(1).normal(scale=GARBAGE, size=(len(vy), 5, 4))
    return s


def test_free_fall_has_no_events() -> None:
    ev = detect_contact_events(_states(_falling(30, vy0=200.0)), _mask(0))
    assert not ev.any()


def test_bounce_is_exactly_one_event_at_the_right_frame() -> None:
    before = _falling(10)  # frames 0..9
    after = _falling(20, vy0=-0.8 * (before[-1] - G_STEP))  # velocity flips at frame 10
    ev = detect_contact_events(_states(np.concatenate([before, after])), _mask(0))
    assert ev.shape == (1, 30, MAX_OBJ)
    assert np.flatnonzero(ev[0, :, 0]).tolist() == [10]
    assert not ev[0, :, 1:].any()  # masked garbage never produces events


def test_landing_then_resting_is_one_onset() -> None:
    vy = np.concatenate([_falling(10), np.zeros(20)])  # lands at frame 10, then rests
    for threshold in (5.0, 20.0):  # below and above the 15 px/s resting residual
        ev = detect_contact_events(_states(vy, vx=0.0), _mask(0), threshold=threshold)
        assert np.flatnonzero(ev[0, :, 0]).tolist() == [10], threshold


def _events(t: int, frames_by_obj: dict[int, list[int]]) -> np.ndarray:
    e = np.zeros((1, t, MAX_OBJ), dtype=bool)
    for obj, frames in frames_by_obj.items():
        e[0, frames, obj] = True
    return e


def test_f1_tolerance_boundary() -> None:
    true = _events(20, {0: [5]})
    assert contact_event_f1(_events(20, {0: [7]}), true, _mask(0))["f1"] == 1.0
    assert contact_event_f1(_events(20, {0: [3]}), true, _mask(0))["f1"] == 1.0
    assert contact_event_f1(_events(20, {0: [8]}), true, _mask(0))["f1"] == 0.0


def test_f1_extra_false_positive() -> None:
    out = contact_event_f1(_events(20, {0: [5, 15]}), _events(20, {0: [5]}), _mask(0))
    assert out["precision"] == 0.5
    assert out["recall"] == 1.0
    assert out["f1"] == pytest.approx(2.0 / 3.0)


def test_f1_matching_is_one_to_one() -> None:
    out = contact_event_f1(_events(20, {0: [4, 6]}), _events(20, {0: [5]}), _mask(0))
    assert (out["precision"], out["recall"]) == (0.5, 1.0)  # 1 TP + 1 FP, not 2 TP


def test_f1_matches_per_object_and_micro_averages() -> None:
    pred = _events(20, {0: [3], 1: [10]})
    true = _events(20, {0: [3], 1: [3, 10], 2: [7]})
    # object 2 is padded: its event must not count as a miss
    out = contact_event_f1(pred, true, _mask(0, 1))
    assert (out["precision"], out["recall"]) == (1.0, 2.0 / 3.0)
    # an event in another object's slot at the same frame is not a match
    out = contact_event_f1(_events(20, {1: [5]}), _events(20, {0: [5]}), _mask(0, 1))
    assert out == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_f1_empty_conventions() -> None:
    none = _events(20, {})
    some = _events(20, {0: [5]})
    assert contact_event_f1(none, none, _mask(0)) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert contact_event_f1(some, none, _mask(0)) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert contact_event_f1(none, some, _mask(0)) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    # events only in padded slots are as good as no events
    assert contact_event_f1(some, some, _mask(1))["f1"] == 1.0
