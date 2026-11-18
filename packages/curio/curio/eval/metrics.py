"""Masked evaluation metrics shared by every baseline and model.

Every metric takes an object mask [B, MAX_OBJ]; padded slots never count, whatever values they
hold. Metrics work on states (x, y, vx, vy) only, so they apply identically to ground truth and
to any predictor's output without access to the physics engine.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from curio.env.scene import FRAME_DT, GRAVITY

CONTACT_THRESHOLD: float = 20.0
"""Default |dv - g*dt| (px/s per frame) above which a frame counts as "in contact".

Chosen empirically: on 200 train scenes (seeds 1000..1199, default actions, 100 frames),
detector onsets on true trajectories vs the engine's `contacts` flags, `contact_event_f1` with
tolerance 2. F1 by threshold: 2 -> 0.896, 10 -> 0.869, 15 -> 0.772, 20 -> 0.890, 30 -> 0.872,
50 -> 0.838, 100 -> 0.755. The dip at 15 is |g| * FRAME_DT = 15 px/s: a body resting on a
surface has exactly that residual, so a threshold near it flickers on and off. 20 sits clearly
above it (support/sliding is not "contact"; impacts are) and is far above float32 rounding and
small model noise, whereas 2 scores marginally higher but would turn any model's few-px/s
velocity noise into spurious events. Identical agreement on float32-stored trajectories.
"""


def _check_mask(mask: np.ndarray, batch: int, n_obj: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if m.shape != (batch, n_obj):
        raise ValueError(f"mask must be [{batch},{n_obj}], got {m.shape}")
    return m


def one_step_errors(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Masked one-step errors on [B, MAX_OBJ, 4] states (or deltas; the error is the same).

    MAE = mean |error| over the individual coordinates; RMSE = sqrt(mean squared coordinate
    error). Both are averaged over real objects only. Returns NaN if the mask is empty.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    m = _check_mask(mask, pred.shape[0], pred.shape[1])
    err = (pred - target)[m]  # [n_real, 4]; padded garbage never enters the arithmetic
    out: dict[str, float] = {}
    for key, cols in (("pos", slice(0, 2)), ("vel", slice(2, 4))):
        e = err[:, cols]
        if e.size == 0:
            out[f"{key}_mae"] = out[f"{key}_rmse"] = float("nan")
            continue
        out[f"{key}_mae"] = float(np.mean(np.abs(e)))
        out[f"{key}_rmse"] = float(np.sqrt(np.mean(e**2)))
    return out


def rollout_position_error(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    horizons: Sequence[int] = (1, 5, 10, 50),
) -> dict[int, float]:
    """Mean Euclidean position error exactly h steps ahead (index h-1), per horizon.

    `pred`/`target` are [B, S, MAX_OBJ, >=2] rollouts whose step 0 is one frame after the last
    observed frame. Raises if S is shorter than the largest horizon, so a table never silently
    reports a shorter horizon than its header claims.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    m = _check_mask(mask, pred.shape[0], pred.shape[2])
    if pred.shape[1] < max(horizons):
        raise ValueError(f"rollout has {pred.shape[1]} steps < max horizon {max(horizons)}")
    out: dict[int, float] = {}
    for h in horizons:
        if h < 1:
            raise ValueError(f"horizons must be >= 1, got {h}")
        dist = np.linalg.norm(pred[:, h - 1, :, :2] - target[:, h - 1, :, :2], axis=-1)
        out[h] = float(np.mean(dist[m])) if m.any() else float("nan")
    return out


def detect_contact_events(
    states: np.ndarray,
    mask: np.ndarray,
    gravity: tuple[float, float] = GRAVITY,
    frame_dt: float = FRAME_DT,
    threshold: float = CONTACT_THRESHOLD,
) -> np.ndarray:
    """Contact ONSETS [B, T, MAX_OBJ] derived from a trajectory of states [B, T, MAX_OBJ, 4].

    A frame t >= 1 is "in contact" when the velocity change is not explained by gravity alone:
    |v[t] - v[t-1] - g * frame_dt| > threshold. Only rising edges are kept, so landing and then
    resting/sliding is ONE event, not one per frame. WHY trajectory-derived rather than engine
    flags: it applies identically to ground truth and to any model's predicted trajectory, with
    no engine access, so contact F1 compares like with like. Frame 0 is never an event.

    Measured agreement with engine `contacts` flags (200 train scenes, default actions,
    tolerance 2 frames, threshold 20): precision 0.932, recall 0.852, F1 0.890; against the
    rising edges of the engine flags F1 is 0.928 (P 0.929, R 0.928). Good, not perfect, for
    structural reasons:
    - The engine flags every collision *begin*. A box rocking or a ball micro-bouncing at rest
      re-begins contact many times while the trajectory shows continuous support (one onset).
    - A grazing contact or a light touch between objects changes velocity by less than the
      threshold and is missed; conversely, sustained support that briefly lifts (bounce decays)
      creates a new onset the engine may not flag at the same frame.
    - Contacts between objects that only change spin (not linear velocity) are invisible here.
    """
    s = np.asarray(states, dtype=np.float64)
    m = _check_mask(mask, s.shape[0], s.shape[2])
    g = np.asarray(gravity, dtype=np.float64) * frame_dt
    in_contact = np.zeros(s.shape[:3], dtype=bool)
    if s.shape[1] >= 2:
        resid = s[:, 1:, :, 2:4] - s[:, :-1, :, 2:4] - g
        in_contact[:, 1:] = np.linalg.norm(resid, axis=-1) > threshold
    onsets = in_contact.copy()
    onsets[:, 1:] &= ~in_contact[:, :-1]
    return onsets & m[:, None, :]


def _match_count(pred_t: np.ndarray, true_t: np.ndarray, tolerance: int) -> int:
    """One-to-one greedy matching in time order; for intervals of equal width on a line this
    earliest-feasible greedy is optimal, so it gives the maximum number of matches."""
    used = np.zeros(len(true_t), dtype=bool)
    tp = 0
    for p in pred_t:
        for j, t in enumerate(true_t):
            if not used[j] and abs(int(p) - int(t)) <= tolerance:
                used[j] = True
                tp += 1
                break
    return tp


def contact_event_f1(
    pred_events: np.ndarray,
    true_events: np.ndarray,
    mask: np.ndarray,
    tolerance: int = 2,
) -> dict[str, float]:
    """Event-level precision/recall/F1 for [B, T, MAX_OBJ] boolean event maps.

    Per object, predicted events are matched one-to-one to true events within +-`tolerance`
    frames (greedy in time order); TP/FP/FN are summed over the whole batch (micro-average) so
    objects with many events weigh more than quiet ones.

    Edge cases: no events in either -> precision = recall = f1 = 1.0 (nothing to find, nothing
    hallucinated). Events in only one of them -> all three 0.0. Otherwise the standard
    definitions, with f1 = 0.0 when precision + recall = 0.
    """
    pe = np.asarray(pred_events, dtype=bool)
    te = np.asarray(true_events, dtype=bool)
    m = _check_mask(mask, pe.shape[0], pe.shape[2])
    tp = n_pred = n_true = 0
    for b, i in zip(*np.nonzero(m), strict=True):
        p_t = np.flatnonzero(pe[b, :, i])
        t_t = np.flatnonzero(te[b, :, i])
        n_pred += len(p_t)
        n_true += len(t_t)
        tp += _match_count(p_t, t_t, tolerance)
    if n_pred == 0 and n_true == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if n_pred == 0 or n_true == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    precision = tp / n_pred
    recall = tp / n_true
    f1 = 0.0 if tp == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}
