"""Score any `TrajectoryPredictor` on a dataset split with one fixed protocol.

Every baseline and every later model (MLP, graph model, fitted engine) goes through
`evaluate_predictor` unchanged, so their numbers are comparable by construction: same start
frames, same horizons, same contact detector, same aggregation.

Protocol (all start frames are module constants so every model sees identical inputs):
- One-step error at every 10th frame (`ONE_STEP_STARTS` = 0, 10, ..., 90). A single start frame
  would only measure one phase of motion; early frames are mostly post-impulse flight, middle
  frames contain most impacts, late frames are mostly resting/sliding. Spreading starts across
  the trajectory weighs all three phases, and every (experiment, start, object) counts equally.
- Rollout position error after h steps from `ROLLOUT_STARTS` = 0, 25, 49 (each leaves room for
  50 steps in T = 100 frames: 49 + 50 = 99 is the last frame). Rollouts from several starts
  measure compounding error both from the energetic beginning and from mid-trajectory states.
- Contact events from the full rollout from frame 0: the true frame 0 followed by 99 predicted
  frames, run through `detect_contact_events` exactly like the true trajectory, then matched
  within +-`CONTACT_TOLERANCE` frames. Prediction and truth go through the same detector, so a
  model is not penalised for detector quirks it shares with the ground truth.

Aggregation: predictions for the whole split are concatenated and each metric is computed once
on the full arrays. Averaging per-batch RMSE or F1 would weight small last batches wrongly (and
RMSE/F1 are not linear), so this is the only aggregation that is batch-size invariant.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from curio.data.reader import iter_batches
from curio.eval.metrics import (
    contact_event_f1,
    detect_contact_events,
    one_step_errors,
    rollout_position_error,
)
from curio.models.baselines import STATE_DIM, TrajectoryPredictor

ONE_STEP_STARTS: tuple[int, ...] = tuple(range(0, 100, 10))
"""Start frames for one-step error: 0, 10, ..., 90 (flight, contact and resting phases)."""
ROLLOUT_STARTS: tuple[int, ...] = (0, 25, 49)
"""Rollout start frames; 49 is the latest start that still has 50 future frames in T = 100."""
HORIZONS: tuple[int, ...] = (1, 5, 10, 50)
CONTACT_TOLERANCE: int = 2
"""Frames of slack when matching predicted to true contact onsets."""
DEFAULT_BATCH_SIZE: int = 64

PENDING: dict[str, str] = {"fitted_engine": "not implemented (Milestone 2)"}
"""Predictors known to be stubs, with the note shown in their table row instead of numbers."""

ERROR_KEYS: tuple[str, ...] = ("pos_mae", "pos_rmse", "vel_mae", "vel_rmse")
COLUMNS: tuple[tuple[str, str], ...] = (
    ("pos_mae", "pos MAE"),
    ("pos_rmse", "pos RMSE"),
    ("vel_mae", "vel MAE"),
    ("vel_rmse", "vel RMSE"),
    ("rollout@1", "roll@1"),
    ("rollout@5", "roll@5"),
    ("rollout@10", "roll@10"),
    ("rollout@50", "roll@50"),
    ("contact_f1", "contact F1"),
)
"""(result key, table header) in display order."""


def _states(obs: np.ndarray) -> np.ndarray:
    return np.asarray(obs[..., :STATE_DIM], dtype=np.float64)


LABEL_KEYS: frozenset[str] = frozenset(
    {"hidden", "contacts", "scene_seed", "preset", "split", "base_seed"}
)
"""Batch entries withheld from ordinary predictors. `hidden` is the label itself, `contacts` is
engine ground truth, and the seed/preset entries can regenerate the hidden values. Stripping
them here means a learned model cannot read the answers by accident and still score well: only
a predictor that declares `privileged = True` (the oracle) receives them."""


def evaluate_predictor(
    predictor: TrajectoryPredictor,
    data: Mapping[str, Any],
    *,
    one_step_starts: Sequence[int] = ONE_STEP_STARTS,
    rollout_starts: Sequence[int] = ROLLOUT_STARTS,
    horizons: Sequence[int] = HORIZONS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, float]:
    """Metrics of `predictor` on a loaded split (`curio.data.reader.load_split` output).

    Returns `pos_mae`, `pos_rmse` (px), `vel_mae`, `vel_rmse` (px/s) of one-step predictions,
    `rollout@h` (mean Euclidean position error in px h steps after each rollout start), and
    `contact_precision`, `contact_recall`, `contact_f1`.

    The full 99-step rollout from frame 0 is requested once and reused for the start-0 rollout
    (its first steps are exactly a shorter rollout from frame 0), which saves one call per batch.
    Raises `NotImplementedError` if the predictor does (e.g. a Milestone-2 stub).
    """
    obs = data["obs"]
    n, t_len = obs.shape[0], obs.shape[1]
    full_steps = t_len - 1
    max_h = max(horizons)
    if any(s < 0 or s + 1 > full_steps for s in one_step_starts):
        raise ValueError(f"one-step starts {one_step_starts} must lie in [0, {full_steps - 1}]")
    if any(s < 0 or s + max_h > full_steps for s in rollout_starts):
        raise ValueError(f"rollout starts {rollout_starts} need {max_h} future frames in T={t_len}")

    one_pred: list[np.ndarray] = []  # each [B, S1, MAX_OBJ, 4]
    roll_pred: list[np.ndarray] = []  # each [B, SR, max_h, MAX_OBJ, 4]
    full_pred: list[np.ndarray] = []  # each [B, T-1, MAX_OBJ, 4]
    privileged = bool(getattr(predictor, "privileged", False))
    for raw in iter_batches(dict(data), batch_size):
        batch = raw if privileged else {k: v for k, v in raw.items() if k not in LABEL_KEYS}
        full = np.asarray(predictor.predict_states(batch, 0, full_steps), dtype=np.float64)
        full_pred.append(full)
        one_pred.append(
            np.stack(
                [
                    np.asarray(predictor.predict_states(batch, s, 1), dtype=np.float64)[:, 0]
                    for s in one_step_starts
                ],
                axis=1,
            )
        )
        rolls = [
            full[:, :max_h]
            if s == 0
            else np.asarray(predictor.predict_states(batch, s, max_h), dtype=np.float64)
            for s in rollout_starts
        ]
        roll_pred.append(np.stack(rolls, axis=1))

    mask = np.asarray(data["mask"], dtype=bool)
    true = _states(obs)  # [N, T, MAX_OBJ, 4]
    n_obj = mask.shape[1]

    # One-step: flatten (experiment, start) into one batch axis so each pair weighs equally.
    s1 = np.asarray(one_step_starts)
    pred1 = np.concatenate(one_pred).reshape(n * len(s1), n_obj, STATE_DIM)
    true1 = true[:, s1 + 1].reshape(n * len(s1), n_obj, STATE_DIM)
    mask1 = np.repeat(mask, len(s1), axis=0)
    out: dict[str, float] = dict(one_step_errors(pred1, true1, mask1))

    # Rollouts: same flattening over (experiment, start).
    sr = len(rollout_starts)
    predr = np.concatenate(roll_pred).reshape(n * sr, max_h, n_obj, STATE_DIM)
    truer = np.stack([true[:, s + 1 : s + 1 + max_h] for s in rollout_starts], axis=1)
    truer = truer.reshape(n * sr, max_h, n_obj, STATE_DIM)
    maskr = np.repeat(mask, sr, axis=0)
    for h, err in rollout_position_error(predr, truer, maskr, horizons).items():
        out[f"rollout@{h}"] = err

    # Contacts: true frame 0 + predicted frames 1..T-1, same detector as the truth.
    pred_traj = np.concatenate([true[:, :1], np.concatenate(full_pred)], axis=1)
    pred_events = detect_contact_events(pred_traj, mask)
    true_events = detect_contact_events(true, mask)
    f1 = contact_event_f1(pred_events, true_events, mask, tolerance=CONTACT_TOLERANCE)
    out["contact_precision"] = f1["precision"]
    out["contact_recall"] = f1["recall"]
    out["contact_f1"] = f1["f1"]
    return out


def evaluate_all(
    predictors: Iterable[TrajectoryPredictor],
    data: Mapping[str, Any],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """(results by predictor name, notes by name for predictors that could not be evaluated).

    A stub raising `NotImplementedError` gets an empty result and a note, so a table shows it
    as pending rather than crashing or silently dropping the row.
    """
    results: dict[str, dict[str, float]] = {}
    notes: dict[str, str] = {}
    for p in predictors:
        try:
            results[p.name] = evaluate_predictor(p, data, batch_size=batch_size)
        except NotImplementedError:
            results[p.name] = {}
            notes[p.name] = PENDING.get(p.name, "not implemented")
    return results, notes


def _fmt(v: float) -> str:
    """Fixed point for normal magnitudes; scientific for tiny ones (oracle rounding error), so a
    near-zero error never prints as a misleading 0.00."""
    if v != v:  # NaN
        return "nan"
    if v == 0.0 or abs(v) >= 0.01:
        return f"{v:.2f}"
    return f"{v:.1e}"


def format_table(
    results: Mapping[str, Mapping[str, float]],
    title: str,
    *,
    notes: Mapping[str, str] | None = None,
    markdown: bool = False,
) -> str:
    """Aligned plain-text (or Markdown) table, one row per predictor in insertion order.

    A row with no metrics shows its note (default: `PENDING`, else "not evaluated").
    """
    notes = {**PENDING, **(notes or {})}
    header = ["model", *(label for _key, label in COLUMNS)]
    rows: list[list[str]] = []
    pending: list[tuple[str, str]] = []
    for name, metrics in results.items():
        if not metrics:
            pending.append((name, notes.get(name, "not evaluated")))
            continue
        rows.append([name, *(_fmt(float(metrics[key])) for key, _label in COLUMNS)])

    if markdown:
        lines = [f"**{title}**", "", "| " + " | ".join(header) + " |"]
        lines.append("|" + "|".join(["---", *(["---:"] * len(COLUMNS))]) + "|")
        lines += ["| " + " | ".join(r) + " |" for r in rows]
        for name, note in pending:
            lines.append(f"| {name} | " + " | ".join([note, *([""] * (len(COLUMNS) - 1))]) + " |")
        return "\n".join(lines)

    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    widths[0] = max([widths[0], *(len(name) for name, _ in pending)])

    def line(cells: list[str]) -> str:
        first = cells[0].ljust(widths[0])
        return "  ".join([first, *(c.rjust(w) for c, w in zip(cells[1:], widths[1:], strict=True))])

    out = [title, line(header), "-" * len(line(header))]
    out += [line(r) for r in rows]
    out += [f"{name.ljust(widths[0])}  {note}" for name, note in pending]
    return "\n".join(out)


def to_markdown(
    results: Mapping[str, Mapping[str, float]],
    title: str,
    *,
    notes: Mapping[str, str] | None = None,
) -> str:
    """Markdown variant of `format_table` (for READMEs and the site)."""
    return format_table(results, title, notes=notes, markdown=True)
