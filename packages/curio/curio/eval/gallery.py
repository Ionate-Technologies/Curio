"""Failure gallery: the k worst rollouts of a model, with factual notes and pictures.

WHY: averages hide failure modes. Looking at the worst cases (tunnelling through a ramp, boxes
that never stop, missed bounces) tells us what to fix next far faster than another decimal place
of mean error.

Rules this module keeps:
- Predictors only ever see the label-stripped batch (`curio.eval.runner.LABEL_KEYS`), exactly as
  in the eval runner, unless they declare `privileged = True` (the oracle). Labels (`contacts`,
  `scene_seed`, `preset`) are used here only for ranking metadata and notes.
- Notes are computed from data only (counts, frames, px): no speculative prose. Interpreting
  them is left to the human reading the pictures.
- The ranking score is the same quantity as the runner's `rollout@h`: mean Euclidean position
  error over real objects exactly `horizon` steps after `start`.
- Rendering imports the Pygame viewer lazily inside `save_gallery` (with the SDL dummy driver),
  so `import curio.eval` never imports pygame.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from curio.data.reader import iter_batches
from curio.env.scene import BOX, RAMP, WALL
from curio.eval.metrics import detect_contact_events
from curio.eval.runner import LABEL_KEYS
from curio.models.baselines import STATE_DIM, TrajectoryPredictor

SHAPE_NAMES: dict[int, str] = {0: "circle", BOX: "box"}
SLOT_COLOURS: tuple[str, ...] = ("orange", "blue", "green", "pink", "yellow", "violet")
"""Names of `curio.env.viewer.OBJECT_COLOURS` by slot, so a note matches the picture (kept here
as plain strings so this module never imports pygame)."""
REST_SPEED: float = 5.0
"""px/s below which a note calls an object "at rest"."""
CONCENTRATED_FRACTION: float = 0.25
"""Error is "concentrated after the first contact" if the error just before that contact is at
most this fraction of the final error."""


@dataclass(frozen=True)
class GalleryEntry:
    """One bad rollout: enough to find it again, redraw it and explain it."""

    model: str
    split: str
    preset: str
    row: int
    """Row index in the (possibly --max-n truncated) split."""
    scene_seed: int
    start: int
    horizon: int
    error: float
    """Ranking score: mean position error (px) over real objects `horizon` steps after `start`."""
    object_errors: dict[int, float]
    """Final-step position error (px) per real object slot."""
    n_objects: int
    n_contacts: int
    """True contact onsets (`detect_contact_events`) in frames start+1 .. start+horizon."""
    first_contact_frame: int | None
    worst_object: int
    worst_shape: str
    error_before_first_contact: float | None
    """Mean position error at the frame just before the first contact (None if no contact)."""
    concentrated_after_contact: bool | None
    notes: list[str] = field(default_factory=list)
    pred_states: np.ndarray | None = None
    """[horizon, MAX_OBJ, 4] predicted states for frames start+1 .. start+horizon."""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["object_errors"] = {str(k): v for k, v in self.object_errors.items()}
        d["pred_states"] = None if self.pred_states is None else self.pred_states.tolist()
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> GalleryEntry:
        kw = dict(d)
        kw["object_errors"] = {int(k): float(v) for k, v in d["object_errors"].items()}
        ps = d.get("pred_states")
        kw["pred_states"] = None if ps is None else np.asarray(ps, dtype=np.float64)
        kw["notes"] = list(d.get("notes", []))
        return cls(**kw)


def predict_rollouts(
    predictor: TrajectoryPredictor,
    data: Mapping[str, Any],
    *,
    start: int = 0,
    horizon: int = 50,
    batch_size: int = 64,
) -> np.ndarray:
    """Predicted states [N, horizon, MAX_OBJ, 4] for every row, from label-stripped batches."""
    privileged = bool(getattr(predictor, "privileged", False))
    out: list[np.ndarray] = []
    for raw in iter_batches(dict(data), batch_size):
        batch = raw if privileged else {k: v for k, v in raw.items() if k not in LABEL_KEYS}
        out.append(np.asarray(predictor.predict_states(batch, start, horizon), dtype=np.float64))
    return np.concatenate(out)


def rollout_errors(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-row score [N]: mean final-step position error over real objects (NaN if none).

    `pred`, `true` are [N, S, MAX_OBJ, >=2]; padded slots never count.
    """
    d = np.linalg.norm(pred[:, -1, :, :2] - true[:, -1, :, :2], axis=-1)
    m = np.asarray(mask, dtype=bool)
    n = m.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.where(m, d, 0.0).sum(axis=1) / n, np.nan)


def rank_rows(errors: np.ndarray, k: int) -> np.ndarray:
    """Indices of the `k` largest finite errors, worst first; ties go to the lower row index,
    so the gallery is deterministic. NaN errors are skipped."""
    e = np.asarray(errors, dtype=np.float64)
    rows = np.flatnonzero(np.isfinite(e))
    order = np.lexsort((rows, -e[rows]))
    return rows[order[: max(0, k)]]


def _notes(
    obs: np.ndarray,
    mask: np.ndarray,
    statics: np.ndarray,
    static_mask: np.ndarray,
    pred: np.ndarray,
    start: int,
) -> dict[str, Any]:
    """Factual description of one rollout (one row): counts, frames and distances only."""
    horizon = pred.shape[0]
    true = np.asarray(obs[:, :, :STATE_DIM], dtype=np.float64)  # [T, MAX_OBJ, 4]
    real = np.flatnonzero(mask)
    window = true[start + 1 : start + 1 + horizon]
    dist = np.linalg.norm(pred[:, :, :2] - window[:, :, :2], axis=-1)  # [S, MAX_OBJ]
    step_err = dist[:, real].mean(axis=1)
    obj_err = {int(i): float(dist[-1, i]) for i in real}
    worst = max(obj_err, key=lambda i: (obj_err[i], -i))
    shapes = [SHAPE_NAMES.get(int(round(obs[0, i, 6])), "?") for i in real]
    worst_shape = SHAPE_NAMES.get(int(round(obs[0, worst, 6])), "?")

    events = detect_contact_events(true[None], mask[None])[0]  # [T, MAX_OBJ]
    in_win = events[start + 1 : start + 1 + horizon]
    n_contacts = int(in_win.sum())
    hits = np.flatnonzero(in_win.any(axis=1))
    first = int(hits[0]) + start + 1 if hits.size else None
    last_frame = start + horizon

    kinds = [int(round(statics[j, 0])) for j in range(len(statics)) if static_mask[j]]
    n_ramps, n_walls = kinds.count(RAMP), kinds.count(WALL)
    notes = [
        f"{len(real)} objects ({shapes.count('circle')} circles, {shapes.count('box')} boxes); "
        f"statics: {n_ramps} ramp(s), {n_walls} wall(s)",
        f"rollout frames {start + 1}-{last_frame}; mean error {step_err[-1]:.1f} px at frame "
        f"{last_frame}, peak {step_err.max():.1f} px at frame {int(step_err.argmax()) + start + 1}",
    ]
    if first is None:
        notes.append("no true contact onsets in the rollout window")
        before, concentrated = None, None
    else:
        notes.append(f"{n_contacts} true contact onsets in the window, first at frame {first}")
        k = first - start - 2  # step index of frame first-1; -1 means the true start frame
        before = float(step_err[k]) if k >= 0 else 0.0
        concentrated = bool(before <= CONCENTRATED_FRACTION * step_err[-1])
        share = 100.0 * (1.0 - before / step_err[-1]) if step_err[-1] > 0 else 0.0
        notes.append(
            f"error just before first contact {before:.1f} px vs {step_err[-1]:.1f} px at the end "
            f"({share:.0f}% of the final error arises after it)"
        )
    tv = np.linalg.norm(window[-1, worst, 2:4])
    pv = np.linalg.norm(pred[-1, worst, 2:4])
    state = "at rest" if tv < REST_SPEED else f"moving at {tv:.0f} px/s"
    notes.append(
        f"worst object: slot {worst} ({SLOT_COLOURS[worst]} {worst_shape}), "
        f"{obj_err[worst]:.1f} px off at the end; truth {state}, prediction moving at {pv:.0f} px/s"
    )
    true_min_y = float(window[:, worst, 1].min())
    pred_min_y = float(pred[:, worst, 1].min())
    if pred_min_y < true_min_y - 5.0:
        notes.append(
            f"worst object's predicted y goes {true_min_y - pred_min_y:.0f} px below the lowest "
            f"y it ever reaches in truth ({pred_min_y:.0f} vs {true_min_y:.0f} px)"
        )
    return {
        "object_errors": obj_err,
        "n_objects": int(len(real)),
        "n_contacts": n_contacts,
        "first_contact_frame": first,
        "worst_object": int(worst),
        "worst_shape": worst_shape,
        "error_before_first_contact": before,
        "concentrated_after_contact": concentrated,
        "notes": notes,
    }


def worst_rollouts(
    predictor: TrajectoryPredictor,
    data: Mapping[str, Any],
    *,
    k: int = 10,
    start: int = 0,
    horizon: int = 50,
    batch_size: int = 64,
    model: str | None = None,
) -> list[GalleryEntry]:
    """The `k` dataset rows with the largest rollout error for `predictor`, worst first.

    `data` is a loaded single-experiment split (`curio.data.reader.load_split`). The predictor
    gets label-stripped batches; `contacts`, `scene_seed` and `preset` are read here only for
    the entry metadata and notes.
    """
    obs = np.asarray(data["obs"])
    if start < 0 or start + horizon > obs.shape[1] - 1:
        raise ValueError(f"start {start} + horizon {horizon} needs frames beyond T={obs.shape[1]}")
    mask = np.asarray(data["mask"], dtype=bool)
    pred = predict_rollouts(predictor, data, start=start, horizon=horizon, batch_size=batch_size)
    true = np.asarray(obs[:, start + 1 : start + 1 + horizon, :, :STATE_DIM], dtype=np.float64)
    errors = rollout_errors(pred, true, mask)
    entries: list[GalleryEntry] = []
    for r in rank_rows(errors, k):
        facts = _notes(obs[r], mask[r], data["statics"][r], data["static_mask"][r], pred[r], start)
        entries.append(
            GalleryEntry(
                model=model or str(getattr(predictor, "name", "model")),
                split=str(data.get("split", "")),
                preset=str(data.get("preset", "")),
                row=int(r),
                scene_seed=int(np.asarray(data["scene_seed"])[r]),
                start=start,
                horizon=horizon,
                error=float(errors[r]),
                pred_states=pred[r],
                **facts,
            )
        )
    return entries


def render_entry(
    entry: GalleryEntry,
    data: Mapping[str, Any],
    path: str | Path,
    *,
    size: tuple[int, int] = (600, 450),
) -> Path:
    """Three-panel PNG at the final rollout frame, drawn by the viewer's own `draw_frame`,
    headless; `size` is one panel.

    Left: TRUTH only, with its trail. Middle: PREDICTION only, with its trail. Right: truth solid
    with the prediction overlaid as a ghost outline + trail. WHY three: the viewer draws true
    trails and ghost trails as similar thin lines, so in the overlay alone it is ambiguous which
    path is which; the two single-source panels make each path unambiguous. Angles are not
    predicted (state is x, y, vx, vy), so predicted bodies keep their frame-`start` angle.
    """
    if entry.pred_states is None:
        raise ValueError(f"entry for row {entry.row} has no pred_states to draw")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # must precede pygame's video init
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    from curio.env import viewer  # lazy: keeps curio.eval free of pygame

    r, s, h = entry.row, entry.start, entry.horizon
    obs = np.asarray(data["obs"][r, s : s + h + 1], dtype=np.float64)
    pred_obs = np.repeat(obs[:1], h + 1, axis=0)
    pred_obs[1:, :, :STATE_DIM] = entry.pred_states
    pred_obs[:, :, 5] = 0.0  # angular velocity is not predicted
    mask = np.asarray(data["mask"][r], dtype=bool)
    statics = np.asarray(data["statics"][r], dtype=np.float64)
    static_mask = np.asarray(data["static_mask"][r], dtype=bool)
    w, ht = size
    panels: tuple[tuple[np.ndarray, np.ndarray | None, str], ...] = (
        (obs, None, f"TRUTH  frames {s}->{s + h}"),
        (pred_obs, None, f"PREDICTION ({entry.model})"),
        (obs, pred_obs, "truth solid + prediction outline"),
    )
    surface = pygame.Surface((len(panels) * w, ht))
    for p, (solid, ghost, label) in enumerate(panels):
        sub = surface.subsurface(pygame.Rect(p * w, 0, w, ht))
        viewer.draw_frame(sub, solid, mask, statics, static_mask, h, overlay=ghost)
        hud = [(label, viewer.HUD_COLOUR)]
        if p == 0:
            hud.append((f"{entry.split} row {r}  seed {entry.scene_seed}", viewer.HUD_COLOUR))
            hud.append((f"mean pos error {entry.error:.1f} px", viewer.HUD_COLOUR))
        viewer.draw_hud(sub, hud)
        if p:
            pygame.draw.line(surface, viewer.OUTLINE_COLOUR, (p * w, 0), (p * w, ht), 2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))
    return path


def save_gallery(
    entries: list[GalleryEntry],
    out_dir: str | Path,
    data: Mapping[str, Any],
    *,
    meta: Mapping[str, Any] | None = None,
) -> Path:
    """Write one PNG per entry, `gallery.json` (all numbers) and `index.md`; returns index.md.

    `data` must be the same split (same row order) the entries were ranked on. `meta` (e.g.
    checkpoint path, rows ranked) is stored in the JSON header and listed in index.md.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(meta or {})
    images: list[str] = []
    for rank, e in enumerate(entries, start=1):
        name = f"{rank:02d}_row{e.row}.png"
        render_entry(e, data, out / name)
        images.append(name)
    payload = {
        "meta": meta,
        "entries": [
            {**e.to_dict(), "rank": i, "image": img}
            for i, (e, img) in enumerate(zip(entries, images, strict=True), start=1)
        ],
    }
    (out / "gallery.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")

    title = entries[0].model if entries else "(empty)"
    lines = [f"# Failure gallery: {title}", ""]
    lines += [f"- {k}: {v}" for k, v in meta.items()]
    lines += [
        "",
        "Generated by `scripts/make_gallery.py` from `gallery.json`; numbers are not hand-typed.",
        "Panels: truth only | prediction only | truth solid, prediction as outline + trail.",
        "",
        "| rank | row | seed | error (px) | objects | contacts | first contact | worst obj |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for i, e in enumerate(entries, start=1):
        fc = "-" if e.first_contact_frame is None else str(e.first_contact_frame)
        lines.append(
            f"| {i} | {e.row} | {e.scene_seed} | {e.error:.1f} | {e.n_objects} | {e.n_contacts} "
            f"| {fc} | {e.worst_object} ({SLOT_COLOURS[e.worst_object]} {e.worst_shape}) |"
        )
    for i, (e, img) in enumerate(zip(entries, images, strict=True), start=1):
        lines += ["", f"## {i}. row {e.row} (seed {e.scene_seed}), {e.error:.1f} px", ""]
        lines += [f"![row {e.row}]({img})", ""]
        lines += [f"- {n}" for n in e.notes]
    index = out / "index.md"
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return index


def load_gallery(path: str | Path) -> tuple[dict[str, Any], list[GalleryEntry]]:
    """(meta, entries) read back from a `gallery.json`."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = [
        GalleryEntry.from_dict({k: v for k, v in d.items() if k not in ("rank", "image")})
        for d in payload["entries"]
    ]
    return payload["meta"], entries
