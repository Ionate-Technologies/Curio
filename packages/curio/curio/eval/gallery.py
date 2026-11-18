"""STUB (Milestone 2): failure gallery, the 10 worst rollouts per model.

WHY: averages hide failure modes. Looking at the worst cases (tunnelling through a ramp, boxes
that never stop spinning, ghost bounces) tells us what to fix next far faster than another
decimal place of mean error. Each entry gets a short human note in the write-up.

Rendering uses the Pygame viewer, which must be imported lazily inside `save_gallery` so that
`import curio.eval` never imports pygame.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GalleryEntry:
    """One bad rollout: enough to re-simulate it and redraw it."""

    model: str
    split: str
    row: int
    """Row index in the split (scene seed is recoverable from the shard)."""
    scene_seed: int
    error: float
    """The ranking score (e.g. mean position error at the final horizon), in px."""
    pred_states: np.ndarray
    """[S, MAX_OBJ, 4] (or [K, S, MAX_OBJ, 4] for an ensemble) predicted states."""
    note: str = ""
    """Human-written description of what went wrong; filled in by hand afterwards."""


def worst_rollouts(
    errors: np.ndarray,
    pred_states: np.ndarray,
    scene_seeds: np.ndarray,
    *,
    model: str,
    split: str,
    k: int = 10,
) -> list[GalleryEntry]:
    """The `k` rows with the largest `errors` [N], worst first.

    TODO(Milestone 2): stable argsort (ties broken by row index, so the gallery is
    deterministic); skip NaN errors; one `GalleryEntry` per selected row.
    """
    raise NotImplementedError("worst_rollouts is Milestone 2")


def save_gallery(entries: list[GalleryEntry], out_dir: str | Path, *, preset: str) -> Path:
    """Write one PNG per entry (truth + predicted ghosts) and an index.md; returns its path.

    TODO(Milestone 2): re-simulate each row with `curio.data.writer.generate_experiment`
    (NOT `curio.data.replay.simulate_seed`, whose action is not float32-rounded and so does not
    reproduce dataset rows exactly), render a few frames with `curio.env.viewer.render`
    (imported here, headless SDL driver) using the predictions as overlay, and list entries with
    their error and note in `index.md`.
    """
    raise NotImplementedError("save_gallery is Milestone 2")
