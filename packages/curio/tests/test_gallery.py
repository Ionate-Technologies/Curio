"""Failure gallery: ranking, factual notes, label stripping, files, JSON and headless PNGs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from curio.data.replay import simulate_seed
from curio.env.scene import MAX_OBJ
from curio.eval.gallery import (
    GalleryEntry,
    load_gallery,
    rank_rows,
    save_gallery,
    worst_rollouts,
)
from curio.eval.metrics import detect_contact_events
from curio.eval.runner import LABEL_KEYS
from curio.models.baselines import ConstantVelocity

T_LEN = 40


def _dataset(n: int) -> dict[str, Any]:
    """A small split built from real simulated scenes (first T_LEN frames)."""
    trajs = [simulate_seed(s) for s in range(n)]
    return {
        "obs": np.stack([t.obs[:T_LEN] for t in trajs]).astype(np.float32),
        "mask": np.stack([t.mask for t in trajs]),
        "contacts": np.stack([t.contacts[:T_LEN] for t in trajs]),
        "action": np.stack([t.action for t in trajs]).astype(np.float32),
        "hidden": np.stack([t.hidden for t in trajs]).astype(np.float32),
        "scene_seed": np.array([t.scene_seed for t in trajs], dtype=np.int64),
        "statics": np.stack([t.statics for t in trajs]).astype(np.float32),
        "static_mask": np.stack([t.static_mask for t in trajs]),
        "preset": "train",
        "split": "test_id",
        "base_seed": 0,
    }


class _Shifted:
    """Fake predictor: the TRUE future shifted in x by a known per-row amount.

    It looks the row up through frame 0 (allowed: obs is an input), never through labels, and
    asserts it was never handed a label entry."""

    name = "shifted"

    def __init__(self, data: dict[str, Any], shifts: np.ndarray) -> None:
        self.key = {float(o[0, 0, 0]): i for i, o in enumerate(data["obs"])}
        self.shifts = shifts

    def predict_states(self, batch: dict[str, Any], start: int, n_steps: int) -> np.ndarray:
        assert not LABEL_KEYS & set(batch), sorted(LABEL_KEYS & set(batch))
        obs = np.asarray(batch["obs"], dtype=np.float64)
        out = obs[:, start + 1 : start + 1 + n_steps, :, :4].copy()
        rows = [self.key[float(o[0, 0, 0])] for o in batch["obs"]]
        out[..., 0] += self.shifts[rows][:, None, None]
        return np.where(np.asarray(batch["mask"])[:, None, :, None], out, 0.0)


@pytest.fixture(scope="module")
def data() -> dict[str, Any]:
    return _dataset(8)


def test_rank_rows_is_stable_and_skips_nan() -> None:
    e = np.array([1.0, 5.0, np.nan, 5.0, 3.0])
    np.testing.assert_array_equal(rank_rows(e, 3), [1, 3, 4])
    np.testing.assert_array_equal(rank_rows(e, 10), [1, 3, 4, 0])
    assert rank_rows(e, 0).size == 0


def test_ranking_matches_known_errors(data: dict[str, Any]) -> None:
    shifts = np.array([3.0, 40.0, 0.0, 12.0, 25.0, 1.0, 7.0, 60.0])
    entries = worst_rollouts(_Shifted(data, shifts), data, k=4, horizon=20, batch_size=3)
    assert [e.row for e in entries] == [7, 1, 4, 3]
    for e in entries:
        assert e.error == pytest.approx(shifts[e.row], rel=1e-6)
        assert all(v == pytest.approx(shifts[e.row]) for v in e.object_errors.values())
        assert e.scene_seed == int(data["scene_seed"][e.row])
        assert (e.model, e.split, e.preset, e.horizon) == ("shifted", "test_id", "train", 20)
        assert e.pred_states is not None and e.pred_states.shape == (20, MAX_OBJ, 4)


def test_notes_are_factual(data: dict[str, Any]) -> None:
    start, horizon = 5, 30
    entries = worst_rollouts(ConstantVelocity(), data, k=8, start=start, horizon=horizon)
    assert len(entries) == 8
    for e in entries:
        r = e.row
        mask = data["mask"][r]
        assert e.n_objects == int(mask.sum()) == len(e.object_errors)
        ev = detect_contact_events(data["obs"][r : r + 1, :, :, :4], mask[None])[0]
        win = ev[start + 1 : start + 1 + horizon]
        assert e.n_contacts == int(win.sum())
        if e.n_contacts:
            assert e.first_contact_frame == int(np.flatnonzero(win.any(axis=1))[0]) + start + 1
            assert e.concentrated_after_contact is not None
        else:
            assert e.first_contact_frame is None and e.error_before_first_contact is None
        assert e.object_errors[e.worst_object] == max(e.object_errors.values())
        shape = int(data["obs"][r, 0, e.worst_object, 6])
        assert e.worst_shape == ("box" if shape == 1 else "circle")
        assert f"{e.n_objects} objects" in e.notes[0]
        assert f"slot {e.worst_object} " in " ".join(e.notes)
        np.testing.assert_allclose(np.mean(list(e.object_errors.values())), e.error)


def test_save_gallery_files_json_and_pngs(data: dict[str, Any], tmp_path: Path) -> None:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    entries = worst_rollouts(ConstantVelocity(), data, k=3, horizon=30)
    index = save_gallery(entries, tmp_path, data, meta={"rows_ranked": 8})
    assert index == tmp_path / "index.md"
    text = index.read_text(encoding="utf-8")
    payload = json.loads((tmp_path / "gallery.json").read_text(encoding="utf-8"))
    assert payload["meta"] == {"rows_ranked": 8}
    for i, e in enumerate(entries, start=1):
        img = payload["entries"][i - 1]["image"]
        assert img in text and f"{e.error:.1f}" in text
        import pygame

        surf = pygame.image.load(str(tmp_path / img))
        rgb = pygame.surfarray.array3d(surf).reshape(-1, 3)
        assert len(np.unique(rgb, axis=0)) > 20  # background, statics, objects, trails, text

    meta, back = load_gallery(tmp_path / "gallery.json")
    assert meta == {"rows_ranked": 8}
    for a, b in zip(entries, back, strict=True):
        assert isinstance(b, GalleryEntry)
        assert b.object_errors == a.object_errors and b.notes == a.notes and b.error == a.error
        assert b.pred_states is not None and a.pred_states is not None
        np.testing.assert_array_equal(b.pred_states, a.pred_states)
        assert GalleryEntry.from_dict(json.loads(json.dumps(a.to_dict()))).row == a.row
