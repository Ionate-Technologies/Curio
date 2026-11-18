"""Headless rendering tests: draw_frame on an off-screen Surface, and overlay validation."""

from __future__ import annotations

import os

os.environ["SDL_VIDEODRIVER"] = "dummy"  # before pygame is imported anywhere

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pygame  # noqa: E402
import pytest  # noqa: E402

from curio.data.replay import simulate_seed  # noqa: E402
from curio.env import viewer  # noqa: E402
from curio.env.simulate import Trajectory  # noqa: E402


def _traj_with_n_objects(n: int, preset: str) -> Trajectory:
    """First seed whose scene has exactly `n` objects (generator is deterministic)."""
    for seed in range(200):
        traj = simulate_seed(seed, preset)
        if int(traj.mask.sum()) == n:
            return traj
    raise AssertionError(f"no scene with {n} objects in the first 200 seeds")


@pytest.fixture(scope="module", params=[(2, "train"), (6, "ood_objects")], ids=["2obj", "6obj"])
def traj(request: pytest.FixtureRequest) -> Trajectory:
    n, preset = request.param
    return _traj_with_n_objects(n, preset)


def _n_colours(surface: pygame.Surface) -> int:
    rgb = pygame.surfarray.array3d(surface).reshape(-1, 3)
    return len(np.unique(rgb, axis=0))


def _overlay(traj: Trajectory, ensemble: bool) -> np.ndarray:
    pred = traj.obs.copy()
    pred[..., 0] += 25.0  # visibly offset ghosts
    return np.stack([pred[..., :2] + k for k in range(5)]) if ensemble else pred


@pytest.mark.parametrize("overlay_kind", ["none", "single", "ensemble"])
@pytest.mark.parametrize("at_end", [False, True], ids=["t0", "tlast"])
def test_draw_frame_not_blank(traj: Trajectory, overlay_kind: str, at_end: bool) -> None:
    surface = pygame.Surface((800, 600))
    t = traj.obs.shape[0] - 1 if at_end else 0
    overlay = None if overlay_kind == "none" else _overlay(traj, overlay_kind == "ensemble")
    viewer.draw_frame(
        surface,
        traj.obs,
        traj.mask,
        traj.statics,
        traj.static_mask,
        t,
        overlay=overlay,
        action=traj.action,
    )
    # Background + statics + at least one colour per real object.
    assert _n_colours(surface) >= 2 + int(traj.mask.sum())
    rgb = pygame.surfarray.array3d(surface)
    for i in np.flatnonzero(traj.mask):
        n_px = int(np.all(rgb == np.array(viewer.OBJECT_COLOURS[i]), axis=-1).sum())
        assert n_px > 100, f"object {i} not drawn in its palette colour"


def test_overlay_changes_pixels(traj: Trajectory) -> None:
    a, b = pygame.Surface((800, 600)), pygame.Surface((800, 600))
    args = (traj.obs, traj.mask, traj.statics, traj.static_mask, 50)
    viewer.draw_frame(a, *args)
    viewer.draw_frame(b, *args, overlay=_overlay(traj, ensemble=True))
    assert not np.array_equal(pygame.surfarray.array3d(a), pygame.surfarray.array3d(b))


def test_render_with_hud_and_hidden(traj: Trajectory) -> None:
    surface = pygame.Surface((800, 600))
    viewer.render(surface, traj, 0, show_hidden=True)
    texts = [text for text, _ in viewer.hud_lines(traj, 0)]
    assert not any("mass" in s for s in texts), "hidden properties must be off by default"
    hidden = [text for text, _ in viewer.hud_lines(traj, 0, show_hidden=True)]
    assert any("hidden (ground truth)" in s for s in hidden)


def test_draw_frame_rejects_bad_t(traj: Trajectory) -> None:
    with pytest.raises(ValueError):
        viewer.draw_frame(
            pygame.Surface((80, 60)), traj.obs, traj.mask, traj.statics, traj.static_mask, 100
        )


def test_load_overlay_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "ok.npz"
    np.savez(path, obs=np.zeros((5, 100, 6, 2)))
    assert viewer.load_overlay(path).shape == (5, 100, 6, 2)
    np.savez(path, obs=np.zeros((100, 6, 8)))
    assert viewer.load_overlay(path).shape == (1, 100, 6, 8)


@pytest.mark.parametrize(
    "shape", [(100, 6), (100, 5, 2), (100, 6, 1), (2, 3, 100, 6, 2), (0, 6, 2)]
)
def test_load_overlay_rejects_bad_shapes(tmp_path: Path, shape: tuple[int, ...]) -> None:
    path = tmp_path / "bad.npz"
    np.savez(path, obs=np.zeros(shape))
    with pytest.raises(ValueError, match="overlay"):
        viewer.load_overlay(path)


def test_load_overlay_rejects_missing_key_and_nan(tmp_path: Path) -> None:
    path = tmp_path / "bad.npz"
    np.savez(path, pred=np.zeros((100, 6, 2)))
    with pytest.raises(ValueError, match="'obs'"):
        viewer.load_overlay(path)
    arr = np.zeros((100, 6, 2))
    arr[3, 1, 0] = np.nan
    np.savez(path, obs=arr)
    with pytest.raises(ValueError, match="NaN"):
        viewer.load_overlay(path)


def _drive_viewer(traj: Trajectory, keys: list[int], monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Run the real `run_viewer` loop headlessly, one scripted KEYDOWN per rendered frame.

    `render` is replaced by a recorder that notes the frame index it was asked to draw and then
    posts the next key, so each key is handled in its own loop iteration exactly as if typed.
    Returns the frame shown after each key (index 0 is the initial frame). The loop finishes
    the iteration in which the quit key arrives (one last render), so a well-behaved run renders
    exactly len(keys) + 1 times; if the viewer keeps going, the recorder raises instead of
    letting the loop spin forever.
    """
    shown: list[int] = []
    script = iter(keys)

    def fake_render(_surface: pygame.Surface, _traj: Trajectory, t: int, **_kw: object) -> None:
        shown.append(t)
        if len(shown) > len(keys) + 1:
            raise AssertionError(f"viewer did not quit after the scripted keys: {shown}")
        key = next(script, None)
        if key is not None:
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))

    monkeypatch.setattr(viewer, "render", fake_render)
    viewer.run_viewer(traj)
    assert len(shown) == len(keys) + 1, f"viewer quit early or late: {shown}"
    return shown[:-1]  # drop the final render of the quitting iteration


def test_viewer_keys_step_clamp_reset_quit(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    traj = simulate_seed(3, "train")
    traj = replace(traj, obs=traj.obs[:12])  # 12 frames: last index 11, so +-10 clamps
    k = pygame
    keys = [
        k.K_LEFT,  # clamp at 0
        k.K_RIGHT,
        k.K_RIGHT,
        k.K_LEFT,
        k.K_UP,  # 1 + 10 = 11
        k.K_RIGHT,  # clamp at 11
        k.K_DOWN,  # 11 - 10 = 1
        k.K_UP,
        k.K_UP,  # clamp at 11
        k.K_HOME,
        k.K_UP,
        k.K_r,  # R also resets
        k.K_DOWN,  # clamp at 0
        k.K_q,
    ]
    shown = _drive_viewer(traj, keys, monkeypatch)
    assert shown == [0, 0, 1, 2, 1, 11, 11, 1, 11, 11, 0, 10, 0, 0]


def test_viewer_escape_quits(monkeypatch: pytest.MonkeyPatch) -> None:
    shown = _drive_viewer(simulate_seed(3, "train"), [pygame.K_RIGHT, pygame.K_ESCAPE], monkeypatch)
    assert shown == [0, 1]


def test_import_env_does_not_import_pygame_viewer() -> None:
    import subprocess
    import sys

    code = "import sys, curio.env; assert 'curio.env.viewer' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
