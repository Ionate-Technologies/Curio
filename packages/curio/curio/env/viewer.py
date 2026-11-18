"""Pygame viewer for recorded experiments, with optional ghost overlays of model predictions.

Rendering (`draw_frame`, `draw_hud`) is kept separate from the event loop (`run_viewer`) so the
pictures can be produced on an off-screen Surface in tests and headless screenshot scripts, with
no window and no display. `curio.env` does not import this module, so `import curio.env` never
touches pygame or opens a window.

The HUD hides the hidden properties (mass, friction, elasticity) by default: the viewer is how
people look at what Curio sees, and Curio never observes them. `H` reveals them, clearly labelled
as ground truth, for debugging only.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402  (the env var above must be set before the import prints a banner)

from curio.env.actions import IMPULSE_RANGE  # noqa: E402
from curio.env.scene import BOX, MAX_OBJ, STATIC_RADIUS, WORLD_H, WORLD_W  # noqa: E402
from curio.env.simulate import Trajectory  # noqa: E402

Colour = tuple[int, int, int]

# --- Palette --------------------------------------------------------------------------------
# The web Canvas renderer (apps/web) MUST reuse exactly these colours, so a scene looks the same
# in the desktop viewer, in screenshots and on the site. Colour is tied to the object *slot*
# (index 0..5), which is stable for a scene, so "the orange box" means the same object everywhere.
OBJECT_COLOURS: tuple[Colour, ...] = (
    (230, 97, 1),  # 0 orange   #e66101
    (59, 130, 246),  # 1 blue     #3b82f6
    (22, 163, 74),  # 2 green    #16a34a
    (219, 39, 119),  # 3 pink     #db2777
    (234, 179, 8),  # 4 yellow   #eab308
    (124, 58, 237),  # 5 violet   #7c3aed
)
BACKGROUND_COLOUR: Colour = (248, 247, 244)  # #f8f7f4
STATIC_COLOURS: dict[int, Colour] = {
    0: (68, 64, 60),  # floor    #44403c
    1: (68, 64, 60),  # wall     #44403c
    2: (120, 113, 108),  # ramp     #78716c
    3: (68, 64, 60),  # ceiling  #44403c
}
OUTLINE_COLOUR: Colour = (28, 25, 23)  # #1c1917
ACTION_COLOUR: Colour = (220, 38, 38)  # #dc2626
HUD_COLOUR: Colour = (28, 25, 23)
HIDDEN_HUD_COLOUR: Colour = (185, 28, 28)
TRAIL_ALPHA: int = 90
"""Alpha (0-255) of the true path so far: visible, but quieter than the objects themselves."""
GHOST_ALPHA: int = 110
"""Alpha of predicted ghosts; with 5 ensemble members, overlapping ghosts darken where the
members agree, which is exactly the uncertainty picture we want."""

assert len(OBJECT_COLOURS) == MAX_OBJ

FPS: int = 60
"""Playback rate; equals the recorded frame rate (1 / (DT * RECORD_EVERY)), so playback is
real time."""


# --- Geometry -------------------------------------------------------------------------------
def _scale(surface: pygame.Surface) -> float:
    """World-to-pixel scale that fits the whole 800x600 world into `surface`."""
    return min(surface.get_width() / WORLD_W, surface.get_height() / WORLD_H)


def _to_screen(x: float, y: float, scale: float, height: int) -> tuple[float, float]:
    """World (y up) to screen (y down) coordinates."""
    return x * scale, height - y * scale


def _box_corners(x: float, y: float, half: float, angle: float) -> list[tuple[float, float]]:
    """World-space corners of a square rotated by `angle` (counter-clockwise, y up)."""
    c, s = math.cos(angle), math.sin(angle)
    return [
        (x + dx * c - dy * s, y + dx * s + dy * c)
        for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half))
    ]


def _with_alpha(colour: Colour, alpha: int) -> tuple[int, int, int, int]:
    return colour[0], colour[1], colour[2], alpha


def _darker(colour: Colour, f: float = 0.6) -> Colour:
    return int(colour[0] * f), int(colour[1] * f), int(colour[2] * f)


# --- Overlay handling -----------------------------------------------------------------------
def as_ensemble(overlay: np.ndarray) -> np.ndarray:
    """Normalise an overlay to [K, T, MAX_OBJ, F>=2] (K ensemble members), validating its shape.

    A single prediction [T, 6, F] becomes K=1, so drawing code has one path for both cases.
    """
    arr = np.asarray(overlay, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4:
        raise ValueError(
            f"overlay must have shape [T, {MAX_OBJ}, >=2] or [K, T, {MAX_OBJ}, >=2], "
            f"got {tuple(np.shape(overlay))}"
        )
    if arr.shape[1] < 1 or arr.shape[2] != MAX_OBJ or arr.shape[3] < 2:
        raise ValueError(
            f"overlay must have shape [T, {MAX_OBJ}, >=2] or [K, T, {MAX_OBJ}, >=2] with T >= 1, "
            f"got {tuple(np.shape(overlay))}"
        )
    return arr


def load_overlay(path: str | Path) -> np.ndarray:
    """Read predicted states from an .npz with key `obs` ([T,6,>=2] or [K,T,6,>=2]).

    Only x, y (features 0, 1) are required; if feature 4 (angle) is present it rotates the
    ghost boxes, otherwise ghosts are drawn unrotated.
    """
    with np.load(path) as data:
        if "obs" not in data.files:
            raise ValueError(f"{path}: overlay .npz needs key 'obs', found {data.files}")
        arr = np.asarray(data["obs"], dtype=np.float64)
    try:
        arr = as_ensemble(arr)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    if not np.isfinite(arr[..., :2]).all():
        raise ValueError(f"{path}: overlay x/y contain NaN or inf")
    return arr


# --- Drawing --------------------------------------------------------------------------------
def _draw_shape(
    target: pygame.Surface,
    colour: tuple[int, ...],
    outline: tuple[int, ...],
    shape: int,
    size: float,
    x: float,
    y: float,
    angle: float,
    scale: float,
    *,
    filled: bool,
) -> None:
    h = target.get_height()
    cx, cy = _to_screen(x, y, scale, h)
    width = 0 if filled else 2
    if shape == BOX:
        pts = [_to_screen(px, py, scale, h) for px, py in _box_corners(x, y, size, angle)]
        pygame.draw.polygon(target, colour, pts, width)
        if filled:
            pygame.draw.polygon(target, outline, pts, 2)
    else:
        r = max(1, round(size * scale))
        pygame.draw.circle(target, colour, (cx, cy), r, width)
        if filled:
            pygame.draw.circle(target, outline, (cx, cy), r, 2)
        # Radius line: a circle's rotation is otherwise invisible, and spin is part of the state.
        ex, ey = _to_screen(x + size * math.cos(angle), y + size * math.sin(angle), scale, h)
        pygame.draw.line(target, outline, (cx, cy), (ex, ey), 2)


def _draw_path(
    target: pygame.Surface, colour: tuple[int, ...], xy: np.ndarray, scale: float
) -> None:
    if len(xy) < 2:
        return
    h = target.get_height()
    pts = [_to_screen(float(px), float(py), scale, h) for px, py in xy]
    pygame.draw.lines(target, colour, False, pts, 2)


def _draw_arrow(
    surface: pygame.Surface, obs_t: np.ndarray, action: np.ndarray, scale: float
) -> None:
    """Impulse arrow from the pushed object's centre; length grows with impulse magnitude."""
    obj = int(round(float(action[0])))
    if not 0 <= obj < MAX_OBJ:
        return  # [-1, 0, 0] means "no action"
    angle, magnitude = float(action[1]), float(action[2])
    x, y, size = float(obs_t[obj, 0]), float(obs_t[obj, 1]), float(obs_t[obj, 7])
    length = size + 30.0 + 120.0 * magnitude / IMPULSE_RANGE[1]
    c, s = math.cos(angle), math.sin(angle)
    h = surface.get_height()
    start = _to_screen(x, y, scale, h)
    tip_w = (x + length * c, y + length * s)
    tip = _to_screen(*tip_w, scale, h)
    pygame.draw.line(surface, ACTION_COLOUR, start, tip, 4)
    head = 14.0
    left = _to_screen(
        tip_w[0] - head * (c * 0.9 - s * 0.5), tip_w[1] - head * (s * 0.9 + c * 0.5), scale, h
    )
    right = _to_screen(
        tip_w[0] - head * (c * 0.9 + s * 0.5), tip_w[1] - head * (s * 0.9 - c * 0.5), scale, h
    )
    pygame.draw.polygon(surface, ACTION_COLOUR, [tip, left, right])


def draw_frame(
    surface: pygame.Surface,
    traj_obs: np.ndarray,
    mask: np.ndarray,
    statics: np.ndarray,
    static_mask: np.ndarray,
    t: int,
    *,
    overlay: np.ndarray | None = None,
    action: np.ndarray | None = None,
    show_trails: bool = True,
) -> None:
    """Render frame `t` of a trajectory onto `surface` (any size; the world is scaled to fit).

    Draw order is back to front: statics, true trails, ghosts, objects, impulse arrow, so the
    true state is never hidden behind a prediction. Padded slots (mask False) are skipped.
    """
    n_frames = traj_obs.shape[0]
    if not 0 <= t < n_frames:
        raise ValueError(f"frame {t} out of range [0, {n_frames})")
    scale = _scale(surface)
    h = surface.get_height()
    surface.fill(BACKGROUND_COLOUR)

    for row, valid in zip(statics, static_mask, strict=True):
        if not valid:
            continue
        kind, x1, y1, x2, y2 = (float(v) for v in row)
        colour = STATIC_COLOURS.get(int(kind), OUTLINE_COLOUR)
        a, b = _to_screen(x1, y1, scale, h), _to_screen(x2, y2, scale, h)
        width = max(2, round(2 * STATIC_RADIUS * scale))
        pygame.draw.line(surface, colour, a, b, width)
        r = width / 2
        pygame.draw.circle(surface, colour, a, r)
        pygame.draw.circle(surface, colour, b, r)

    objects = [i for i in range(MAX_OBJ) if bool(mask[i])]
    # Alpha needs a separate SRCALPHA layer: pygame.draw ignores alpha on an opaque surface.
    layer = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
    if show_trails:
        for i in objects:
            _draw_path(
                layer, _with_alpha(OBJECT_COLOURS[i], TRAIL_ALPHA), traj_obs[: t + 1, i, :2], scale
            )

    if overlay is not None:
        ens = as_ensemble(overlay)
        tk = min(t, ens.shape[1] - 1)  # a shorter prediction freezes at its last frame
        for member in ens:
            for i in objects:
                colour = _with_alpha(OBJECT_COLOURS[i], GHOST_ALPHA)
                _draw_path(layer, colour, member[: tk + 1, i, :2], scale)
                angle = float(member[tk, i, 4]) if member.shape[-1] > 4 else 0.0
                _draw_shape(
                    layer,
                    colour,
                    colour,
                    int(traj_obs[0, i, 6]),
                    float(traj_obs[0, i, 7]),
                    float(member[tk, i, 0]),
                    float(member[tk, i, 1]),
                    angle,
                    scale,
                    filled=False,
                )
    surface.blit(layer, (0, 0))

    for i in objects:
        o = traj_obs[t, i]
        _draw_shape(
            surface,
            OBJECT_COLOURS[i],
            OUTLINE_COLOUR,
            int(o[6]),
            float(o[7]),
            float(o[0]),
            float(o[1]),
            float(o[4]),
            scale,
            filled=True,
        )

    if action is not None and t == 0:
        _draw_arrow(surface, traj_obs[0], action, scale)


HELP_TEXT: str = "<-/-> step  Up/Dn +-10  Space play  Home/R reset  H hidden  Esc/Q quit"


def hud_lines(traj: Trajectory, t: int, *, show_hidden: bool = False) -> list[tuple[str, Colour]]:
    """HUD text. Hidden properties appear only when explicitly requested (debug key `H`)."""
    n_frames = traj.obs.shape[0]
    lines: list[tuple[str, Colour]] = [
        (f"seed {traj.scene_seed}   frame {t}/{n_frames - 1}", HUD_COLOUR),
        (HELP_TEXT, HUD_COLOUR),
    ]
    if show_hidden:
        lines.append(("hidden (ground truth) - never shown to Curio:", HIDDEN_HUD_COLOUR))
        for i in range(MAX_OBJ):
            if traj.mask[i]:
                m, f, e = (float(v) for v in traj.hidden[i])
                lines.append(
                    (
                        f"  obj {i}: mass {m:.2f}  friction {f:.2f}  elasticity {e:.2f}",
                        OBJECT_COLOURS[i],
                    )
                )
    return lines


def draw_hud(surface: pygame.Surface, lines: list[tuple[str, Colour]]) -> None:
    """Draw text lines in the top-left corner on a translucent panel.

    Objects can start anywhere, including under the HUD, so the panel keeps text readable while
    still letting the scene show through.
    """
    if not pygame.font.get_init():
        pygame.font.init()
    font = pygame.font.Font(None, 20)
    rendered = [font.render(text, True, colour) for text, colour in lines]
    if not rendered:
        return
    width = max(r.get_width() for r in rendered) + 12
    panel = pygame.Surface((width, 18 * len(rendered) + 8), pygame.SRCALPHA)
    panel.fill((*BACKGROUND_COLOUR, 170))
    surface.blit(panel, (6, 6))
    for k, r in enumerate(rendered):
        surface.blit(r, (12, 10 + 18 * k))


def render(
    surface: pygame.Surface,
    traj: Trajectory,
    t: int,
    *,
    overlay: np.ndarray | None = None,
    show_hidden: bool = False,
    show_action: bool = True,
) -> None:
    """Frame plus HUD: what the window shows, reused by the headless screenshot path."""
    draw_frame(
        surface,
        traj.obs,
        traj.mask,
        traj.statics,
        traj.static_mask,
        t,
        overlay=overlay,
        action=traj.action if show_action else None,
    )
    draw_hud(surface, hud_lines(traj, t, show_hidden=show_hidden))


def run_viewer(
    traj: Trajectory, overlay: np.ndarray | None = None, *, title: str = "Curio viewer"
) -> None:
    """Interactive window. Blocks until the user quits (Esc, Q or closing the window)."""
    if overlay is not None:
        overlay = as_ensemble(overlay)
    n_frames = traj.obs.shape[0]
    pygame.init()
    try:
        screen = pygame.display.set_mode((int(WORLD_W), int(WORLD_H)))
        pygame.display.set_caption(title)
        pygame.key.set_repeat(250, 30)  # holding an arrow key keeps stepping
        clock = pygame.time.Clock()
        t, playing, show_hidden = 0, False, False
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    key = event.key
                    if key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif key == pygame.K_RIGHT:
                        t, playing = min(t + 1, n_frames - 1), False
                    elif key == pygame.K_LEFT:
                        t, playing = max(t - 1, 0), False
                    elif key == pygame.K_UP:
                        t, playing = min(t + 10, n_frames - 1), False
                    elif key == pygame.K_DOWN:
                        t, playing = max(t - 10, 0), False
                    elif key == pygame.K_SPACE:
                        if t >= n_frames - 1:
                            t = 0  # play from the start again rather than doing nothing
                        playing = not playing
                    elif key in (pygame.K_HOME, pygame.K_r):
                        t, playing = 0, False
                    elif key == pygame.K_h:
                        show_hidden = not show_hidden
            if playing:
                if t < n_frames - 1:
                    t += 1
                else:
                    playing = False
            render(screen, traj, t, overlay=overlay, show_hidden=show_hidden)
            pygame.display.flip()
            clock.tick(FPS)
    finally:
        pygame.quit()
