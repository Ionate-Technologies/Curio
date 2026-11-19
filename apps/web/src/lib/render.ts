/**
 * Canvas 2D renderer: a mirror of `draw_frame` in packages/curio/curio/env/viewer.py, so a scene
 * looks the same in the desktop viewer, in its screenshots and on the site.
 *
 * Draw order, back to front: background, statics, true paths so far, prediction ghosts
 * (path + outline per member), objects, impulse arrow (frame 0 only). World units are y up with
 * the origin bottom-left; the screen flips y. The world is scaled uniformly to fit the view.
 *
 * Everything here is a pure function of its arguments: callers pass the context and a `View`
 * (CSS pixel size of the drawing area). `fitCanvas` is the only function that touches a canvas
 * element, to size its backing store for devicePixelRatio.
 */

import {
  ACTION_COLOUR,
  BACKGROUND_COLOUR,
  GHOST_ALPHA,
  IMPULSE_MAX,
  OBJECT_COLOURS,
  OUTLINE_COLOUR,
  STATIC_COLOURS,
  STATIC_RADIUS,
  TRAIL_ALPHA,
  WORLD_H,
  WORLD_W,
} from "./palette";
import type { Frames, ReplayAction, SceneObject, StaticSegment } from "./replay";

/** Drawing area in CSS pixels, and the world-to-CSS-pixel scale. */
export interface View {
  width: number;
  height: number;
  scale: number;
}

/** The parts of a replay the renderer needs (a ReplayV1 satisfies this). */
export interface Scene {
  statics: StaticSegment[];
  objects: SceneObject[];
  frames: Frames;
  action: ReplayAction | null;
}

/** A predicted trajectory drawn as ghosts: [T][n][x, y, angle] aligned with the scene. */
export interface Ghost {
  frames: Frames;
  /** Optional dash pattern (CSS px) for this ghost's outline and path, to tell models apart. */
  dash?: number[];
}

export interface DrawOptions {
  /** Prediction ghosts, one per ensemble member (default none). */
  ghosts?: readonly Ghost[];
  /** Draw each object's true path up to frame t (default true). */
  showTrails?: boolean;
  /** Draw the impulse arrow at frame 0 (default true). */
  showAction?: boolean;
}

/** Aspect ratio of the world (height / width). */
export const WORLD_ASPECT = WORLD_H / WORLD_W;

const OUTLINE_PX = 2;
const ARROW_PX = 4;
const ARROW_HEAD = 14;

export function makeView(width: number, height: number): View {
  return { width, height, scale: Math.min(width / WORLD_W, height / WORLD_H) };
}

/** World (y up) to view (y down) coordinates, in CSS pixels. */
export function toScreen(view: View, x: number, y: number): [number, number] {
  return [x * view.scale, view.height - y * view.scale];
}

/** View (CSS pixels, y down) to world coordinates (y up). Inverse of toScreen. */
export function toWorld(view: View, sx: number, sy: number): [number, number] {
  return [sx / view.scale, (view.height - sy) / view.scale];
}

/** "#rrggbb" plus a 0-255 alpha as a CSS rgba() string. */
export function withAlpha(hex: string, alpha: number): string {
  const v = Number.parseInt(hex.slice(1), 16);
  return `rgba(${(v >> 16) & 255}, ${(v >> 8) & 255}, ${v & 255}, ${(alpha / 255).toFixed(4)})`;
}

/** Palette colour of an object slot (0..5). */
export function slotColour(slot: number): string {
  return OBJECT_COLOURS[slot % OBJECT_COLOURS.length] ?? OUTLINE_COLOUR;
}

/**
 * Size a canvas for `cssWidth` CSS pixels wide at the world's aspect ratio, with a backing store
 * of devicePixelRatio times that, and return a context already scaled to CSS pixels plus its View.
 */
export function fitCanvas(
  canvas: HTMLCanvasElement,
  cssWidth: number,
  dpr: number = globalThis.devicePixelRatio || 1,
): { ctx: CanvasRenderingContext2D; view: View } {
  const w = Math.max(1, cssWidth);
  const h = w * WORLD_ASPECT;
  const bw = Math.max(1, Math.round(w * dpr));
  const bh = Math.max(1, Math.round(h * dpr));
  if (canvas.width !== bw) canvas.width = bw;
  if (canvas.height !== bh) canvas.height = bh;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D is not available in this browser");
  ctx.setTransform(bw / w, 0, 0, bh / h, 0, 0);
  return { ctx, view: makeView(w, h) };
}

function boxCorners(x: number, y: number, half: number, angle: number): [number, number][] {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const offsets: [number, number][] = [
    [-half, -half],
    [half, -half],
    [half, half],
    [-half, half],
  ];
  return offsets.map(([dx, dy]) => [x + dx * c - dy * s, y + dx * s + dy * c]);
}

function drawShape(
  ctx: CanvasRenderingContext2D,
  view: View,
  obj: SceneObject,
  x: number,
  y: number,
  angle: number,
  fill: string | null,
  stroke: string,
): void {
  const [cx, cy] = toScreen(view, x, y);
  ctx.lineWidth = OUTLINE_PX;
  ctx.lineJoin = "miter";
  ctx.lineCap = "butt";
  if (obj.shape === "box") {
    ctx.beginPath();
    boxCorners(x, y, obj.size, angle).forEach(([px, py], k) => {
      const [sx, sy] = toScreen(view, px, py);
      if (k === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.closePath();
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    ctx.strokeStyle = stroke;
    ctx.stroke();
  } else {
    const r = Math.max(1, obj.size * view.scale);
    if (fill) {
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fillStyle = fill;
      ctx.fill();
    }
    // pygame draws a width-2 circle border inside the radius; inset the stroke to match.
    ctx.beginPath();
    ctx.arc(cx, cy, Math.max(0.5, r - OUTLINE_PX / 2), 0, Math.PI * 2);
    ctx.strokeStyle = stroke;
    ctx.stroke();
    // Radius line: a circle's rotation is otherwise invisible, and spin is part of the state.
    const [ex, ey] = toScreen(
      view,
      x + obj.size * Math.cos(angle),
      y + obj.size * Math.sin(angle),
    );
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(ex, ey);
    ctx.stroke();
  }
}

function drawPath(
  ctx: CanvasRenderingContext2D,
  view: View,
  frames: Frames,
  slot: number,
  upTo: number,
  colour: string,
): void {
  if (upTo < 1) return;
  ctx.beginPath();
  for (let t = 0; t <= upTo; t++) {
    const p = frames[t]?.[slot];
    if (!p) break;
    const [sx, sy] = toScreen(view, p[0], p[1]);
    if (t === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.strokeStyle = colour;
  ctx.lineWidth = OUTLINE_PX;
  ctx.lineJoin = "round";
  ctx.lineCap = "butt";
  ctx.stroke();
}

function drawStatics(ctx: CanvasRenderingContext2D, view: View, statics: StaticSegment[]): void {
  ctx.lineCap = "round";
  ctx.lineWidth = Math.max(2, 2 * STATIC_RADIUS * view.scale);
  for (const s of statics) {
    const [ax, ay] = toScreen(view, s.x1, s.y1);
    const [bx, by] = toScreen(view, s.x2, s.y2);
    ctx.strokeStyle = STATIC_COLOURS[s.kind] ?? OUTLINE_COLOUR;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  }
}

/**
 * Impulse arrow from the pushed object's frame-0 centre; its length grows with the impulse
 * magnitude. Exported so a page can keep the push visible after frame 0 (e.g. faded, from a
 * player's onFrame callback, which runs inside save/restore).
 */
export function drawArrow(ctx: CanvasRenderingContext2D, view: View, scene: Scene): void {
  const action = scene.action;
  if (!action) return;
  const k = scene.objects.findIndex((o) => o.id === action.object_id);
  const obj = scene.objects[k];
  const pose = scene.frames[0]?.[k];
  if (!obj || !pose) return;
  const [x, y] = pose;
  const length = obj.size + 30 + (120 * action.magnitude) / IMPULSE_MAX;
  const c = Math.cos(action.angle);
  const s = Math.sin(action.angle);
  const tipW: [number, number] = [x + length * c, y + length * s];
  const [sx, sy] = toScreen(view, x, y);
  const [tx, ty] = toScreen(view, tipW[0], tipW[1]);
  ctx.strokeStyle = ACTION_COLOUR;
  ctx.fillStyle = ACTION_COLOUR;
  ctx.lineWidth = ARROW_PX;
  ctx.lineCap = "butt";
  ctx.beginPath();
  ctx.moveTo(sx, sy);
  ctx.lineTo(tx, ty);
  ctx.stroke();
  const h = ARROW_HEAD;
  const [lx, ly] = toScreen(view, tipW[0] - h * (c * 0.9 - s * 0.5), tipW[1] - h * (s * 0.9 + c * 0.5));
  const [rx, ry] = toScreen(view, tipW[0] - h * (c * 0.9 + s * 0.5), tipW[1] - h * (s * 0.9 - c * 0.5));
  ctx.beginPath();
  ctx.moveTo(tx, ty);
  ctx.lineTo(lx, ly);
  ctx.lineTo(rx, ry);
  ctx.closePath();
  ctx.fill();
}

/**
 * Render frame `t` of `scene` into `view` (CSS pixels; the context's transform must map CSS
 * pixels to the backing store, as `fitCanvas` sets up). Throws RangeError if t is out of range.
 * A ghost shorter than the scene freezes at its last frame, as in the desktop viewer.
 */
export function drawFrame(
  ctx: CanvasRenderingContext2D,
  view: View,
  scene: Scene,
  t: number,
  options: DrawOptions = {},
): void {
  const nFrames = scene.frames.length;
  if (!Number.isInteger(t) || t < 0 || t >= nFrames) {
    throw new RangeError(`frame ${t} out of range [0, ${nFrames})`);
  }
  const { ghosts = [], showTrails = true, showAction = true } = options;
  const frame = scene.frames[t] ?? [];

  ctx.save();
  ctx.setLineDash([]);
  ctx.fillStyle = BACKGROUND_COLOUR;
  ctx.fillRect(0, 0, view.width, view.height);

  drawStatics(ctx, view, scene.statics);

  if (showTrails) {
    scene.objects.forEach((o, i) => {
      drawPath(ctx, view, scene.frames, i, t, withAlpha(slotColour(o.id), TRAIL_ALPHA));
    });
  }

  for (const ghost of ghosts) {
    const tk = Math.min(t, ghost.frames.length - 1);
    const gFrame = ghost.frames[tk];
    if (!gFrame) continue;
    ctx.setLineDash(ghost.dash ?? []);
    scene.objects.forEach((o, i) => {
      const colour = withAlpha(slotColour(o.id), GHOST_ALPHA);
      drawPath(ctx, view, ghost.frames, i, tk, colour);
      const p = gFrame[i];
      if (p) drawShape(ctx, view, o, p[0], p[1], p[2], null, colour);
    });
    ctx.setLineDash([]);
  }

  scene.objects.forEach((o, i) => {
    const p = frame[i];
    if (p) drawShape(ctx, view, o, p[0], p[1], p[2], slotColour(o.id), OUTLINE_COLOUR);
  });

  if (showAction && t === 0) drawArrow(ctx, view, scene);
  ctx.restore();
}

/**
 * Draw one object of another trajectory as a dashed ghost: its path up to frame t and its
 * outline at frame t (frozen at the last frame if `frames` is shorter). `index` is the object's
 * position in `frames[t]`. Used by the What-if page to overlay the changed object of the other
 * world; call it after drawFrame, e.g. from a player's onFrame callback.
 */
export function drawObjectGhost(
  ctx: CanvasRenderingContext2D,
  view: View,
  obj: SceneObject,
  frames: Frames,
  index: number,
  t: number,
  options: { colour?: string; dash?: number[] } = {},
): void {
  const tk = Math.min(t, frames.length - 1);
  const pose = frames[tk]?.[index];
  if (!pose) return;
  const colour = options.colour ?? OUTLINE_COLOUR;
  ctx.save();
  ctx.setLineDash(options.dash ?? [6, 4]);
  drawPath(ctx, view, frames, index, tk, colour);
  drawShape(ctx, view, obj, pose[0], pose[1], pose[2], null, colour);
  ctx.restore();
}
