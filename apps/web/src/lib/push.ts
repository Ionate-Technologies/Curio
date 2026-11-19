/**
 * Drag-to-push on a player canvas, shared by the Playground and What-if pages.
 *
 *   const off = attachPushDrag(player.canvas, {
 *     scene: () => replay,              // the replay whose frame 0 is being aimed at, or null
 *     view: () => lastView,             // the player's View (from player.onFrame)
 *     clamp: (m) => clampToImpulseRange(m),
 *     onStart: (aim) => ...,            // pointer went down on an object
 *     onMove: (aim) => ...,             // aim changed while dragging (redraw the arrow)
 *     onRelease: (aim) => ...,          // released far enough out: run this push
 *     onMiss: (reason) => ...,          // "no-object" | "too-short": show a hint
 *   });
 *
 * The aim is the direction from the object's centre to the pointer; the strength is the inverse
 * of the renderer's arrow length (object size + 30 + 120 * magnitude / IMPULSE_MAX), so the
 * arrow tip follows the pointer until the strength reaches its limit.
 */

import { IMPULSE_MAX } from "./palette";
import { toWorld, type View } from "./render";
import type { ReplayV1 } from "./replay";

export interface Aim {
  /** Index into replay.objects. */
  index: number;
  /** Radians, counter-clockwise from +x. */
  angle: number;
  magnitude: number;
}

/** Names of the palette colours by slot, for text that refers to an object. */
export const COLOUR_NAMES: readonly string[] = ["orange", "blue", "green", "pink", "yellow", "violet"];

/** "Object 3 (green box)" for slot 2: objects are numbered from 1 on every page. */
export function objectName(slot: number, shape: string): string {
  return `Object ${slot + 1} (${COLOUR_NAMES[slot] ?? "grey"} ${shape})`;
}

/** Whole degrees in [0, 360) of an angle in radians. */
export function degrees(rad: number): number {
  const d = Math.round((rad * 180) / Math.PI) % 360;
  return d < 0 ? d + 360 : d;
}

/** Extra hit radius for starting a drag, in CSS pixels (fingers are imprecise). */
export const HIT_SLOP_PX = 12;

/** Index of the object under world point (x, y) at frame 0, or -1. */
export function hitTest(replay: ReplayV1, view: View, x: number, y: number): number {
  const slop = HIT_SLOP_PX / view.scale;
  let best = -1;
  let bestDist = Infinity;
  replay.objects.forEach((o, i) => {
    const p = replay.frames[0]?.[i];
    if (!p) return;
    const dx = x - p[0];
    const dy = y - p[1];
    let inside: boolean;
    if (o.shape === "circle") {
      inside = Math.hypot(dx, dy) <= o.size + slop;
    } else {
      const c = Math.cos(-p[2]);
      const s = Math.sin(-p[2]);
      const lx = dx * c - dy * s;
      const ly = dx * s + dy * c;
      inside = Math.abs(lx) <= o.size + slop && Math.abs(ly) <= o.size + slop;
    }
    const d = Math.hypot(dx, dy);
    if (inside && d < bestDist) {
      best = i;
      bestDist = d;
    }
  });
  return best;
}

/** Aim of object `index` towards world point (x, y); null while the point is inside the object. */
export function aimTowards(
  replay: ReplayV1,
  index: number,
  x: number,
  y: number,
  clamp: (m: number) => number,
): Aim | null {
  const obj = replay.objects[index];
  const p = replay.frames[0]?.[index];
  if (!obj || !p) return null;
  const dx = x - p[0];
  const dy = y - p[1];
  const length = Math.hypot(dx, dy);
  if (length <= obj.size) return null;
  return {
    index,
    angle: Math.atan2(dy, dx),
    magnitude: clamp(((length - obj.size - 30) / 120) * IMPULSE_MAX),
  };
}

export interface PushDragOptions {
  scene(): ReplayV1 | null;
  view(): View | null;
  clamp(m: number): number;
  /** Return false to ignore pointer input (e.g. while nothing can be run). */
  enabled?(): boolean;
  onStart(index: number): void;
  onMove(aim: Aim): void;
  onRelease(aim: Aim): void;
  onMiss(reason: "no-object" | "too-short"): void;
}

/** Wire pointer events on `canvas`; returns a function that removes them. */
export function attachPushDrag(canvas: HTMLCanvasElement, opts: PushDragOptions): () => void {
  let drag: { pointerId: number; index: number; aim: Aim | null } | null = null;
  canvas.style.touchAction = "none"; // the canvas is a drag surface: no scrolling or zooming
  canvas.style.cursor = "crosshair";

  function worldPoint(e: PointerEvent): [number, number] | null {
    const view = opts.view();
    if (!view) return null;
    const rect = canvas.getBoundingClientRect();
    return toWorld(view, e.clientX - rect.left, e.clientY - rect.top);
  }

  function down(e: PointerEvent): void {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    if (opts.enabled && !opts.enabled()) return;
    const scene = opts.scene();
    const view = opts.view();
    const point = worldPoint(e);
    if (!scene || !view || !point) return;
    const i = hitTest(scene, view, point[0], point[1]);
    if (i < 0) {
      opts.onMiss("no-object");
      return;
    }
    e.preventDefault();
    drag = { pointerId: e.pointerId, index: i, aim: null };
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch {
      // No capture (e.g. the pointer is already gone); moves over the canvas still work.
    }
    opts.onStart(i);
  }

  function move(e: PointerEvent): void {
    if (!drag || e.pointerId !== drag.pointerId) return;
    const scene = opts.scene();
    const point = worldPoint(e);
    if (!scene || !point) return;
    const aim = aimTowards(scene, drag.index, point[0], point[1], opts.clamp);
    if (aim) {
      drag.aim = aim;
      opts.onMove(aim);
    }
  }

  function end(e: PointerEvent, cancelled: boolean): void {
    if (!drag || e.pointerId !== drag.pointerId) return;
    const current = drag;
    drag = null;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    if (cancelled) return;
    const scene = opts.scene();
    const point = worldPoint(e);
    const aim =
      (scene && point && aimTowards(scene, current.index, point[0], point[1], opts.clamp)) ||
      current.aim;
    if (!aim) {
      opts.onMiss("too-short");
      return;
    }
    opts.onRelease(aim);
  }

  const onUp = (e: PointerEvent) => end(e, false);
  const onCancel = (e: PointerEvent) => end(e, true);
  canvas.addEventListener("pointerdown", down);
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onCancel);
  return () => {
    canvas.removeEventListener("pointerdown", down);
    canvas.removeEventListener("pointermove", move);
    canvas.removeEventListener("pointerup", onUp);
    canvas.removeEventListener("pointercancel", onCancel);
  };
}
