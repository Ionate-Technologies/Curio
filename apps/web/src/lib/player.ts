/**
 * ReplayPlayer: canvas playback of a replay, with controls. Pair with
 * src/components/ReplayPlayer.astro, which renders the markup; this module upgrades it.
 *
 * ---------------------------------------------------------------------------------------------
 * PROGRAMMATIC API
 *
 * Include a player in a page:
 *
 *   ---
 *   import ReplayPlayer from "../components/ReplayPlayer.astro";
 *   ---
 *   <ReplayPlayer id="tvc-player" label="Scene 3: true motion and model ghosts" />
 *
 * Props: id (required, unique on the page), label (accessible name of the canvas),
 * src? (site-relative replay path, e.g. "replays/train-3.json", loaded automatically),
 * indexEntry? ("first" or a replay id: loaded from replays/index.json automatically),
 * autoplay? (default true; ignored when the visitor prefers reduced motion), loop? (default
 * false), showTrails? (default true), showAction? (default true), and a default slot rendered
 * as the figure caption. Without src or indexEntry the player shows "Loading..." until your
 * script calls setReplay.
 *
 * Get the API from a page script:
 *
 *   <script>
 *     import { getPlayer } from "../lib/player";
 *     import { loadReplay } from "../lib/replay";
 *     const player = await getPlayer("tvc-player");          // id or the element itself
 *     player.setReplay(await loadReplay("replays/train-3.json"));
 *     player.setGhosts([{ frames: member0 }, { frames: member1, dash: [4, 3] }]);
 *     const off = player.onFrame(({ frame, count, ctx, view }) => { ... });
 *   </script>
 *
 * getPlayer(target: string | HTMLElement): Promise<PlayerApi>
 *   Resolves once the <curio-player> element with that id is upgraded. Rejects if no such
 *   element exists.
 *
 * interface PlayerApi {
 *   setReplay(replay: ReplayV1 | null, opts?: { frame?: number; autoplay?: boolean }): void
 *     Show a (validated) replay. Clears ghosts. Starts at opts.frame (default 0). Plays if
 *     opts.autoplay (default: the element's autoplay setting) and reduced motion is not
 *     preferred. null clears the canvas and shows the loading message.
 *   getReplay(): ReplayV1 | null
 *   setGhosts(ghosts: readonly Ghost[]): void
 *     Ghost = { frames: Frames; dash?: number[] } (see render.ts); one entry per ensemble
 *     member, each [T][n][x, y, angle] aligned with the replay. Throws if a ghost's object count
 *     differs from the replay's. [] removes ghosts. Redraws immediately.
 *   setOptions(opts: { showTrails?: boolean; showAction?: boolean; loop?: boolean }): void
 *   setFrame(t: number): void
 *     Jump to frame t (clamped to [0, count-1]); does not change play/pause state.
 *   getFrame(): number
 *   frameCount(): number               0 when no replay is set
 *   play(): void                        from the last frame, restarts at frame 0
 *   pause(): void
 *   toggle(): void
 *   restart(): void                     frame 0, keeps play/pause state
 *   isPlaying(): boolean                the visitor's intent; playback is also suspended while
 *                                       the tab is hidden or the player is off screen
 *   setMessage(text: string | null, kind?: "info" | "error"): void
 *     Visible message over the canvas (e.g. a load error); null hides it.
 *   onFrame(cb: (info: FrameInfo) => void): () => void
 *     Called after every redraw (frame change, resize, ghost change), so a page can sync a
 *     readout or draw extra marks on top. FrameInfo = { frame, count, playing, ctx, view }:
 *     ctx is already transformed to CSS pixels and view gives the size and world scale
 *     (use toScreen/toWorld from render.ts). Returns an unsubscribe function.
 *   redraw(): void
 *   readonly canvas: HTMLCanvasElement
 *   readonly element: HTMLElement       the <curio-player> element
 * }
 *
 * Events: the element also dispatches a "curio:frame" CustomEvent (detail: { frame, count })
 * after each redraw, and "curio:error" (detail: { message }) when auto-loading fails.
 *
 * Behaviour: a fixed frame clock at the replay's meta.fps (60 Hz) advanced by elapsed time, so
 * high-refresh screens play in real time. Keyboard when the player has focus: Space play/pause,
 * Left/Right step one frame, Shift+Left/Right step 10, Home restart. Dragging the scrubber
 * pauses playback.
 * ---------------------------------------------------------------------------------------------
 */

import { BACKGROUND_COLOUR, FPS } from "./palette";
import { fitCanvas, type Ghost, type View, drawFrame } from "./render";
import { DataFormatError, loadReplay, loadReplayIndex, type ReplayV1 } from "./replay";

export interface FrameInfo {
  frame: number;
  count: number;
  playing: boolean;
  ctx: CanvasRenderingContext2D;
  view: View;
}

export interface PlayerApi {
  setReplay(replay: ReplayV1 | null, opts?: { frame?: number; autoplay?: boolean }): void;
  getReplay(): ReplayV1 | null;
  setGhosts(ghosts: readonly Ghost[]): void;
  setOptions(opts: { showTrails?: boolean; showAction?: boolean; loop?: boolean }): void;
  setFrame(t: number): void;
  getFrame(): number;
  frameCount(): number;
  play(): void;
  pause(): void;
  toggle(): void;
  restart(): void;
  isPlaying(): boolean;
  setMessage(text: string | null, kind?: "info" | "error"): void;
  onFrame(cb: (info: FrameInfo) => void): () => void;
  redraw(): void;
  readonly canvas: HTMLCanvasElement;
  readonly element: HTMLElement;
}

const TAG = "curio-player";
/** Longest wall-clock gap counted in one tick, so a stalled tab does not jump far ahead. */
const MAX_STEP_MS = 250;
/** Pause at the last frame before looping, so the end state is visible. */
const LOOP_HOLD_MS = 1200;

function need<T extends Element>(root: Element, selector: string): T {
  const el = root.querySelector<T>(selector);
  if (!el) throw new Error(`<${TAG}> is missing ${selector}; render it with ReplayPlayer.astro`);
  return el;
}

function prefersReducedMotion(): boolean {
  return globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
}

class Player implements PlayerApi {
  readonly canvas: HTMLCanvasElement;
  readonly element: HTMLElement;
  private readonly stage: HTMLElement;
  private readonly playBtn: HTMLButtonElement;
  private readonly restartBtn: HTMLButtonElement;
  private readonly scrubber: HTMLInputElement;
  private readonly counter: HTMLElement;
  private readonly message: HTMLElement;

  private replay: ReplayV1 | null = null;
  private ghosts: readonly Ghost[] = [];
  private frame = 0;
  private playing = false;
  private loop = false;
  private autoplay = true;
  private showTrails = true;
  private showAction = true;

  private hiddenTab = false;
  private offscreen = false;
  private rafId = 0;
  private lastTime: number | null = null;
  private accMs = 0;
  private holdMs = 0;
  private cssWidth = 0;
  private listeners = new Set<(info: FrameInfo) => void>();

  constructor(element: HTMLElement) {
    this.element = element;
    this.canvas = need<HTMLCanvasElement>(element, "canvas");
    this.stage = need<HTMLElement>(element, ".player__stage");
    this.playBtn = need<HTMLButtonElement>(element, "[data-player-play]");
    this.restartBtn = need<HTMLButtonElement>(element, "[data-player-restart]");
    this.scrubber = need<HTMLInputElement>(element, "[data-player-scrubber]");
    this.counter = need<HTMLElement>(element, "[data-player-counter]");
    this.message = need<HTMLElement>(element, "[data-player-message]");

    const d = element.dataset;
    this.autoplay = d.autoplay !== "false";
    this.loop = d.loop === "true";
    this.showTrails = d.showTrails !== "false";
    this.showAction = d.showAction !== "false";

    this.playBtn.addEventListener("click", () => this.toggle());
    this.restartBtn.addEventListener("click", () => this.restart());
    this.scrubber.addEventListener("input", () => {
      this.pause();
      this.setFrame(Number(this.scrubber.value));
    });
    element.addEventListener("keydown", (e) => this.onKey(e));

    new ResizeObserver(() => this.resize()).observe(this.stage);
    new IntersectionObserver((entries) => {
      for (const entry of entries) this.offscreen = !entry.isIntersecting;
      this.schedule();
    }).observe(this.stage);
    document.addEventListener("visibilitychange", () => {
      this.hiddenTab = document.visibilityState === "hidden";
      this.schedule();
    });
    globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").addEventListener("change", (e) => {
      if (e.matches) this.pause();
    });

    this.syncControls();
    this.resize();
  }

  // --- Public API ----------------------------------------------------------------------------

  setReplay(replay: ReplayV1 | null, opts: { frame?: number; autoplay?: boolean } = {}): void {
    this.pause();
    this.replay = replay;
    this.ghosts = [];
    this.accMs = 0;
    this.holdMs = 0;
    if (!replay) {
      this.frame = 0;
      this.setMessage("Loading...");
      this.syncControls();
      this.redraw();
      return;
    }
    this.setMessage(null);
    this.frame = this.clamp(opts.frame ?? 0);
    this.syncControls();
    this.redraw();
    if ((opts.autoplay ?? this.autoplay) && !prefersReducedMotion()) this.play();
  }

  getReplay(): ReplayV1 | null {
    return this.replay;
  }

  setGhosts(ghosts: readonly Ghost[]): void {
    const n = this.replay?.objects.length;
    ghosts.forEach((g, k) => {
      if (g.frames.length < 1) throw new Error(`ghost ${k} has no frames`);
      const m = g.frames[0]?.length;
      if (n !== undefined && m !== n) {
        throw new Error(`ghost ${k} has ${m} objects, the replay has ${n}`);
      }
    });
    this.ghosts = ghosts;
    this.redraw();
  }

  setOptions(opts: { showTrails?: boolean; showAction?: boolean; loop?: boolean }): void {
    if (opts.showTrails !== undefined) this.showTrails = opts.showTrails;
    if (opts.showAction !== undefined) this.showAction = opts.showAction;
    if (opts.loop !== undefined) this.loop = opts.loop;
    this.redraw();
  }

  setFrame(t: number): void {
    const next = this.clamp(t);
    this.holdMs = 0;
    if (next === this.frame) {
      this.syncControls();
      return;
    }
    this.frame = next;
    this.syncControls();
    this.redraw();
  }

  getFrame(): number {
    return this.frame;
  }

  frameCount(): number {
    return this.replay?.frames.length ?? 0;
  }

  play(): void {
    if (!this.replay || this.playing) return;
    if (this.frame >= this.frameCount() - 1) this.setFrame(0);
    this.playing = true;
    this.lastTime = null;
    this.accMs = 0;
    this.syncControls();
    this.schedule();
  }

  pause(): void {
    if (!this.playing) return;
    this.playing = false;
    this.syncControls();
    this.schedule();
  }

  toggle(): void {
    if (this.playing) this.pause();
    else this.play();
  }

  restart(): void {
    this.accMs = 0;
    this.setFrame(0);
  }

  isPlaying(): boolean {
    return this.playing;
  }

  setMessage(text: string | null, kind: "info" | "error" = "info"): void {
    this.message.hidden = text === null;
    this.message.textContent = text ?? "";
    this.message.dataset.kind = kind;
    this.message.setAttribute("role", kind === "error" ? "alert" : "status");
  }

  onFrame(cb: (info: FrameInfo) => void): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  redraw(): void {
    if (this.cssWidth <= 0) return;
    const { ctx, view } = fitCanvas(this.canvas, this.cssWidth);
    if (this.replay) {
      drawFrame(ctx, view, this.replay, this.frame, {
        ghosts: this.ghosts,
        showTrails: this.showTrails,
        showAction: this.showAction,
      });
    } else {
      drawEmpty(ctx, view);
    }
    const info: FrameInfo = {
      frame: this.frame,
      count: this.frameCount(),
      playing: this.playing,
      ctx,
      view,
    };
    for (const cb of this.listeners) {
      ctx.save();
      try {
        cb(info);
      } finally {
        ctx.restore();
      }
    }
    this.element.dispatchEvent(
      new CustomEvent("curio:frame", { detail: { frame: info.frame, count: info.count } }),
    );
  }

  // --- Internals -----------------------------------------------------------------------------

  private clamp(t: number): number {
    const n = this.frameCount();
    if (n === 0 || !Number.isFinite(t)) return 0;
    return Math.min(n - 1, Math.max(0, Math.round(t)));
  }

  private fps(): number {
    return this.replay?.meta.fps ?? FPS;
  }

  private resize(): void {
    const w = this.stage.clientWidth;
    if (w <= 0 || w === this.cssWidth) return;
    this.cssWidth = w;
    this.redraw();
  }

  private syncControls(): void {
    const n = this.frameCount();
    const last = Math.max(0, n - 1);
    this.scrubber.max = String(last);
    this.scrubber.value = String(this.frame);
    this.scrubber.disabled = n === 0;
    this.scrubber.setAttribute("aria-valuetext", n ? `Frame ${this.frame} of ${last}` : "No replay");
    this.counter.textContent = n
      ? `${String(this.frame).padStart(String(last).length, "0")} / ${last}`
      : "-- / --";
    this.playBtn.disabled = n === 0;
    this.restartBtn.disabled = n === 0;
    this.playBtn.textContent = this.playing ? "Pause" : "Play";
    this.playBtn.setAttribute("aria-pressed", String(this.playing));
    this.element.dataset.playing = String(this.playing);
  }

  private onKey(e: KeyboardEvent): void {
    const target = e.target as HTMLElement | null;
    // Let buttons and the scrubber handle their own keys natively.
    if (target && target !== this.element && target.matches("button, input")) return;
    if (!this.replay) return;
    const step = e.shiftKey ? 10 : 1;
    switch (e.key) {
      case " ":
      case "Spacebar":
        this.toggle();
        break;
      case "ArrowRight":
        this.pause();
        this.setFrame(this.frame + step);
        break;
      case "ArrowLeft":
        this.pause();
        this.setFrame(this.frame - step);
        break;
      case "Home":
        this.restart();
        break;
      default:
        return;
    }
    e.preventDefault();
  }

  /** Run the animation loop only while playing, visible and on screen. */
  private schedule(): void {
    const active = this.playing && !this.hiddenTab && !this.offscreen;
    if (active && this.rafId === 0) {
      this.lastTime = null;
      this.rafId = requestAnimationFrame((now) => this.tick(now));
    } else if (!active && this.rafId !== 0) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
  }

  private tick(now: number): void {
    this.rafId = 0;
    if (!this.playing || this.hiddenTab || this.offscreen) return;
    const elapsed = this.lastTime === null ? 0 : Math.min(MAX_STEP_MS, now - this.lastTime);
    this.lastTime = now;
    const last = this.frameCount() - 1;
    const frameMs = 1000 / this.fps();

    if (this.frame >= last) {
      if (!this.loop) {
        this.pause();
        return;
      }
      this.holdMs += elapsed;
      if (this.holdMs >= LOOP_HOLD_MS) {
        this.holdMs = 0;
        this.accMs = 0;
        this.setFrame(0);
      }
    } else {
      this.accMs += elapsed;
      const steps = Math.floor(this.accMs / frameMs);
      if (steps > 0) {
        this.accMs -= steps * frameMs;
        this.setFrame(Math.min(last, this.frame + steps));
      }
    }
    this.rafId = requestAnimationFrame((t) => this.tick(t));
  }
}

function drawEmpty(ctx: CanvasRenderingContext2D, view: View): void {
  ctx.save();
  ctx.fillStyle = BACKGROUND_COLOUR;
  ctx.fillRect(0, 0, view.width, view.height);
  ctx.restore();
}

/** Auto-load from data-src or data-index-entry, showing a visible message on failure. */
async function autoload(el: CurioPlayerElement, api: PlayerApi): Promise<void> {
  const { src, indexEntry } = el.dataset;
  if (!src && !indexEntry) {
    api.setMessage("Loading...");
    return;
  }
  api.setMessage("Loading replay...");
  try {
    let path = src;
    if (!path && indexEntry) {
      const index = await loadReplayIndex();
      const entry =
        indexEntry === "first" ? index.replays[0] : index.replays.find((r) => r.id === indexEntry);
      if (!entry) {
        throw new DataFormatError(
          "replays/index.json",
          indexEntry === "first" ? "lists no replays" : `has no replay with id "${indexEntry}"`,
        );
      }
      path = entry.file;
    }
    if (!path) return;
    api.setReplay(await loadReplay(path));
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    api.setMessage(`The replay could not be loaded. ${message}`, "error");
    el.dispatchEvent(new CustomEvent("curio:error", { detail: { message } }));
  }
}

export class CurioPlayerElement extends HTMLElement {
  private api: Player | null = null;
  private started = false;

  /** The player API; available after the element is connected. */
  get player(): PlayerApi {
    if (!this.api) this.api = new Player(this);
    return this.api;
  }

  connectedCallback(): void {
    if (this.started) return;
    this.started = true;
    void autoload(this, this.player);
  }
}

if (typeof customElements !== "undefined" && !customElements.get(TAG)) {
  customElements.define(TAG, CurioPlayerElement);
}

/** Resolve the API of a <curio-player> (by id or element) once it is upgraded. */
export async function getPlayer(target: string | HTMLElement): Promise<PlayerApi> {
  const el = typeof target === "string" ? document.getElementById(target) : target;
  if (!el || el.localName !== TAG) {
    throw new Error(`no <${TAG}> element ${typeof target === "string" ? `with id "${target}"` : ""}`);
  }
  await customElements.whenDefined(TAG);
  return (el as CurioPlayerElement).player;
}
