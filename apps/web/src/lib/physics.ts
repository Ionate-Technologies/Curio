/**
 * Live physics in the browser: Curio's own environment code running on Pymunk inside Pyodide,
 * in a Web Worker (src/lib/physics.worker.ts) so the page never freezes while Python loads or
 * simulates.
 *
 * Nothing is downloaded until a page calls `loadPhysics()`. The worker then loads, in order
 * (each step is reported through `onPhysicsStatus`):
 *   1. the Pyodide runtime from jsDelivr, at the exact version in public/py/manifest.json;
 *   2. numpy and micropip (built into Pyodide);
 *   3. pymunk at the exact pin used for training, from PyPI via micropip (PyPI ships wasm
 *      wheels); any other pymunk version is a failure;
 *   4. the copied `curio` package and public/py/curio_web.py (listed in the manifest with
 *      SHA-256 hashes, which are checked) written into Pyodide's file system.
 * The page and the worker exchange plain JSON-like messages (src/lib/physics-protocol.ts); no
 * SharedArrayBuffer and no cross-origin-isolation headers are needed, so any static host works.
 * If a step fails (offline, CDN blocked, a step stalls for two minutes) the state becomes
 * "failed" with a readable error, and calling loadPhysics() again starts a fresh worker.
 *
 * The manifest and the copied modules are produced by `uv run python scripts/export_web_env.py`.
 * Browser results can differ from desktop runs in the last floating-point bits (different math
 * libraries); see scripts/check_pyodide.md. Published numbers always come from desktop eval runs.
 *
 * API:
 *   loadWebEnvManifest(): Promise<WebEnvManifest>
 *                                    public/py/manifest.json (a few KB): presets, impulse range,
 *                                    world size and pinned versions, usable before the runtime
 *                                    is loaded; validated, fetched once
 *   physicsSteps(manifest)           labelled loading steps, for a progress list
 *   physicsStatus(): PhysicsStatus   current state (with versions and load time once ready)
 *   onPhysicsStatus(cb): () => void  subscribe to state changes (called once immediately)
 *   loadPhysics(): Promise<Physics>  start (or join) loading; after a failure, calling it again
 *                                    retries
 *   Physics.simulate(seed, preset, action, options?) -> Promise<ReplayV1>
 *     action: null (no push), "default" (the dataset's push for this seed), or a PushAction.
 *     options.hidden: include the hidden properties (default false).
 *     options.override: { object_id, property, value } replaces one hidden property of one
 *     object before the run (the What-if page). The replay always has velocities.
 *   Physics.lastRunMs                time of the last Python simulate call, in the worker
 */

import type { PropertyOverride, WorkerToMain, MainToWorker } from "./physics-protocol";
import { DataFormatError, fetchJson, parseReplay, type ReplayV1, siteUrl } from "./replay";

export type { HiddenProperty, PropertyOverride } from "./physics-protocol";

// --- Manifest --------------------------------------------------------------------------------
export interface PresetRanges {
  mass: [number, number];
  friction: [number, number];
  elasticity: [number, number];
  n_objects: [number, number];
  size: [number, number];
  n_ramps: [number, number];
  ramp_angle_deg: [number, number];
}

export interface PhysicsEnv {
  impulse_range: [number, number];
  world: [number, number];
  n_frames: number;
  frame_dt: number;
  max_objects: number;
  presets: Record<string, PresetRanges>;
}

export interface ManifestFile {
  path: string;
  bytes: number;
  sha256: string;
}

export interface WebEnvManifest {
  version: 1;
  pyodide: { version: string; index_url: string };
  packages: { pyodide: string[]; micropip: string[] };
  pymunk_version: string;
  entry: string;
  modules: string[];
  files: ManifestFile[];
  env: PhysicsEnv;
}

const MANIFEST_PATH = "py/manifest.json";

function checkManifest(m: unknown): WebEnvManifest {
  const r = m as Partial<WebEnvManifest> | null;
  if (r?.version !== 1) {
    throw new DataFormatError(
      MANIFEST_PATH,
      `unsupported version ${JSON.stringify(r?.version)} (this site reads version 1 only)`,
    );
  }
  const env = r.env;
  const ok =
    typeof r.pyodide?.index_url === "string" &&
    typeof r.pyodide.version === "string" &&
    Array.isArray(r.packages?.pyodide) &&
    Array.isArray(r.packages.micropip) &&
    typeof r.pymunk_version === "string" &&
    typeof r.entry === "string" &&
    Array.isArray(r.files) &&
    r.files.every((f) => typeof f.path === "string" && typeof f.sha256 === "string") &&
    !!env &&
    Array.isArray(env.impulse_range) &&
    env.impulse_range.length === 2 &&
    env.impulse_range.every((v) => typeof v === "number" && Number.isFinite(v)) &&
    Array.isArray(env.world) &&
    typeof env.presets === "object" &&
    env.presets !== null &&
    Object.keys(env.presets).length > 0;
  if (!ok) throw new DataFormatError(MANIFEST_PATH, "is malformed; re-run scripts/export_web_env.py");
  return r as WebEnvManifest;
}

let manifestPromise: Promise<WebEnvManifest> | null = null;

/** The web environment manifest (fetched once). Rejects with a DataFormatError. */
export function loadWebEnvManifest(): Promise<WebEnvManifest> {
  if (!manifestPromise) {
    manifestPromise = fetchJson(MANIFEST_PATH)
      .then(checkManifest)
      .catch((e: unknown) => {
        manifestPromise = null;
        throw e;
      });
  }
  return manifestPromise;
}

// --- Status ----------------------------------------------------------------------------------

export type PhysicsState =
  | "idle"
  | "loading-runtime"
  | "loading-packages"
  | "installing-pymunk"
  | "loading-curio"
  | "ready"
  | "failed";

/** Loading steps in order, labelled with the pinned versions (for a progress list). */
export function physicsSteps(m: WebEnvManifest): { state: PhysicsState; label: string }[] {
  return [
    { state: "loading-runtime", label: `Python runtime (Pyodide ${m.pyodide.version})` },
    { state: "loading-packages", label: m.packages.pyodide.join(" and ") },
    { state: "installing-pymunk", label: `Physics engine (pymunk ${m.pymunk_version})` },
    { state: "loading-curio", label: "Curio's environment code" },
  ];
}

export interface PhysicsStatus {
  state: PhysicsState;
  /** The step that failed, when state is "failed". */
  failedAt?: PhysicsState;
  /** Human-readable error, when state is "failed". */
  error?: string;
  /** True when the browser itself cannot run live physics, so retrying cannot help. */
  unsupported?: boolean;
  /** Versions reported by the loaded runtime, when state is "ready". */
  versions?: { python: string; numpy: string; pymunk: string; chipmunk: string };
  /** Wall-clock time from loadPhysics() to ready, in ms, when state is "ready". */
  loadMs?: number;
}

let status: PhysicsStatus = { state: "idle" };
const listeners = new Set<(s: PhysicsStatus) => void>();

function setStatus(next: PhysicsStatus): void {
  status = next;
  for (const cb of listeners) cb(status);
}

export function physicsStatus(): PhysicsStatus {
  return status;
}

export function onPhysicsStatus(cb: (s: PhysicsStatus) => void): () => void {
  listeners.add(cb);
  cb(status);
  return () => listeners.delete(cb);
}

// --- Public API ------------------------------------------------------------------------------

export interface PushAction {
  /** Index of the pushed object in `objects` (its slot id). */
  object_id: number;
  /** Direction in radians, counter-clockwise from +x (world, y up). */
  angle: number;
  /** Impulse magnitude; clamped to the manifest's env.impulse_range by the simulator. */
  magnitude: number;
}

export interface SimulateOptions {
  /** Include the hidden properties (mass, friction, elasticity) in the replay. */
  hidden?: boolean;
  /** Replace one hidden property of one object before the run. */
  override?: PropertyOverride | null;
}

export interface Physics {
  simulate(
    seed: number,
    preset: string,
    action: PushAction | "default" | null,
    options?: SimulateOptions,
  ): Promise<ReplayV1>;
  /** Time of the last Python simulate call in the worker, in ms (0 before the first). */
  readonly lastRunMs: number;
}

interface Pending {
  resolve: (r: { json: string; ms: number }) => void;
  reject: (e: Error) => void;
}

let loading: Promise<Physics> | null = null;
let worker: Worker | null = null;

/** Start loading live physics (once); resolves when simulate() can be called. */
export function loadPhysics(): Promise<Physics> {
  if (!loading) {
    loading = load().catch((e: unknown) => {
      loading = null; // allow a retry with a fresh worker
      worker?.terminate();
      worker = null;
      throw e;
    });
  }
  return loading;
}

function fail(failedAt: PhysicsState, error: string, unsupported = false): Error {
  setStatus(unsupported ? { state: "failed", failedAt, error, unsupported } : { state: "failed", failedAt, error });
  return new Error(error);
}

/**
 * Why this browser cannot run live physics, or null when it can. Checked before anything is
 * downloaded, so the page can say so plainly instead of failing midway: the runtime needs
 * WebAssembly (turned off, for example, by Safari's Lockdown Mode) and Web Workers. Module
 * workers (Chrome 80, Safari 15, Firefox 114 and later) are checked when the worker starts.
 */
export function physicsUnsupported(): string | null {
  if (typeof WebAssembly !== "object" || WebAssembly === null) {
    return "this browser has WebAssembly turned off or does not support it (Safari's Lockdown Mode turns it off), and the Python runtime needs it";
  }
  if (typeof Worker === "undefined") return "this browser cannot run Web Workers, which live physics needs";
  return null;
}

const NO_MODULE_WORKERS =
  "this browser cannot run module Web Workers, which live physics needs (Firefox 114, Safari 15, Chrome 80 or later)";

/**
 * Whether this browser runs module Web Workers. One without them ignores the `type` option
 * without reading it, and the physics worker would then fail later with an unclear error. The
 * probe is a one-line worker from a blob URL; it is stopped once its script has run, so no
 * request is left open.
 */
async function moduleWorkersSupported(): Promise<boolean> {
  let readsType = false;
  const options = {
    get type(): WorkerType {
      readsType = true;
      return "module";
    },
  };
  let url: string | null = null;
  let probe: Worker | null = null;
  try {
    url = URL.createObjectURL(new Blob(["postMessage(0)"], { type: "text/javascript" }));
    probe = new Worker(url, options);
  } catch {
    // Construction can fail for unrelated reasons (e.g. a strict content security policy); the
    // option is read before that, and only whether it was read matters here.
  }
  if (probe) {
    const p = probe;
    await new Promise<void>((done) => {
      const timer = setTimeout(done, 2_000);
      p.onmessage = () => {
        clearTimeout(timer);
        done();
      };
      p.onerror = (e) => {
        e.preventDefault();
        clearTimeout(timer);
        done();
      };
    });
    p.terminate();
  }
  if (url) URL.revokeObjectURL(url);
  return readsType;
}

async function load(): Promise<Physics> {
  const t0 = performance.now();
  const unsupported = physicsUnsupported();
  if (unsupported) throw fail("loading-runtime", unsupported, true);
  let manifest: WebEnvManifest;
  try {
    manifest = await loadWebEnvManifest();
  } catch (e) {
    throw fail("loading-runtime", e instanceof Error ? e.message : String(e));
  }

  setStatus({ state: "loading-runtime" });
  if (!(await moduleWorkersSupported())) throw fail("loading-runtime", NO_MODULE_WORKERS, true);
  let w: Worker;
  try {
    w = new Worker(new URL("./physics.worker.ts", import.meta.url), {
      type: "module",
      name: "curio-physics",
    });
  } catch (e) {
    throw fail(
      "loading-runtime",
      `this browser cannot start the physics worker (${e instanceof Error ? e.message : String(e)})`,
      true,
    );
  }
  worker = w;

  const pending = new Map<number, Pending>();
  let nextId = 1;
  let lastRunMs = 0;
  let settle: { resolve: () => void; reject: (e: Error) => void } | null = null;
  const readyPromise = new Promise<void>((resolve, reject) => {
    settle = { resolve, reject };
  });

  const failAll = (error: string): void => {
    for (const p of pending.values()) p.reject(new Error(error));
    pending.clear();
  };

  w.addEventListener("message", (e: MessageEvent<WorkerToMain>) => {
    const msg = e.data;
    if (msg.type === "status") {
      if (msg.status.state === "ready") {
        setStatus({ ...msg.status, loadMs: Math.round(performance.now() - t0) });
        settle?.resolve();
      } else {
        setStatus(msg.status);
        if (msg.status.state === "failed") {
          const error = msg.status.error ?? "unknown error";
          failAll(error);
          settle?.reject(new Error(error));
        }
      }
      return;
    }
    const p = pending.get(msg.id);
    if (!p) return;
    pending.delete(msg.id);
    if (msg.ok) p.resolve({ json: msg.json, ms: msg.ms });
    else p.reject(new Error(msg.error));
  });
  w.addEventListener("error", (e: ErrorEvent) => {
    e.preventDefault();
    const error = `the physics worker stopped (${e.message || "it could not be loaded"})`;
    const at = status.state === "failed" || status.state === "ready" ? "loading-runtime" : status.state;
    if (status.state !== "failed") setStatus({ state: "failed", failedAt: at, error });
    failAll(error);
    settle?.reject(new Error(error));
    if (worker === w) {
      // Also after a crash once ready: the next loadPhysics() starts a fresh worker.
      w.terminate();
      worker = null;
      loading = null;
    }
  });

  const init: MainToWorker = {
    type: "init",
    manifest,
    pyBase: new URL(siteUrl("py/"), globalThis.location.href).href,
  };
  w.postMessage(init);
  await readyPromise;

  const physics: Physics = {
    get lastRunMs() {
      return lastRunMs;
    },
    async simulate(seed, preset, action, options = {}) {
      const id = nextId++;
      const result = await new Promise<{ json: string; ms: number }>((resolve, reject) => {
        if (worker !== w) {
          reject(new Error("live physics is not running"));
          return;
        }
        pending.set(id, { resolve, reject });
        const msg: MainToWorker = {
          type: "simulate",
          id,
          request: {
            seed,
            preset,
            action,
            hidden: options.hidden ?? false,
            override: options.override ?? null,
          },
        };
        w.postMessage(msg);
      });
      lastRunMs = result.ms;
      return parseReplay(JSON.parse(result.json) as unknown, `live simulation (seed ${seed}, ${preset})`);
    },
  };
  return physics;
}
