/**
 * Live physics in the browser: Curio's own environment code running on Pymunk inside Pyodide.
 *
 * Nothing is downloaded until a page calls `loadPhysics()` (the Playground calls it only when
 * the visitor asks for live physics). The loader then:
 *   1. loads the Pyodide runtime from jsDelivr, at the exact version in public/py/manifest.json;
 *   2. loads numpy and micropip (built into Pyodide);
 *   3. installs pymunk with micropip at the exact pin used for training (PyPI ships wasm wheels),
 *      and refuses to continue if any other pymunk version ends up loaded;
 *   4. fetches the copied `curio` package and public/py/curio_web.py (listed in the manifest with
 *      SHA-256 hashes, which are checked) and writes them into Pyodide's file system.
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
 *   physicsStatus(): PhysicsStatus   current state
 *   onPhysicsStatus(cb): () => void  subscribe to state changes (called once immediately)
 *   loadPhysics(): Promise<Physics>  start (or join) loading; after a failure, calling it again
 *                                    retries
 *   Physics.simulate(seed, preset, action) -> Promise<ReplayV1>
 *     action: null (no push), "default" (the dataset's push for this seed), or a PushAction.
 *     The replay has velocities and no `hidden` field.
 */

import { DataFormatError, fetchJson, parseReplay, type ReplayV1, siteUrl } from "./replay";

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

interface ManifestFile {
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
  /** Versions reported by the loaded runtime, when state is "ready". */
  versions?: { python: string; numpy: string; pymunk: string; chipmunk: string };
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

// --- Pyodide (minimal typing of what is used) --------------------------------------------------

interface PyProxyLike {
  destroy?: () => void;
}

interface CurioWebModule extends PyProxyLike {
  simulate_json(seed: number, preset: string, actionJson: string): string;
  versions_json(): string;
}

interface MicropipModule extends PyProxyLike {
  install(requirement: string): Promise<void>;
}

interface PyodideApi {
  loadPackage(names: string | string[]): Promise<unknown>;
  pyimport(name: string): unknown;
  runPython(code: string): unknown;
  FS: {
    mkdirTree(path: string): void;
    writeFile(path: string, data: Uint8Array): void;
  };
}

interface PyodideModule {
  loadPyodide(options: { indexURL: string }): Promise<PyodideApi>;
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

export interface Physics {
  simulate(seed: number, preset: string, action: PushAction | "default" | null): Promise<ReplayV1>;
}

const SRC_ROOT = "/home/pyodide/curio_web_src";

let loading: Promise<Physics> | null = null;

/** Start loading live physics (once); resolves when simulate() can be called. */
export function loadPhysics(): Promise<Physics> {
  if (!loading) {
    loading = load().catch((e: unknown) => {
      loading = null; // allow a retry
      throw e;
    });
  }
  return loading;
}

function errorText(e: unknown): string {
  const text = e instanceof Error ? e.message : String(e);
  // Python tracebacks are long; the last non-empty line names the error.
  const lines = text.split("\n").filter((l) => l.trim() !== "");
  return lines[lines.length - 1] ?? text;
}

async function step<T>(state: PhysicsState, work: () => Promise<T>): Promise<T> {
  setStatus({ state });
  try {
    return await work();
  } catch (e) {
    const error = errorText(e);
    setStatus({ state: "failed", failedAt: state, error });
    throw new Error(error);
  }
}

async function sha256Hex(data: Uint8Array): Promise<string | null> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) return null; // not a secure context; skip the integrity check
  const digest = await subtle.digest("SHA-256", data as Uint8Array<ArrayBuffer>);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function fetchSource(file: ManifestFile): Promise<Uint8Array> {
  const path = `py/${file.path}`;
  const res = await fetch(siteUrl(path));
  if (!res.ok) throw new Error(`${path} could not be fetched (HTTP ${res.status})`);
  const data = new Uint8Array(await res.arrayBuffer());
  const hash = await sha256Hex(data);
  if (hash !== null && hash !== file.sha256) {
    throw new Error(`${path} does not match public/py/manifest.json (stale cache or export)`);
  }
  return data;
}

async function load(): Promise<Physics> {
  let manifest: WebEnvManifest;
  try {
    manifest = await loadWebEnvManifest();
  } catch (e) {
    const error = errorText(e);
    setStatus({ state: "failed", failedAt: "loading-runtime", error });
    throw new Error(error);
  }
  const pyodide = await step("loading-runtime", async () => {
    const url = `${manifest.pyodide.index_url}pyodide.mjs`;
    const mod = (await import(/* @vite-ignore */ url)) as PyodideModule;
    return mod.loadPyodide({ indexURL: manifest.pyodide.index_url });
  });

  await step("loading-packages", () => pyodide.loadPackage(manifest.packages.pyodide));

  await step("installing-pymunk", async () => {
    const micropip = pyodide.pyimport("micropip") as MicropipModule;
    for (const req of manifest.packages.micropip) await micropip.install(req);
    micropip.destroy?.();
    const version = String(pyodide.runPython("import pymunk; pymunk.version"));
    if (version !== manifest.pymunk_version) {
      throw new Error(
        `pymunk ${version} was loaded, but training used ${manifest.pymunk_version}; live physics is disabled`,
      );
    }
  });

  // Returned wrapped: resolving a promise with a PyProxy itself would probe it for `.then`.
  const { module } = await step("loading-curio", async () => {
    const sources = await Promise.all(manifest.files.map(fetchSource));
    manifest.files.forEach((file, k) => {
      const path = `${SRC_ROOT}/${file.path}`;
      pyodide.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")));
      const data = sources[k];
      if (data) pyodide.FS.writeFile(path, data);
    });
    pyodide.runPython(
      `import sys\nif ${JSON.stringify(SRC_ROOT)} not in sys.path: sys.path.insert(0, ${JSON.stringify(SRC_ROOT)})`,
    );
    return { module: pyodide.pyimport(manifest.entry.replace(/\.py$/, "")) as CurioWebModule };
  });

  const versions = JSON.parse(module.versions_json()) as PhysicsStatus["versions"];
  setStatus({ state: "ready", versions });

  return {
    async simulate(seed, preset, action) {
      // Yield once so the page can paint a "simulating" state before the synchronous run.
      await new Promise((resolve) => setTimeout(resolve, 0));
      let text: string;
      try {
        text = module.simulate_json(seed, preset, JSON.stringify(action));
      } catch (e) {
        throw new Error(errorText(e));
      }
      return parseReplay(JSON.parse(text) as unknown, `live simulation (seed ${seed}, ${preset})`);
    },
  };
}
