/**
 * Physics Web Worker: Pyodide + pymunk + Curio's environment code, off the main thread.
 *
 * Started by src/lib/physics.ts as a module worker; speaks the protocol in physics-protocol.ts.
 * Loading steps (each reported as a `status` message):
 *   1. loading-runtime    Pyodide from jsDelivr, at the exact version in the manifest;
 *   2. loading-packages   numpy and micropip (built into Pyodide);
 *   3. installing-pymunk  pymunk from PyPI via micropip at the training pin; any other loaded
 *                         version is a failure;
 *   4. loading-curio      the copied `curio` package and curio_web.py, each checked against its
 *                         SHA-256 in the manifest, written into Pyodide's file system.
 * Simulations are queued and run one at a time (Python is single-threaded); each takes about a
 * tenth of a second, and none of it blocks the page.
 */

import type { ManifestFile, PhysicsState, PhysicsStatus, WebEnvManifest } from "./physics";
import type { MainToWorker, SimulateRequest, WorkerToMain } from "./physics-protocol";

// --- Minimal typing of the worker scope and of what is used from Pyodide ----------------------

interface WorkerScope {
  postMessage(message: WorkerToMain): void;
  addEventListener(type: "message", cb: (e: MessageEvent<MainToWorker>) => void): void;
}

interface PyProxyLike {
  destroy?: () => void;
}

interface CurioWebModule extends PyProxyLike {
  simulate_json(seed: number, preset: string, actionJson: string, optionsJson: string): string;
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

const scope = globalThis as unknown as WorkerScope;
const SRC_ROOT = "/home/pyodide/curio_web_src";
/** A step that makes no progress for this long is reported as failed (blocked or dead CDN). */
const STEP_TIMEOUT_MS = 120_000;

function post(message: WorkerToMain): void {
  scope.postMessage(message);
}

function setStatus(status: PhysicsStatus): void {
  post({ type: "status", status });
}

function errorText(e: unknown): string {
  const text = e instanceof Error ? e.message : String(e);
  // Python tracebacks are long; the last non-empty line names the error.
  const lines = text.split("\n").filter((l) => l.trim() !== "");
  return lines[lines.length - 1] ?? text;
}

function withTimeout<T>(work: Promise<T>, what: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(
      () => reject(new Error(`${what} did not finish within ${STEP_TIMEOUT_MS / 1000} s`)),
      STEP_TIMEOUT_MS,
    );
    work.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e: unknown) => {
        clearTimeout(timer);
        reject(e instanceof Error ? e : new Error(String(e)));
      },
    );
  });
}

async function step<T>(state: PhysicsState, what: string, work: () => Promise<T>): Promise<T> {
  setStatus({ state });
  try {
    return await withTimeout(work(), what);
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

async function fetchSource(pyBase: string, file: ManifestFile): Promise<Uint8Array> {
  const path = `py/${file.path}`;
  const res = await fetch(new URL(file.path, pyBase));
  if (!res.ok) throw new Error(`${path} could not be fetched (HTTP ${res.status})`);
  const data = new Uint8Array(await res.arrayBuffer());
  const hash = await sha256Hex(data);
  if (hash !== null && hash !== file.sha256) {
    throw new Error(`${path} does not match public/py/manifest.json (stale cache or export)`);
  }
  return data;
}

async function load(manifest: WebEnvManifest, pyBase: string): Promise<CurioWebModule> {
  const pyodide = await step("loading-runtime", "Loading the Python runtime", async () => {
    const url = `${manifest.pyodide.index_url}pyodide.mjs`;
    let mod: PyodideModule;
    try {
      mod = (await import(/* @vite-ignore */ url)) as PyodideModule;
    } catch (e) {
      throw new Error(
        `the Python runtime could not be downloaded from ${new URL(url).host} (${errorText(e)})`,
      );
    }
    return mod.loadPyodide({ indexURL: manifest.pyodide.index_url });
  });

  await step("loading-packages", "Loading numpy", () =>
    pyodide.loadPackage(manifest.packages.pyodide),
  );

  await step("installing-pymunk", "Installing pymunk", async () => {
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
  const { module } = await step("loading-curio", "Loading Curio's code", async () => {
    const sources = await Promise.all(manifest.files.map((f) => fetchSource(pyBase, f)));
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
  return module;
}

function run(module: CurioWebModule, request: SimulateRequest): { json: string; ms: number } {
  const options = JSON.stringify({
    hidden: request.hidden ?? false,
    override: request.override ?? null,
  });
  const t0 = performance.now();
  const json = module.simulate_json(
    request.seed,
    request.preset,
    JSON.stringify(request.action),
    options,
  );
  return { json, ms: performance.now() - t0 };
}

let ready: Promise<CurioWebModule> | null = null;
/** Simulations run strictly in order, one at a time. */
let queue: Promise<void> = Promise.resolve();

scope.addEventListener("message", (e) => {
  const msg = e.data;
  if (msg.type === "init") {
    if (!ready) {
      ready = load(msg.manifest, msg.pyBase);
      ready.catch(() => undefined); // reported through the status message
    }
    return;
  }
  if (msg.type === "simulate") {
    const { id, request } = msg;
    queue = queue.then(async () => {
      try {
        if (!ready) throw new Error("live physics was not started");
        const module = await ready;
        const { json, ms } = run(module, request);
        post({ type: "result", id, ok: true, json, ms });
      } catch (err) {
        post({ type: "result", id, ok: false, error: errorText(err) });
      }
    });
  }
});
