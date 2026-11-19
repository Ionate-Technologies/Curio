/**
 * Message protocol between the page (src/lib/physics.ts) and the physics Web Worker
 * (src/lib/physics.worker.ts). Types only; nothing here runs.
 *
 * Page -> worker
 *   init      once, right after the worker starts: the validated manifest and the absolute URL
 *             of public/py/ (the worker cannot use Astro's base URL helpers).
 *   simulate  one experiment; answered by exactly one `result` with the same id.
 *
 * Worker -> page
 *   status    every loading-state change (the same states as before the worker existed).
 *   result    { ok: true, json, ms } with the replay as JSON text and the time the Python call
 *             took, or { ok: false, error }.
 *
 * Plain JSON-compatible data only (structured clone, no transfer lists, no SharedArrayBuffer),
 * so it works from any static host without special response headers.
 */

import type { PhysicsStatus, PushAction, WebEnvManifest } from "./physics";

export type HiddenProperty = "mass" | "friction" | "elasticity";

/** Replace one hidden property of one object before the run (the What-if page). */
export interface PropertyOverride {
  /** Slot index of the object (its index in `objects`). */
  object_id: number;
  property: HiddenProperty;
  value: number;
}

export interface SimulateRequest {
  seed: number;
  preset: string;
  /** null: no push; "default": the dataset's push for this seed; or a push. */
  action: PushAction | "default" | null;
  /** Include the hidden properties in the replay (default false). */
  hidden?: boolean;
  override?: PropertyOverride | null;
}

export type MainToWorker =
  | { type: "init"; manifest: WebEnvManifest; pyBase: string }
  | { type: "simulate"; id: number; request: SimulateRequest };

export type WorkerToMain =
  | { type: "status"; status: PhysicsStatus }
  | { type: "result"; id: number; ok: true; json: string; ms: number }
  | { type: "result"; id: number; ok: false; error: string };
