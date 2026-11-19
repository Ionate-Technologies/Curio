/**
 * Types, validators and loaders for the recorded active-loop runs shown on /experiment/.
 * Producer: scripts/export_site_experiments.py. Like every site data file, each carries
 * `"version": 1` and a loader rejects anything else with a DataFormatError.
 *
 *   experiments/index.json   ExperimentIndexV1 (scene list, per-scene and aggregate summaries)
 *   experiments/<id>.json    ExperimentSceneV1 (geometry, de-duplicated trajectories, rounds)
 *
 * Object order: every per-object array (true_mass, mass_mean, mass_std, mass_members[k]) lists
 * the scene's real objects in `objects` order, as replay frames do.
 */

import {
  DataFormatError,
  fetchJson,
  type Frames,
  type FramePoses,
  type ReplayAction,
  type ReplayMeta,
  type ReplayV1,
  type SceneObject,
  type StaticSegment,
} from "./replay";

// --- Types -----------------------------------------------------------------------------------

export interface StrategyInfo {
  name: string;
  label: string;
  description: string;
}

/** How one strategy's pushes spread over one scene's objects. */
export interface StrategySummary {
  /** Pushed object id per round 1..budget. */
  pushed: number[];
  /** Objects pushed at least once. */
  distinct: number;
  /** Rounds that pushed an already-pushed object while some object was still unpushed. */
  repeats_while_unpushed: number;
  /** First round after which every object had been pushed, or null. */
  all_pushed_by: number | null;
  /** Largest share of the rounds spent on one object (0..1). */
  max_share: number;
  /** Mean |m_est - m| / m over the scene's objects, before any push and after the last. */
  mass_rel_error_first: number;
  mass_rel_error_last: number;
}

export interface StrategyAggregate {
  n_scenes: number;
  scenes_all_pushed: number;
  distinct_total: number;
  objects_total: number;
  repeats_while_unpushed_total: number;
  mean_max_share: number;
  mean_mass_rel_error_first: number;
  mean_mass_rel_error_last: number;
}

export interface ExperimentIndexEntry {
  id: string;
  file: string;
  preset: string;
  unit: { seed: number; index: number };
  scene_seed: number;
  n_objects: number;
  n_ramps: number;
  bytes?: number;
  summary: Record<string, StrategySummary>;
}

export interface ExperimentIndexV1 {
  version: 1;
  generator: string;
  members: string[];
  budget: number;
  n_candidates: number;
  n_heldout: number;
  unit_seed: number;
  min_objects: number;
  strategies: StrategyInfo[];
  scenes: ExperimentIndexEntry[];
  aggregate: Record<string, StrategyAggregate>;
}

export interface ExperimentRecord {
  action: ReplayAction;
  frames: Frames;
}

export interface RoundState {
  /** Index into `experiments`; null for round 0 (the prior, before any push). */
  experiment: number | null;
  action: ReplayAction | null;
  /** Ensemble-mean mass per object after this round. */
  mass_mean: number[];
  /** Across-member std of mass per object. */
  mass_std: number[];
  /** [member][object] each member's mass estimate. */
  mass_members: number[][];
  mass_rel_error: number;
  /** Mean held-out position error (px) by horizon ("10", "50"). */
  heldout_error: Record<string, number>;
}

export interface StrategyRun {
  name: string;
  label: string;
  /** Rounds 0..budget. */
  rounds: RoundState[];
}

export interface ExperimentSceneV1 {
  version: 1;
  id: string;
  preset: string;
  unit: { seed: number; index: number };
  scene_seed: number;
  meta: ReplayMeta;
  statics: StaticSegment[];
  objects: SceneObject[];
  /** Poses before any push. */
  initial: FramePoses;
  /** Ground truth, for comparison on the page only (never a model input). */
  true_mass: number[];
  mass_range: { preset: [number, number]; train: [number, number] };
  budget: number;
  experiments: ExperimentRecord[];
  strategies: StrategyRun[];
}

// --- Validation ------------------------------------------------------------------------------

type Rec = Record<string, unknown>;

function fail(src: string, path: string, what: string): never {
  throw new DataFormatError(src, `${path} ${what}`);
}

function obj(v: unknown, src: string, path: string): Rec {
  if (typeof v !== "object" || v === null || Array.isArray(v)) fail(src, path, "must be an object");
  return v as Rec;
}

function arr(v: unknown, src: string, path: string): unknown[] {
  if (!Array.isArray(v)) fail(src, path, "must be an array");
  return v;
}

function num(v: unknown, src: string, path: string): number {
  if (typeof v !== "number" || !Number.isFinite(v)) fail(src, path, "must be a finite number");
  return v;
}

function str(v: unknown, src: string, path: string): string {
  if (typeof v !== "string") fail(src, path, "must be a string");
  return v;
}

function nums(v: unknown, n: number, src: string, path: string): number[] {
  const a = arr(v, src, path);
  if (a.length !== n) fail(src, path, `must have ${n} entries, has ${a.length}`);
  return a.map((x, k) => num(x, src, `${path}[${k}]`));
}

function checkVersion(root: Rec, src: string): void {
  if (root.version !== 1) {
    throw new DataFormatError(
      src,
      `unsupported version ${JSON.stringify(root.version)} (this site reads version 1 only)`,
    );
  }
}

function checkPoses(v: unknown, n: number, src: string, path: string): void {
  const row = arr(v, src, path);
  if (row.length !== n) fail(src, path, `must list ${n} objects, has ${row.length}`);
  row.forEach((p, i) => {
    const pose = arr(p, src, `${path}[${i}]`);
    if (pose.length !== 3) fail(src, `${path}[${i}]`, "must be [x, y, angle]");
    pose.forEach((c, k) => num(c, src, `${path}[${i}][${k}]`));
  });
}

function checkAction(v: unknown, ids: number[], src: string, path: string): void {
  const a = obj(v, src, path);
  const id = num(a.object_id, src, `${path}.object_id`);
  if (!ids.includes(id)) fail(src, `${path}.object_id`, `is ${id}, not a listed object id`);
  num(a.angle, src, `${path}.angle`);
  num(a.magnitude, src, `${path}.magnitude`);
}

export function parseExperimentIndex(data: unknown, src = "experiments/index.json"): ExperimentIndexV1 {
  const root = obj(data, src, "index");
  checkVersion(root, src);
  num(root.budget, src, "budget");
  const strategies = arr(root.strategies, src, "strategies").map((s, k) => {
    const o = obj(s, src, `strategies[${k}]`);
    str(o.label, src, `strategies[${k}].label`);
    str(o.description, src, `strategies[${k}].description`);
    return str(o.name, src, `strategies[${k}].name`);
  });
  arr(root.scenes, src, "scenes").forEach((e, k) => {
    const entry = obj(e, src, `scenes[${k}]`);
    str(entry.id, src, `scenes[${k}].id`);
    str(entry.file, src, `scenes[${k}].file`);
    str(entry.preset, src, `scenes[${k}].preset`);
    num(entry.n_objects, src, `scenes[${k}].n_objects`);
    const summary = obj(entry.summary, src, `scenes[${k}].summary`);
    for (const s of strategies) obj(summary[s], src, `scenes[${k}].summary.${s}`);
  });
  const agg = obj(root.aggregate, src, "aggregate");
  for (const s of strategies) {
    const a = obj(agg[s], src, `aggregate.${s}`);
    for (const key of [
      "n_scenes",
      "scenes_all_pushed",
      "distinct_total",
      "objects_total",
      "repeats_while_unpushed_total",
      "mean_max_share",
      "mean_mass_rel_error_first",
      "mean_mass_rel_error_last",
    ]) {
      num(a[key], src, `aggregate.${s}.${key}`);
    }
  }
  return root as unknown as ExperimentIndexV1;
}

export function parseExperimentScene(data: unknown, src = "experiment"): ExperimentSceneV1 {
  const root = obj(data, src, "scene");
  checkVersion(root, src);
  const meta = obj(root.meta, src, "meta");
  if (num(meta.fps, src, "meta.fps") <= 0) fail(src, "meta.fps", "must be positive");
  const objects = arr(root.objects, src, "objects");
  if (objects.length < 1) fail(src, "objects", "must not be empty");
  const ids = objects.map((o, k) => num(obj(o, src, `objects[${k}]`).id, src, `objects[${k}].id`));
  const n = ids.length;
  arr(root.statics, src, "statics");
  checkPoses(root.initial, n, src, "initial");
  nums(root.true_mass, n, src, "true_mass");
  const budget = num(root.budget, src, "budget");
  const exps = arr(root.experiments, src, "experiments");
  exps.forEach((e, k) => {
    const ex = obj(e, src, `experiments[${k}]`);
    checkAction(ex.action, ids, src, `experiments[${k}].action`);
    const frames = arr(ex.frames, src, `experiments[${k}].frames`);
    if (frames.length < 1) fail(src, `experiments[${k}].frames`, "must not be empty");
    // Spot-check the first and last frame; every frame has the same layout by construction.
    checkPoses(frames[0], n, src, `experiments[${k}].frames[0]`);
    checkPoses(frames[frames.length - 1], n, src, `experiments[${k}].frames[last]`);
  });
  arr(root.strategies, src, "strategies").forEach((s, k) => {
    const run = obj(s, src, `strategies[${k}]`);
    str(run.name, src, `strategies[${k}].name`);
    str(run.label, src, `strategies[${k}].label`);
    const rounds = arr(run.rounds, src, `strategies[${k}].rounds`);
    if (rounds.length !== budget + 1) {
      fail(src, `strategies[${k}].rounds`, `must have ${budget + 1} entries (rounds 0..budget)`);
    }
    rounds.forEach((r, j) => {
      const p = `strategies[${k}].rounds[${j}]`;
      const cell = obj(r, src, p);
      nums(cell.mass_mean, n, src, `${p}.mass_mean`);
      nums(cell.mass_std, n, src, `${p}.mass_std`);
      arr(cell.mass_members, src, `${p}.mass_members`).forEach((m, i) =>
        nums(m, n, src, `${p}.mass_members[${i}]`),
      );
      num(cell.mass_rel_error, src, `${p}.mass_rel_error`);
      if (j === 0) {
        if (cell.experiment !== null) fail(src, `${p}.experiment`, "must be null in round 0");
      } else {
        const e = num(cell.experiment, src, `${p}.experiment`);
        if (!Number.isInteger(e) || e < 0 || e >= exps.length) {
          fail(src, `${p}.experiment`, `must index experiments (0..${exps.length - 1})`);
        }
        checkAction(cell.action, ids, src, `${p}.action`);
      }
    });
  });
  return root as unknown as ExperimentSceneV1;
}

export async function loadExperimentIndex(path = "experiments/index.json"): Promise<ExperimentIndexV1> {
  return parseExperimentIndex(await fetchJson(path), path);
}

export async function loadExperimentScene(path: string): Promise<ExperimentSceneV1> {
  return parseExperimentScene(await fetchJson(path), path);
}

// --- Helpers ---------------------------------------------------------------------------------

/**
 * The replay the player shows for one round: the true trajectory of that round's push, or for
 * round 0 a single still frame of the scene before any push (no action).
 */
export function roundReplay(scene: ExperimentSceneV1, run: StrategyRun, round: number): ReplayV1 {
  const cell = run.rounds[round];
  const exp = cell && cell.experiment !== null ? scene.experiments[cell.experiment] : undefined;
  const frames: Frames = exp ? exp.frames : [scene.initial];
  return {
    version: 1,
    meta: { ...scene.meta, n_frames: frames.length },
    statics: scene.statics,
    objects: scene.objects,
    action: exp ? exp.action : null,
    frames,
    contacts: [],
  };
}

/** How many times each object (by position in `objects`) was pushed in rounds 1..round. */
export function pushCounts(scene: ExperimentSceneV1, run: StrategyRun, round: number): number[] {
  const counts = scene.objects.map(() => 0);
  for (let r = 1; r <= round; r++) {
    const a = run.rounds[r]?.action;
    if (!a) continue;
    const k = scene.objects.findIndex((o) => o.id === a.object_id);
    if (k >= 0) counts[k] = (counts[k] ?? 0) + 1;
  }
  return counts;
}
