/**
 * Types, validators and loaders for the generated JSON the site reads at run time.
 *
 * Every file carries `"version": 1`. A loader rejects any other version (and any structurally
 * wrong file) with a `DataFormatError` that names the file and the offending field, so a stale
 * or mismatched export fails loudly instead of drawing nonsense.
 *
 * Paths passed to the loaders are relative to the site root ("replays/index.json"); they are
 * resolved against Astro's base URL by `siteUrl`, so the site also works under a sub-path.
 *
 * Shapes (see apps/web/README.md for the replay schema; producer: curio.data.replay):
 *   replays/index.json        ReplayIndexV1
 *   replays/<id>.json         ReplayV1 (exported without `hidden`, with `velocities`)
 *   predictions/<id>.json     PredictionsV1
 *   guess/index.json          GuessIndexV1
 *   guess/<id>.json           GuessItemV1
 */

// --- Types -----------------------------------------------------------------------------------

/** [x, y, angle] in world units (y up) and radians (counter-clockwise, not wrapped). */
export type Pose = [number, number, number];
/** One frame: one pose per listed object, in `objects` order. */
export type FramePoses = Pose[];
/** A whole trajectory: frames[t][i] = pose of objects[i] at frame t. */
export type Frames = FramePoses[];

export type StaticKind = 0 | 1 | 2 | 3; // floor, wall, ramp, ceiling

export interface StaticSegment {
  kind: StaticKind;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface SceneObject {
  /** Slot index 0..5; also the palette index. */
  id: number;
  shape: "circle" | "box";
  /** Radius of a circle, or half-side of a square box. */
  size: number;
}

export interface ReplayAction {
  /** Slot id of the pushed object (matches SceneObject.id). */
  object_id: number;
  angle: number;
  magnitude: number;
}

export interface HiddenProps {
  mass: number;
  friction: number;
  elasticity: number;
}

export interface ReplayMeta {
  seed: number;
  preset: string;
  dt: number;
  record_every: number;
  fps: number;
  n_frames: number;
  world: [number, number];
  gravity: [number, number];
  engine: string;
  engine_version: string;
}

export interface ReplayV1 {
  version: 1;
  meta: ReplayMeta;
  statics: StaticSegment[];
  objects: SceneObject[];
  action: ReplayAction | null;
  frames: Frames;
  /** Optional: [vx, vy, omega] per object per frame, same layout as frames. */
  velocities?: Frames;
  /** [frame, object_id]: a collision began before that frame. */
  contacts: [number, number][];
  /** Optional ground-truth labels; never a model input. */
  hidden?: HiddenProps[];
}

export interface ReplayIndexEntry {
  id: string;
  seed: number;
  preset: string;
  /** Path relative to the site root, e.g. "replays/train-3.json". */
  file: string;
  n_objects: number;
  /** Optional extras written by the exporter (not validated beyond being present or absent). */
  n_ramps?: number;
  pushed_object?: number;
  contact_onsets?: number;
  object_collisions?: number;
  /** Pairs that end the experiment at rest, one object on top of the other. */
  stacked_pairs?: number;
}

export interface ReplayIndexV1 {
  version: 1;
  replays: ReplayIndexEntry[];
}

export interface PredictionModel {
  /** Machine name, e.g. "graph", "mlp", "constant_velocity". */
  name: string;
  /** Human label, e.g. "Graph dynamics". */
  label: string;
  /** Ensemble members, each aligned with the replay's frames: [T][n][x, y, angle]. */
  members: Frames[];
}

export interface PredictionsV1 {
  version: 1;
  /** Replay id this prediction belongs to. */
  replay: string;
  /** Frames 0..history-1 are copied from the truth; later frames are the model's rollout. */
  history: number;
  models: PredictionModel[];
}

export interface GuessIndexEntry {
  id: string;
  /** Path relative to the site root, e.g. "guess/abc.json". */
  file: string;
}

export interface GuessIndexV1 {
  version: 1;
  items: GuessIndexEntry[];
}

export interface CurioEstimate {
  /** Number of context experiments Curio used. */
  budget: number;
  /** Mass estimate per object (objects order). */
  mass: number[];
  /** Per object: whether it was pushed in Curio's `budget` context experiments. */
  pushed: boolean[];
}

export interface GuessItemV1 {
  version: 1;
  /** One experiment on the scene, with `hidden` and the action. */
  replay: ReplayV1;
  /** Index of the pushed object in this experiment. */
  pushed_object: number;
  truth: HiddenProps[];
  curio: CurioEstimate[];
  /** Name of the checkpoint that produced `curio`. */
  model: string;
}

// --- Errors ----------------------------------------------------------------------------------

/** Thrown when a file is missing, unreadable, of an unknown version, or malformed. */
export class DataFormatError extends Error {
  override name = "DataFormatError";
  /** The file (site-relative path) or label the error is about. */
  readonly source: string;
  constructor(source: string, message: string) {
    super(`${source}: ${message}`);
    this.source = source;
  }
}

// --- Validation helpers ----------------------------------------------------------------------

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

function int(v: unknown, src: string, path: string): number {
  const n = num(v, src, path);
  if (!Number.isInteger(n)) fail(src, path, "must be an integer");
  return n;
}

function str(v: unknown, src: string, path: string): string {
  if (typeof v !== "string") fail(src, path, "must be a string");
  return v;
}

function bool(v: unknown, src: string, path: string): boolean {
  if (typeof v !== "boolean") fail(src, path, "must be a boolean");
  return v;
}

function checkVersion(root: Rec, src: string): void {
  if (root.version !== 1) {
    throw new DataFormatError(
      src,
      `unsupported version ${JSON.stringify(root.version)} (this site reads version 1 only)`,
    );
  }
}

/** Validate a [T][n][3] array of finite numbers with T >= 1. */
function checkFrames(v: unknown, n: number, src: string, path: string): Frames {
  const frames = arr(v, src, path);
  if (frames.length < 1) fail(src, path, "must have at least one frame");
  frames.forEach((f, t) => {
    const row = arr(f, src, `${path}[${t}]`);
    if (row.length !== n) fail(src, `${path}[${t}]`, `must list ${n} objects, has ${row.length}`);
    row.forEach((p, i) => {
      const pose = arr(p, src, `${path}[${t}][${i}]`);
      if (pose.length !== 3) fail(src, `${path}[${t}][${i}]`, "must be [a, b, c]");
      pose.forEach((c, k) => num(c, src, `${path}[${t}][${i}][${k}]`));
    });
  });
  return frames as Frames;
}

function checkHidden(v: unknown, src: string, path: string): HiddenProps {
  const h = obj(v, src, path);
  num(h.mass, src, `${path}.mass`);
  num(h.friction, src, `${path}.friction`);
  num(h.elasticity, src, `${path}.elasticity`);
  return h as unknown as HiddenProps;
}

// --- Validators ------------------------------------------------------------------------------

/** Validate replay JSON v1. `src` names the file in error messages. */
export function parseReplay(data: unknown, src = "replay"): ReplayV1 {
  const root = obj(data, src, "replay");
  checkVersion(root, src);

  const meta = obj(root.meta, src, "meta");
  int(meta.seed, src, "meta.seed");
  str(meta.preset, src, "meta.preset");
  num(meta.dt, src, "meta.dt");
  int(meta.record_every, src, "meta.record_every");
  const fps = num(meta.fps, src, "meta.fps");
  if (fps <= 0) fail(src, "meta.fps", "must be positive");
  const nFrames = int(meta.n_frames, src, "meta.n_frames");
  const world = arr(meta.world, src, "meta.world");
  if (world.length !== 2) fail(src, "meta.world", "must be [w, h]");
  world.forEach((w, k) => num(w, src, `meta.world[${k}]`));
  const gravity = arr(meta.gravity, src, "meta.gravity");
  if (gravity.length !== 2) fail(src, "meta.gravity", "must be [gx, gy]");
  gravity.forEach((g, k) => num(g, src, `meta.gravity[${k}]`));
  str(meta.engine, src, "meta.engine");
  str(meta.engine_version, src, "meta.engine_version");

  arr(root.statics, src, "statics").forEach((s, k) => {
    const seg = obj(s, src, `statics[${k}]`);
    const kind = int(seg.kind, src, `statics[${k}].kind`);
    if (kind < 0 || kind > 3) fail(src, `statics[${k}].kind`, "must be 0, 1, 2 or 3");
    for (const key of ["x1", "y1", "x2", "y2"]) num(seg[key], src, `statics[${k}].${key}`);
  });

  const objects = arr(root.objects, src, "objects");
  if (objects.length < 1) fail(src, "objects", "must not be empty");
  const ids = objects.map((o, k) => {
    const ob = obj(o, src, `objects[${k}]`);
    const id = int(ob.id, src, `objects[${k}].id`);
    if (id < 0 || id > 5) fail(src, `objects[${k}].id`, "must be a slot index 0..5");
    if (ob.shape !== "circle" && ob.shape !== "box") {
      fail(src, `objects[${k}].shape`, 'must be "circle" or "box"');
    }
    if (num(ob.size, src, `objects[${k}].size`) <= 0) fail(src, `objects[${k}].size`, "must be > 0");
    return id;
  });
  const n = objects.length;

  if (root.action !== null) {
    const a = obj(root.action, src, "action");
    const oid = int(a.object_id, src, "action.object_id");
    if (!ids.includes(oid)) fail(src, "action.object_id", `is ${oid}, not a listed object id`);
    num(a.angle, src, "action.angle");
    num(a.magnitude, src, "action.magnitude");
  }

  const frames = checkFrames(root.frames, n, src, "frames");
  if (frames.length !== nFrames) {
    fail(src, "frames", `has ${frames.length} frames but meta.n_frames is ${nFrames}`);
  }
  if (root.velocities !== undefined) {
    const vel = checkFrames(root.velocities, n, src, "velocities");
    if (vel.length !== nFrames) fail(src, "velocities", "must have one entry per frame");
  }

  arr(root.contacts, src, "contacts").forEach((c, k) => {
    const pair = arr(c, src, `contacts[${k}]`);
    if (pair.length !== 2) fail(src, `contacts[${k}]`, "must be [frame, object_id]");
    int(pair[0], src, `contacts[${k}][0]`);
    int(pair[1], src, `contacts[${k}][1]`);
  });

  if (root.hidden !== undefined) {
    const hidden = arr(root.hidden, src, "hidden");
    if (hidden.length !== n) fail(src, "hidden", `must have ${n} entries`);
    hidden.forEach((h, k) => checkHidden(h, src, `hidden[${k}]`));
  }
  return root as unknown as ReplayV1;
}

export function parseReplayIndex(data: unknown, src = "replays/index.json"): ReplayIndexV1 {
  const root = obj(data, src, "index");
  checkVersion(root, src);
  arr(root.replays, src, "replays").forEach((e, k) => {
    const entry = obj(e, src, `replays[${k}]`);
    str(entry.id, src, `replays[${k}].id`);
    int(entry.seed, src, `replays[${k}].seed`);
    str(entry.preset, src, `replays[${k}].preset`);
    str(entry.file, src, `replays[${k}].file`);
    int(entry.n_objects, src, `replays[${k}].n_objects`);
  });
  return root as unknown as ReplayIndexV1;
}

/**
 * Validate predictions v1. Pass the replay to also check that every member has the replay's
 * frame count and object count.
 */
export function parsePredictions(
  data: unknown,
  src = "predictions",
  replay?: ReplayV1,
): PredictionsV1 {
  const root = obj(data, src, "predictions");
  checkVersion(root, src);
  str(root.replay, src, "replay");
  const history = int(root.history, src, "history");
  if (history < 1) fail(src, "history", "must be >= 1");
  const models = arr(root.models, src, "models");
  models.forEach((m, k) => {
    const model = obj(m, src, `models[${k}]`);
    str(model.name, src, `models[${k}].name`);
    str(model.label, src, `models[${k}].label`);
    const members = arr(model.members, src, `models[${k}].members`);
    if (members.length < 1) fail(src, `models[${k}].members`, "must not be empty");
    members.forEach((mem, j) => {
      const path = `models[${k}].members[${j}]`;
      const first = arr(arr(mem, src, path)[0], src, `${path}[0]`);
      const n = replay ? replay.objects.length : first.length;
      const frames = checkFrames(mem, n, src, path);
      if (replay && frames.length !== replay.frames.length) {
        fail(src, path, `has ${frames.length} frames, replay has ${replay.frames.length}`);
      }
    });
  });
  return root as unknown as PredictionsV1;
}

export function parseGuessIndex(data: unknown, src = "guess/index.json"): GuessIndexV1 {
  const root = obj(data, src, "index");
  checkVersion(root, src);
  arr(root.items, src, "items").forEach((e, k) => {
    const entry = obj(e, src, `items[${k}]`);
    str(entry.id, src, `items[${k}].id`);
    str(entry.file, src, `items[${k}].file`);
  });
  return root as unknown as GuessIndexV1;
}

export function parseGuessItem(data: unknown, src = "guess item"): GuessItemV1 {
  const root = obj(data, src, "guess item");
  checkVersion(root, src);
  const replay = parseReplay(root.replay, `${src} (replay)`);
  const n = replay.objects.length;
  const pushed = int(root.pushed_object, src, "pushed_object");
  if (pushed < 0 || pushed >= n) fail(src, "pushed_object", `must be in 0..${n - 1}`);
  const truth = arr(root.truth, src, "truth");
  if (truth.length !== n) fail(src, "truth", `must have ${n} entries`);
  truth.forEach((h, k) => checkHidden(h, src, `truth[${k}]`));
  arr(root.curio, src, "curio").forEach((c, k) => {
    const est = obj(c, src, `curio[${k}]`);
    int(est.budget, src, `curio[${k}].budget`);
    const mass = arr(est.mass, src, `curio[${k}].mass`);
    if (mass.length !== n) fail(src, `curio[${k}].mass`, `must have ${n} entries`);
    mass.forEach((m, i) => num(m, src, `curio[${k}].mass[${i}]`));
    const p = arr(est.pushed, src, `curio[${k}].pushed`);
    if (p.length !== n) fail(src, `curio[${k}].pushed`, `must have ${n} entries`);
    p.forEach((b, i) => bool(b, src, `curio[${k}].pushed[${i}]`));
  });
  str(root.model, src, "model");
  return root as unknown as GuessItemV1;
}

// --- Loaders ---------------------------------------------------------------------------------

/**
 * Absolute URL path for a file under public/, honouring Astro's base URL.
 * siteUrl("replays/index.json") -> "/replays/index.json" (or "/sub/replays/index.json").
 */
export function siteUrl(path: string): string {
  const base = import.meta.env.BASE_URL.replace(/\/+$/, "");
  return `${base}/${path.replace(/^\/+/, "")}`;
}

/** Fetch and parse JSON from a site-relative path; network and parse errors become DataFormatError. */
export async function fetchJson(path: string, init?: RequestInit): Promise<unknown> {
  let res: Response;
  try {
    res = await fetch(siteUrl(path), init);
  } catch (e) {
    throw new DataFormatError(path, `could not be fetched (${String(e)})`);
  }
  if (!res.ok) throw new DataFormatError(path, `could not be fetched (HTTP ${res.status})`);
  try {
    return (await res.json()) as unknown;
  } catch {
    throw new DataFormatError(path, "is not valid JSON");
  }
}

export async function loadReplay(path: string): Promise<ReplayV1> {
  return parseReplay(await fetchJson(path), path);
}

export async function loadReplayIndex(path = "replays/index.json"): Promise<ReplayIndexV1> {
  return parseReplayIndex(await fetchJson(path), path);
}

/** Load predictions; pass the replay to check alignment (frames and objects). */
export async function loadPredictions(path: string, replay?: ReplayV1): Promise<PredictionsV1> {
  return parsePredictions(await fetchJson(path), path, replay);
}

export async function loadGuessIndex(path = "guess/index.json"): Promise<GuessIndexV1> {
  return parseGuessIndex(await fetchJson(path), path);
}

export async function loadGuessItem(path: string): Promise<GuessItemV1> {
  return parseGuessItem(await fetchJson(path), path);
}
