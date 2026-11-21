"""Regenerate every data file the website (apps/web) reads, in one deterministic command.

    uv run python scripts/export_site_data.py                      # everything
    uv run python scripts/export_site_data.py --only results       # just src/data/results.json
    uv run python scripts/export_site_data.py --only results --active-learned <run dir>
    uv run python scripts/export_site_data.py --only results --active-learned-ood <dir> ...
    uv run python scripts/export_site_data.py --only results --active-learned-full <dir> ...

WHY one script: the site follows a "numbers rule" (apps/web/README.md): every number it shows
comes from generated JSON, never from text typed by hand. Keeping the whole export in one place
means a new eval run is published by re-running one command, and nothing on the site can drift
from the eval output it claims to show. Re-running is safe: each stage first removes the JSON
files it generated last time, then writes fresh ones.

Stages (all paths below are relative to apps/web):

1. `replays`: about 24 single-experiment scenes as replay JSON v1 (`curio.data.replay`), without
   hidden labels and with velocities, plus `public/replays/index.json`. Scenes are chosen by a
   rule, not by a list of seeds: scan seeds 0, 1, 2, ... of a preset and keep the first ones that
   are visually interesting (enough contact onsets and at least one object-object collision) and
   fill a quota of object counts with and without ramps, then a few extra train scenes for
   variety (many collisions, an object left resting on another), then 3 per OOD preset. Seeds
   used by the train/val splits are skipped, so a model is never shown a scene it was trained on.
2. `predictions`: for each replay, autoregressive rollouts of the graph model, the MLP and the
   constant-velocity floor, from the first `history` true frames to the end of the experiment,
   through the same predictor classes the eval runner scores (`TorchPredictor`,
   `ConstantVelocity`). Models receive only the inputs the runner gives them (`LABEL_KEYS`
   stripped).
3. `guess`: about 8 scenes of the multi-experiment test split for the "guess the hidden mass"
   page. Curio's mass estimate per object at budgets B = 1, 5, 10 comes from the context model
   exactly as `scripts/eval_context.py` computes it (`infer_z_budget` on the first B stored
   experiments, then `LatentDynamics.mass_estimate`). The visitor is shown experiment 0, which is
   also Curio's first context experiment. Only mass gets a Curio estimate: the model has no
   explicit friction or elasticity read-out, so none is exported.
4. `results`: `src/data/results.json`, assembled from the eval JSON files under results/ by
   copying values, never by re-typing them (the one computed addition is the paired comparison
   against a non-random reference, from the run's per-unit `rows.json`; see `paired_against`),
   with a provenance block (git commit, generation
   time, scene and seed counts per section as recorded in the source files). The shape is
   documented in apps/web/src/data/README.md.

Everything is deterministic for fixed inputs except `provenance.generated_at`. Torch runs on a
single thread by default because the export is small and must not compete with training jobs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from curio.data.replay import replay_from_trajectory
from curio.data.writer import default_action
from curio.env.generator import RANGES, generate_scene
from curio.env.scene import BOX, MAX_OBJ, RAMP, T
from curio.env.simulate import Trajectory, simulate

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
WEB_DIR: Path = REPO_ROOT / "apps" / "web"

DATA_VERSION: int = 1
"""Version of the site data files written here (index files, predictions, guess items). Bump it
on a breaking change, together with the loaders in apps/web and src/data/README.md."""

DECIMALS: int = 3
"""Rounding of exported coordinates: 1/1000 px is far below anything visible on a canvas and
keeps a replay around 20-40 KB."""

STAGES: tuple[str, ...] = ("replays", "predictions", "guess", "results")

# --- scene selection rule ---

MIN_CONTACT_ONSETS: int = 5
"""A replay must show at least this many engine contact onsets (rising edges of the per-object
`contacts` flag, summed over objects): fewer means a scene where little happens."""
MIN_OBJECT_COLLISIONS: int = 1
"""...and at least this many object-object collisions, so the impulse visibly transfers between
objects (the interesting part for a world model, and where models fail)."""
TOUCH_SLACK_PX: float = 2.0
"""Slack added to the bounding radii when deciding that two objects touch at a contact onset."""

TRAIN_QUOTA: tuple[tuple[int, bool, int], ...] = (
    (2, False, 1),
    (2, True, 1),
    (3, False, 1),
    (3, True, 2),
    (4, False, 1),
    (4, True, 2),
)
"""(object count, has a ramp, how many) for the train-preset replays: 8 scenes that cover every
train object count with and without ramps, weighted towards ramps because they are the most
varied geometry."""
TRAIN_EXTRA: tuple[tuple[str, int], ...] = (("collisions", 2), ("stacked", 2))
"""(feature, how many) extra train-preset replays for the gallery, after the quota: scenes with
at least `MANY_COLLISIONS` object-object collisions, and scenes that end with one object resting
on another (`stacked_pairs`). Same interest rule; seeds already chosen are skipped."""
MANY_COLLISIONS: int = 4
OOD_PRESETS: tuple[str, ...] = tuple(p for p in RANGES if p != "train")
OOD_PER_PRESET: int = 3
"""Replays per OOD preset, chosen by the same interest rule (no quota)."""
REST_SPEED: float = 5.0
"""px/s: below this speed in the last frame an object counts as at rest (`stacked_pairs`)."""
MAX_SCAN: int = 5000
"""Give up after this many seeds per preset: the rule is far looser than this needs."""

GUESS_MIN_OBJECTS: int = 3
"""Guess items need at least 3 objects so the page asks about more than one unpushed object."""

MODEL_LABELS: dict[str, str] = {
    "graph": "Graph dynamics",
    "mlp": "MLP",
    "constant_velocity": "Constant velocity",
}
BASELINE_LABELS: dict[str, str] = {
    "constant_velocity": "Constant velocity",
    "mlp": "MLP",
    "graph": "Graph dynamics",
    "oracle": "Oracle (true engine, true properties)",
    "fitted_engine": "Fitted engine",
}
BASELINE_ORDER: tuple[str, ...] = ("constant_velocity", "mlp", "graph", "oracle", "fitted_engine")


# --- small helpers ---


def rel(path: Path) -> str:
    """Repo-relative POSIX path for provenance (results files store Windows separators)."""
    p = Path(path)
    try:
        p = p.resolve().relative_to(REPO_ROOT)
    except ValueError:
        pass
    return p.as_posix()


def norm_path(value: Any) -> Any:
    """A path string as recorded in a results file, with forward slashes."""
    return value.replace("\\", "/") if isinstance(value, str) else value


def clean(obj: Any) -> Any:
    """JSON-safe copy: NaN/inf become null (JSON has no NaN; `JSON.parse` would reject it)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        return clean(float(obj))
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, Mapping):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [clean(v) for v in obj]
    return obj


def write_json(path: Path, obj: Any, *, pretty: bool = False) -> int:
    """Write compact (or indented) JSON; refuses NaN so the browser can always parse it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        obj,
        allow_nan=False,
        indent=1 if pretty else None,
        separators=None if pretty else (",", ":"),
    )
    path.write_text(text + ("\n" if pretty else ""), encoding="utf-8")
    return path.stat().st_size


def clear_json(directory: Path) -> None:
    """Remove the JSON files a previous run wrote here, so a re-run leaves no stale files."""
    if directory.is_dir():
        for p in directory.glob("*.json"):
            p.unlink()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def git_info() -> dict[str, Any]:
    status = git("status", "--porcelain")
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
    }


# --- visual-interest rule ---


@dataclass(frozen=True)
class SceneStats:
    """What the selection rule looks at for one experiment."""

    n_objects: int
    n_ramps: int
    contact_onsets: int
    object_collisions: int
    pushed_object: int
    stacked_pairs: int = 0
    """Pairs that end the experiment at rest with one object on top of the other."""


def bounding_radius(shape: float, size: float) -> float:
    """Circle: its radius; square box: half its diagonal."""
    return size * math.sqrt(2.0) if int(round(shape)) == BOX else size


def scene_stats(
    obs: np.ndarray,
    mask: np.ndarray,
    contacts: np.ndarray,
    statics: np.ndarray,
    static_mask: np.ndarray,
    action: np.ndarray,
) -> SceneStats:
    """Counts used by the selection rule, from one experiment's arrays.

    Contact onsets are rising edges of the engine flags. An object-object collision is an onset
    frame at which another object lies within touching distance (bounding radii + slack); each
    unordered pair counts once per onset frame.
    """
    mask = np.asarray(mask, dtype=bool)
    ids = np.flatnonzero(mask)
    flags = np.asarray(contacts, dtype=bool)[:, mask]
    prev = np.vstack([np.zeros((1, flags.shape[1]), dtype=bool), flags[:-1]])
    onsets = flags & ~prev
    radius = {int(i): bounding_radius(obs[0, i, 6], obs[0, i, 7]) for i in ids}
    pairs = 0
    for t in range(obs.shape[0]):
        touching: set[tuple[int, int]] = set()
        for k, i in enumerate(ids):
            if not onsets[t, k]:
                continue
            for j in ids:
                if j == i:
                    continue
                d = float(np.hypot(*(obs[t, i, :2] - obs[t, j, :2])))
                if d <= radius[int(i)] + radius[int(j)] + TOUCH_SLACK_PX:
                    touching.add((int(min(i, j)), int(max(i, j))))
        pairs += len(touching)
    st = np.asarray(statics)[np.asarray(static_mask, dtype=bool)]
    return SceneStats(
        n_objects=int(mask.sum()),
        n_ramps=int(np.sum(np.round(st[:, 0]) == RAMP)),
        contact_onsets=int(onsets.sum()),
        object_collisions=pairs,
        pushed_object=int(round(float(action[0]))),
        stacked_pairs=stacked_pairs(obs[-1], mask),
    )


def stacked_pairs(frame: np.ndarray, mask: np.ndarray) -> int:
    """Pairs (i on j) in one frame [6, 8] where both are at rest (speed < `REST_SPEED`), i's
    centre is above j's by at least half their summed sizes and horizontally within j's
    footprint, and they touch (bounding radii + slack). A rough "stacking" detector for the
    gallery's variety quota, not a physics claim."""
    ids = [int(i) for i in np.flatnonzero(np.asarray(mask, dtype=bool))]
    f = np.asarray(frame, dtype=np.float64)
    resting = {i for i in ids if np.hypot(f[i, 2], f[i, 3]) < REST_SPEED}
    count = 0
    for i in resting:
        for j in resting:
            if i == j:
                continue
            dx, dy = f[i, 0] - f[j, 0], f[i, 1] - f[j, 1]
            touch = bounding_radius(f[i, 6], f[i, 7]) + bounding_radius(f[j, 6], f[j, 7])
            if (
                dy >= 0.5 * (f[i, 7] + f[j, 7])
                and abs(dx) <= f[j, 7]
                and math.hypot(dx, dy) <= touch + TOUCH_SLACK_PX
            ):
                count += 1
    return count


def trajectory_stats(traj: Trajectory) -> SceneStats:
    return scene_stats(
        traj.obs, traj.mask, traj.contacts, traj.statics, traj.static_mask, traj.action
    )


def is_interesting(s: SceneStats) -> bool:
    return s.contact_onsets >= MIN_CONTACT_ONSETS and s.object_collisions >= MIN_OBJECT_COLLISIONS


def has_feature(s: SceneStats, feature: str) -> bool:
    """Whether a scene shows one of the `TRAIN_EXTRA` features."""
    if feature == "collisions":
        return s.object_collisions >= MANY_COLLISIONS
    if feature == "stacked":
        return s.stacked_pairs >= 1
    raise ValueError(f"unknown feature {feature!r}")


def training_seeds(data_dir: Path) -> tuple[set[int], list[str]]:
    """Scene seeds of the single-experiment train and val splits (read from the shards' seed
    arrays only), so the replays can avoid scenes a model was trained or selected on. Returns
    (seeds, splits actually checked)."""
    seeds: set[int] = set()
    checked: list[str] = []
    for split in ("train", "val"):
        shards = sorted((data_dir / split).glob("shard_*.npz"))
        if not shards:
            continue
        for p in shards:
            with np.load(p, allow_pickle=False) as z:
                seeds.update(int(s) for s in z["scene_seed"])
        checked.append(split)
    return seeds, checked


# --- stage 1: replays ---


@dataclass(frozen=True)
class Chosen:
    replay_id: str
    seed: int
    preset: str
    stats: SceneStats


def choose_replays(exclude: set[int], start: int = 0) -> list[Chosen]:
    """Apply the selection rule (module constants) to seeds start, start + 1, ... per preset."""
    chosen: list[Chosen] = []
    need = {(n, ramp): k for n, ramp, k in TRAIN_QUOTA}
    for seed in range(start, start + MAX_SCAN):
        if not any(need.values()):
            break
        if seed in exclude:
            continue
        scene = generate_scene(seed, RANGES["train"])
        key_n = scene.n_objects
        traj = simulate(scene, default_action(seed, scene.n_objects))
        s = trajectory_stats(traj)
        key = (key_n, s.n_ramps > 0)
        if need.get(key, 0) > 0 and is_interesting(s):
            need[key] -= 1
            chosen.append(Chosen(f"train-{seed}", seed, "train", s))
    if any(need.values()):
        raise RuntimeError(f"train quota not filled within {MAX_SCAN} seeds: {need}")
    taken = {c.seed for c in chosen}
    for feature, count in TRAIN_EXTRA:
        found = 0
        for seed in range(start, start + MAX_SCAN):
            if found == count:
                break
            if seed in exclude or seed in taken:
                continue
            scene = generate_scene(seed, RANGES["train"])
            s = trajectory_stats(simulate(scene, default_action(seed, scene.n_objects)))
            if is_interesting(s) and has_feature(s, feature):
                found += 1
                taken.add(seed)
                chosen.append(Chosen(f"train-{seed}", seed, "train", s))
        if found < count:
            raise RuntimeError(f"only {found} train scenes with {feature} in {MAX_SCAN} seeds")
    for preset in OOD_PRESETS:
        found = 0
        for seed in range(start, start + MAX_SCAN):
            if found == OOD_PER_PRESET:
                break
            if seed in exclude:
                continue
            scene = generate_scene(seed, RANGES[preset])
            traj = simulate(scene, default_action(seed, scene.n_objects))
            s = trajectory_stats(traj)
            if is_interesting(s):
                found += 1
                chosen.append(Chosen(f"{preset.replace('_', '-')}-{seed}", seed, preset, s))
        if found < OOD_PER_PRESET:
            raise RuntimeError(f"only {found} interesting {preset} scenes in {MAX_SCAN} seeds")
    chosen.sort(key=lambda c: (c.preset != "train", c.preset, c.stats.n_objects, c.seed))
    return chosen


def simulate_chosen(c: Chosen) -> tuple[Trajectory, tuple[float, float]]:
    scene = generate_scene(c.seed, RANGES[c.preset])
    return simulate(scene, default_action(c.seed, scene.n_objects)), scene.gravity


def export_replays(web: Path, chosen: Sequence[Chosen], checked: list[str]) -> dict[str, int]:
    out_dir = web / "public" / "replays"
    clear_json(out_dir)
    sizes: dict[str, int] = {}
    entries: list[dict[str, Any]] = []
    for c in chosen:
        traj, gravity = simulate_chosen(c)
        replay = replay_from_trajectory(
            traj,
            preset=c.preset,
            gravity=gravity,
            decimals=DECIMALS,
            include_hidden=False,
            include_velocities=True,
        )
        name = f"{c.replay_id}.json"
        sizes[name] = write_json(out_dir / name, replay)
        entries.append(
            {
                "id": c.replay_id,
                "seed": c.seed,
                "preset": c.preset,
                "file": f"replays/{name}",
                "n_objects": c.stats.n_objects,
                "n_ramps": c.stats.n_ramps,
                "pushed_object": c.stats.pushed_object,
                "contact_onsets": c.stats.contact_onsets,
                "object_collisions": c.stats.object_collisions,
                "stacked_pairs": c.stats.stacked_pairs,
            }
        )
    index = {
        "version": DATA_VERSION,
        "replays": entries,
        "selection": {
            "rule": (
                "scan seeds upward from 0 per preset; keep a scene if it has at least "
                f"{MIN_CONTACT_ONSETS} contact onsets and at least {MIN_OBJECT_COLLISIONS} "
                "object-object collision, filling a train quota by object count and ramp, then "
                f"extra train scenes with at least {MANY_COLLISIONS} object-object collisions or "
                f"an object resting on another at the end; {OOD_PER_PRESET} scenes per OOD preset"
            ),
            "train_quota": [{"n_objects": n, "has_ramp": r, "count": k} for n, r, k in TRAIN_QUOTA],
            "train_extra": [{"feature": f, "count": k} for f, k in TRAIN_EXTRA],
            "excluded_seeds_of_splits": checked,
        },
        "generator": "scripts/export_site_data.py",
    }
    sizes["index.json"] = write_json(out_dir / "index.json", index, pretty=True)
    return sizes


# --- stage 2: predictions ---


def model_inputs(traj: Trajectory) -> dict[str, Any]:
    """The batch a predictor gets, exactly as `curio.eval.runner.evaluate_predictor` passes it:
    float32 observations (dataset storage precision) and no label entries."""
    from curio.eval.runner import LABEL_KEYS

    batch: dict[str, Any] = {
        "obs": np.asarray(traj.obs, dtype=np.float32)[None],
        "mask": np.asarray(traj.mask, dtype=bool)[None],
        "statics": np.asarray(traj.statics, dtype=np.float32)[None],
        "static_mask": np.asarray(traj.static_mask, dtype=bool)[None],
        "action": np.asarray(traj.action, dtype=np.float32)[None],
    }
    assert not set(batch) & LABEL_KEYS, "label entries must never reach a model"
    return batch


def rollout_frames(
    predictor: Any, traj: Trajectory, history: int
) -> tuple[list[list[list[float]]], list[float]]:
    """(frames [T][n][x, y, angle], mean position error per frame in px) of one predictor.

    Frames 0..history-1 are the truth; from there the predictor rolls out on its own outputs to
    the last frame. v1 models do not predict rotation, so the angle is carried forward from the
    last true frame, as the rollout itself does internally.
    """
    batch = model_inputs(traj)
    start = history - 1
    n_steps = T - history
    pred = np.asarray(predictor.predict_states(batch, start, n_steps), dtype=np.float64)[0]
    ids = np.flatnonzero(traj.mask)
    obs = np.asarray(traj.obs, dtype=np.float64)
    frames: list[list[list[float]]] = []
    errors: list[float] = []
    for t in range(T):
        if t < history:
            xy = obs[t, ids, :2]
            ang = obs[t, ids, 4]
        else:
            xy = pred[t - history, ids, :2]
            ang = obs[start, ids, 4]
        frames.append(
            [
                [round(float(x), DECIMALS), round(float(y), DECIMALS), round(float(a), DECIMALS)]
                for (x, y), a in zip(xy, ang, strict=True)
            ]
        )
        err = np.hypot(*(xy - obs[t, ids, :2]).T)
        errors.append(round(float(err.mean()), DECIMALS))
    return frames, errors


def load_predictors(graph: Path, mlp: Path) -> tuple[list[tuple[str, Any]], int, dict[str, Any]]:
    """[(name, predictor)] in display order, the shared history length and checkpoint info."""
    from curio.models.baselines import ConstantVelocity
    from curio.models.torch_predictor import TorchPredictor

    learned = [
        ("graph", TorchPredictor.from_checkpoint(graph, "graph")),
        ("mlp", TorchPredictor.from_checkpoint(mlp, "mlp")),
    ]
    histories = {p.history for _n, p in learned}
    if len(histories) != 1:
        raise SystemExit(f"models disagree on history length: {histories}; the contract needs one")
    info = {
        name: {
            "path": rel(path),
            "step": p.checkpoint.get("step") if p.checkpoint else None,
            "model_class": p.checkpoint.get("model_class") if p.checkpoint else None,
        }
        for (name, p), path in zip(learned, (graph, mlp), strict=True)
    }
    return [*learned, ("constant_velocity", ConstantVelocity())], histories.pop(), info


def export_predictions(
    web: Path, chosen: Sequence[Chosen], graph: Path, mlp: Path
) -> dict[str, int]:
    out_dir = web / "public" / "predictions"
    clear_json(out_dir)
    predictors, history, info = load_predictors(graph, mlp)
    sizes: dict[str, int] = {}
    for c in chosen:
        traj, _gravity = simulate_chosen(c)
        models = []
        for name, p in predictors:
            frames, errors = rollout_frames(p, traj, history)
            models.append(
                {
                    "name": name,
                    "label": MODEL_LABELS[name],
                    "members": [frames],
                    "mean_error_px": errors,
                }
            )
        doc = {
            "version": DATA_VERSION,
            "replay": c.replay_id,
            "history": history,
            "models": models,
            "checkpoints": info,
        }
        sizes[f"{c.replay_id}.json"] = write_json(out_dir / f"{c.replay_id}.json", doc)
    return sizes


# --- stage 3: guess items ---


def pushed_in_first(action: np.ndarray, budget: int) -> np.ndarray:
    """[MAX_OBJ] bool: pushed in at least one of the first `budget` experiments (same rule as
    `pushed_in_context` in scripts/eval_context.py, for one scene)."""
    out = np.zeros(MAX_OBJ, dtype=bool)
    for e in range(budget):
        i = int(round(float(action[e, 0])))
        if i >= 0:
            out[i] = True
    return out


def export_guess(
    web: Path,
    data_dir: Path,
    split: str,
    checkpoint: Path,
    budgets: Sequence[int],
    n_items: int,
) -> tuple[dict[str, int], dict[str, Any]]:
    import torch

    from curio.data.multi import load_multi_split, multi_actions
    from curio.models.latent_dynamics import LatentDynamics
    from curio.train.context_trainer import MultiTensors, infer_z_budget
    from curio.train.trainer import load_checkpoint

    out_dir = web / "public" / "guess"
    clear_json(out_dir)
    model, ckpt = load_checkpoint(checkpoint)
    if not isinstance(model, LatentDynamics) or not model.impulse_head:
        raise SystemExit(f"{checkpoint} is not a LatentDynamics checkpoint with an impulse head")
    raw = load_multi_split(data_dir, split)
    if raw["n_experiments"] < max(budgets):
        raise SystemExit(f"{split} has {raw['n_experiments']} experiments < budget {max(budgets)}")
    preset = raw["preset"]

    picked: list[int] = []
    for i in range(len(raw["scene_seed"])):
        if int(raw["mask"][i].sum()) < GUESS_MIN_OBJECTS:
            continue
        s = scene_stats(
            raw["obs"][i, 0],
            raw["mask"][i],
            raw["contacts"][i, 0],
            raw["statics"][i],
            raw["static_mask"][i],
            raw["action"][i, 0],
        )
        if is_interesting(s):
            picked.append(i)
        if len(picked) == n_items:
            break
    if len(picked) < n_items:
        raise RuntimeError(f"only {len(picked)} guess scenes in {split} meet the rule")

    # Inputs only, as in eval_context.py: MultiTensors never copies hidden or contacts.
    sub = {k: raw[k][picked] for k in ("obs", "action", "mask", "statics", "static_mask")}
    data = MultiTensors.from_multi(sub)
    est: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for b in budgets:
            z = infer_z_budget(model, data, b)
            est[b] = model.mass_estimate(z, data.obs[:, 0, 0]).double().numpy()

    sizes: dict[str, int] = {}
    items: list[dict[str, Any]] = []
    for row, i in enumerate(picked):
        seed = int(raw["scene_seed"][i])
        mask = np.asarray(raw["mask"][i], dtype=bool)
        ids = np.flatnonzero(mask)
        scene = generate_scene(seed, RANGES[preset])
        act = multi_actions(seed, scene.n_objects, 1)[0]
        traj = simulate(scene, act)
        # The shown experiment must be the stored experiment 0 Curio read as context.
        drift = float(np.abs(traj.obs[:, mask, :2] - raw["obs"][i, 0][:, mask, :2]).max())
        if drift > 1e-2:
            raise RuntimeError(f"{split} scene {i}: re-simulation differs from data by {drift} px")
        replay = replay_from_trajectory(
            traj, preset=preset, gravity=scene.gravity, decimals=DECIMALS, include_hidden=True
        )
        hidden = np.asarray(raw["hidden"][i], dtype=np.float64)
        item_id = f"{split.replace('_', '-')}-{i}"
        doc = {
            "version": DATA_VERSION,
            "replay": replay,
            "pushed_object": int(act.object_id),
            "truth": [
                {
                    "mass": round(float(hidden[j, 0]), DECIMALS),
                    "friction": round(float(hidden[j, 1]), DECIMALS),
                    "elasticity": round(float(hidden[j, 2]), DECIMALS),
                }
                for j in ids
            ],
            "curio": [
                {
                    "budget": int(b),
                    "mass": [round(float(est[b][row, j]), DECIMALS) for j in ids],
                    "pushed": [bool(v) for v in pushed_in_first(raw["action"][i], b)[ids]],
                }
                for b in budgets
            ],
            "model": rel(checkpoint),
            "split": split,
            "scene_index": i,
            "shown_experiment": 0,
            "mass_range": list(RANGES[preset].mass),
        }
        name = f"{item_id}.json"
        sizes[name] = write_json(out_dir / name, doc)
        items.append({"id": item_id, "file": f"guess/{name}"})
    index = {
        "version": DATA_VERSION,
        "items": items,
        "split": split,
        "model": rel(checkpoint),
        "model_step": ckpt.get("step"),
        "budgets": [int(b) for b in budgets],
        "selection": (
            f"first {n_items} scenes of {split} in row order with at least {GUESS_MIN_OBJECTS} "
            f"objects whose experiment 0 has at least {MIN_CONTACT_ONSETS} contact onsets and "
            f"{MIN_OBJECT_COLLISIONS} object-object collision"
        ),
        "estimate": (
            "mass per object = LatentDynamics.mass_estimate(z) with z inferred from the first B "
            "stored experiments of the scene (scripts/eval_context.py protocol); experiment 0 is "
            "the one shown"
        ),
        "generator": "scripts/export_site_data.py",
    }
    sizes["index.json"] = write_json(out_dir / "index.json", index, pretty=True)
    return sizes, {"split": split, "scenes": [int(i) for i in picked]}


# --- stage 4: results.json ---


def training_seed(checkpoint_path: str | None) -> int | None:
    """`train.seed` from the run's config.yaml next to a checkpoint, if that file exists."""
    if not checkpoint_path:
        return None
    cfg = REPO_ROOT / Path(norm_path(checkpoint_path)).parent / "config.yaml"
    if not cfg.is_file():
        return None
    import yaml

    data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    seed = data.get("train", {}).get("seed")
    return int(seed) if seed is not None else None


def baselines_section(paths: Sequence[Path]) -> dict[str, Any]:
    """Per-split table from `scripts/eval.py --json` files. When several files report the same
    model on the same split, the first file listed wins, and every row records its source."""
    first = load_json(paths[0])
    splits: dict[str, Any] = {}
    checkpoints: dict[str, Any] = {}
    for path in paths:
        doc = load_json(path)
        for name, ck in doc.get("checkpoints", {}).items():
            if name in checkpoints:
                continue
            prov = ck.get("provenance") or {}
            checkpoints[name] = {
                "path": norm_path(ck.get("path")),
                "step": ck.get("step"),
                "model_class": ck.get("model_class"),
                "train_data": prov.get("train"),
                "training_seed": training_seed(ck.get("path")),
                "source": rel(path),
            }
        for split, entry in doc.get("splits", {}).items():
            s = splits.setdefault(
                split, {"preset": entry.get("preset"), "n": entry.get("n"), "models": {}}
            )
            for model, metrics in entry.get("results", {}).items():
                if model in s["models"]:
                    continue
                note = entry.get("not_implemented", {}).get(model)
                s["models"][model] = {
                    "label": BASELINE_LABELS.get(model, model),
                    "metrics": metrics or None,
                    "note": note,
                    "source": rel(path),
                }
    for s in splits.values():
        order = [m for m in BASELINE_ORDER if m in s["models"]]
        order += [m for m in s["models"] if m not in order]
        s["models"] = [{"name": m, **s["models"][m]} for m in order]
    return {
        "source": [rel(p) for p in paths],
        "units": first.get("units"),
        "protocol": first.get("protocol"),
        "checkpoints": checkpoints,
        "split_order": list(splits),
        "splits": splits,
    }


ROLL_KEYS: tuple[str, ...] = ("roll@1", "roll@5", "roll@10", "roll@50", "median@50")


def rollout_block(r: Mapping[str, Any] | None) -> dict[str, Any] | None:
    return None if r is None else {k: r[k] for k in ROLL_KEYS if k in r}


def probe_block(p: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if p is None:
        return None
    targets = list(p.get("r2", {}))
    return {
        "targets": {
            t: {
                "r2": p["r2"].get(t),
                "ci95": p.get("ci95", {}).get(t),
                "r2_shuffled": p.get("r2_shuffled", {}).get(t),
                "r2_train": p.get("r2_train", {}).get(t),
            }
            for t in targets
        },
        "by_group": p.get("by_group"),
        "passes_mass_gate": p.get("passes_mass_gate"),
    }


def m4_split(entry: Mapping[str, Any], source: Path) -> dict[str, Any]:
    by_budget = []
    for b, r in entry["budgets"].items():
        by_budget.append(
            {
                "budget": int(b),
                "rollout": rollout_block(r),
                "frac_pushed": r.get("frac_pushed"),
                "probe": probe_block(r.get("probe")),
                "impulse": r.get("impulse"),
            }
        )
    by_budget.sort(key=lambda x: x["budget"])
    return {
        "source": rel(source),
        "n_scenes": entry.get("n_scenes"),
        "baseline_graph": rollout_block(entry.get("baseline")),
        "ablation": rollout_block(entry.get("ablation")),
        "ablation_impulse": entry.get("ablation_impulse"),
        "by_budget": by_budget,
    }


def m4_run(paths: Sequence[Path]) -> dict[str, Any]:
    """One context-model evaluation, possibly split across several `eval_context.py --json`
    files (one per group of splits). The first file that has a split wins."""
    docs = [(p, load_json(p)) for p in paths]
    head = docs[0][1]
    splits: dict[str, Any] = {}
    for p, d in docs:
        for k in ("checkpoint", "ablation", "baseline", "probe_split"):
            if norm_path(d.get(k)) != norm_path(head.get(k)):
                raise SystemExit(f"{p}: {k} differs from {docs[0][0]}; not one evaluation")
        for split, entry in d.get("splits", {}).items():
            splits.setdefault(split, m4_split(entry, p))
    return {
        "source": [rel(p) for p, _d in docs],
        "checkpoint": norm_path(head.get("checkpoint")),
        "ablation": norm_path(head.get("ablation")),
        "baseline": norm_path(head.get("baseline")),
        "probe_split": head.get("probe_split"),
        "training_seed": training_seed(head.get("checkpoint")),
        "split_order": list(splits),
        "splits": splits,
    }


def ood_mass_block(run: Mapping[str, Any]) -> dict[str, Any] | None:
    """The OOD-mass rows next to in-distribution ones: the probe and the mass head are fitted on
    train-range masses, so this is where they are expected to fail. Values are copied from the
    run; the mass ranges come from `curio.env.generator.RANGES`."""
    split = "multi_test_ood_mass"
    ref = "multi_test_id"
    if split not in run["splits"]:
        return None

    def rows(name: str) -> list[dict[str, Any]]:
        out = []
        for r in run["splits"][name]["by_budget"]:
            probe = (r.get("probe") or {}).get("targets", {}).get("mass", {})
            mass = ((r.get("impulse") or {}).get("mass") or {}).get("all", {})
            out.append(
                {
                    "budget": r["budget"],
                    "probe_mass_r2": probe.get("r2"),
                    "probe_mass_ci95": probe.get("ci95"),
                    "head_mass_rel_median": mass.get("rel_median"),
                    "head_mass_r2": mass.get("r2"),
                    "roll@50": (r.get("rollout") or {}).get("roll@50"),
                }
            )
        return out

    return {
        "split": split,
        "reference_split": ref if ref in run["splits"] else None,
        "train_mass_range": list(RANGES["train"].mass),
        "ood_mass_range": list(RANGES["ood_mass"].mass),
        "mass_ranges_source": "curio.env.generator.RANGES",
        "by_budget": rows(split),
        "reference_by_budget": rows(ref) if ref in run["splits"] else None,
    }


def m4_section(impulse: Sequence[Path], first: Path | None) -> dict[str, Any]:
    from curio.eval.probes import MASS_R2_TARGET

    run = m4_run(impulse)
    out: dict[str, Any] = {
        "gate": {"mass_r2_target": MASS_R2_TARGET, "source": "curio.eval.probes.MASS_R2_TARGET"},
        "impulse_head": run,
        "ood_mass": ood_mass_block(run),
    }
    if first is not None and first.is_file():
        out["first_run"] = m4_run([first])
    return out


_COV_RE = re.compile(r"coverage@([0-9.]+) ([0-9.]+)")
_NUM = r"([-+0-9.eE]+|nan|inf)"


def parse_calibration(text: str) -> dict[str, Any]:
    """Numbers of a `curio.eval.calibration.calibration_report` text block.

    WHY parse text: the active-loop summary stores calibration only as this report. The numbers
    are copied as printed (3 significant digits or 3 decimals), and the text is kept alongside.
    Handles both report formats: the older one (one Gaussian coverage line) and the newer one
    (Gaussian with the K-member reference, plus the t predictive interval).
    """
    out: dict[str, Any] = {
        "n_points": None,
        "coverage": [],
        "per_dim_90": {},
        "reliability": [],
        "nll": None,
        "nll_std_floor": None,
        "spearman": None,
        "bins": [],
        "text": text,
    }
    for line in text.splitlines():
        s = line.strip()
        if m := re.match(r"calibration over (\d+) real object-steps", s):
            out["n_points"] = int(m.group(1))
        elif "per dim:" in s:
            body = s.split("per dim:", 1)[1]
            out["per_dim_90"] = {k: float(v) for k, v in re.findall(r"(\w+) ([0-9.]+)", body)}
        elif s.startswith("reliability:"):
            out["reliability"] = [
                {"level": float(a), "coverage": float(b)}
                for a, b in re.findall(r"([0-9.]+)->([0-9.]+)", s)
            ]
        elif "coverage@" in s:
            method = "t_predictive" if s.startswith("t predictive") else "gaussian"
            ref = re.search(r"perfectly calibrated K=(\d+): ([0-9.]+) / ([0-9.]+)", s)
            for k, (lv, cv) in enumerate(_COV_RE.findall(s)):
                cell: dict[str, Any] = {"method": method, "level": float(lv), "coverage": float(cv)}
                if ref is not None:
                    cell["reference_k"] = int(ref.group(1))
                    cell["reference"] = float(ref.group(2 + k)) if k < 2 else None
                out["coverage"].append(cell)
        elif m := re.match(rf"NLL {_NUM} \(std floor {_NUM}\)", s):
            out["nll"], out["nll_std_floor"] = float(m.group(1)), float(m.group(2))
        elif m := re.match(rf"Spearman\(std, error\) {_NUM} over (\d+) points", s):
            out["spearman"] = {"rho": float(m.group(1)), "n": int(m.group(2))}
        elif m := re.match(rf"\[{_NUM}, {_NUM}\]\s+{_NUM}\s+{_NUM}\s+(\d+)$", s):
            out["bins"].append(
                {
                    "std_lo": float(m.group(1)),
                    "std_hi": float(m.group(2)),
                    "mean_std": float(m.group(3)),
                    "mean_error": float(m.group(4)),
                    "count": int(m.group(5)),
                }
            )
    return out


SETTINGS_SKIP: frozenset[str] = frozenset({"out", "workers", "threads", "json"})
"""Run arguments that do not change results (parallelism, output paths)."""


def active_section(
    run_dir: Path, engine: str, pairs: Sequence[tuple[str, str]] = ()
) -> dict[str, Any]:
    """Per-strategy, per-budget curves of an active-loop run, over whatever strategies and
    metrics its summary.json contains (new runs add strategies such as `disagreement_naive`).

    `pairs` adds paired comparisons of single (strategy, reference) pairs to `paired_against`,
    next to the comparison of every strategy with the heuristic (see `PAIRED_PAIRS`)."""
    path = run_dir / "summary.json"
    doc = load_json(path)
    meta = doc.get("meta", {})
    args = meta.get("args", {})
    summary = doc["summary"]
    strategies = list(summary)
    metrics: list[str] = []
    for s in strategies:
        for m in summary[s]:
            if m not in metrics:
                metrics.append(m)
    curves = {
        s: {
            m: sorted(
                ({"budget": int(b), **cell} for b, cell in summary[s][m].items()),
                key=lambda c: c["budget"],
            )
            for m in summary[s]
        }
        for s in strategies
    }
    seeds = [int(x) for x in str(args.get("seeds", "")).split(",") if x.strip()]
    out: dict[str, Any] = {
        "source": rel(path),
        "engine": engine,
        "preset": args.get("preset"),
        "n_scenes": args.get("scenes"),
        "seeds": seeds,
        "n_units": meta.get("n_units"),
        "budget": args.get("budget"),
        "settings": {k: v for k, v in args.items() if k not in SETTINGS_SKIP},
        "members": meta.get("members"),
        "seconds_per_run": meta.get("seconds_per_run"),
        "strategies": strategies,
        "metrics": metrics,
        "paired_reference": "random" if "random" in strategies else None,
        "curves": curves,
    }
    calib = doc.get("calibration")
    if calib:
        out["calibration"] = {
            "rounds": sorted((int(k) for k in calib), key=int),
            "by_round": {k: parse_calibration(v) for k, v in calib.items()},
        }
    for key in ("logmass_diagnostic_random", "least_pushed_share", "logmass_calibration"):
        if key in doc:
            out[key] = doc[key]
    rows_path = run_dir / "rows.json"
    if rows_path.exists():
        rows = load_json_rows(rows_path)
        paired = paired_against(rows, strategies, metrics, PAIRED_REFERENCES)
        for strategy, ref in pairs:
            if strategy not in strategies or ref not in strategies:
                continue
            one = paired_against(rows, strategies, metrics, (ref,), only=(strategy,))
            for r, by_strategy in one.items():
                paired.setdefault(r, {}).update(by_strategy)
        if paired:
            out["paired_against"] = {"source": rel(rows_path), **paired}
    return out


PAIRED_REFERENCES: tuple[str, ...] = ("heuristic",)
"""Non-random strategies every other strategy is also compared with, paired per unit. The run's
summary.json only pairs against random; whether a model-based score beats the hand-written rule
is the next question, so the exporter computes that comparison from the per-unit rows."""


def load_json_rows(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a list of per-unit rows")
    return rows


def paired_against(
    rows: Sequence[Mapping[str, Any]],
    strategies: Sequence[str],
    metrics: Sequence[str],
    references: Sequence[str],
    only: Sequence[str] | None = None,
) -> dict[str, Any]:
    """{reference: {strategy: {metric: [{budget, diff, diff_ci, n}]}}}, strategy minus reference.

    `only` limits the compared strategies (default: every strategy but the reference).

    Same statistic as the run's own paired columns (`scripts/run_active_learned.py`): the mean of
    the per-unit differences and 1.96 x their sample std / sqrt(n), over the units (seed, scene)
    that both strategies were scored on at that budget.
    """
    table: dict[tuple[str, int], dict[tuple[int, int], Mapping[str, Any]]] = {}
    for r in rows:
        key = (str(r["strategy"]), int(r["round"]))
        table.setdefault(key, {})[(int(r["seed"]), int(r["scene"]))] = r
    out: dict[str, Any] = {}
    for ref in references:
        if ref not in strategies:
            continue
        by_strategy: dict[str, Any] = {}
        for s in strategies:
            if s == ref or (only is not None and s not in only):
                continue
            by_metric: dict[str, Any] = {}
            for m in metrics:
                cells = []
                budgets = sorted({b for (st, b) in table if st == s})
                for b in budgets:
                    a, base = table.get((s, b), {}), table.get((ref, b), {})
                    units = sorted(set(a) & set(base))
                    vals = [
                        float(a[u][m]) - float(base[u][m])
                        for u in units
                        if m in a[u] and m in base[u]
                    ]
                    if len(vals) < 2:
                        continue
                    x = np.asarray(vals, dtype=float)
                    cells.append(
                        {
                            "budget": b,
                            "diff": float(x.mean()),
                            "diff_ci": float(1.96 * x.std(ddof=1) / np.sqrt(x.size)),
                            "n": int(x.size),
                        }
                    )
                if cells:
                    by_metric[m] = cells
            if by_metric:
                by_strategy[s] = by_metric
        if by_strategy:
            out[ref] = by_strategy
    return out


OOD_LEARNED_RUNS: tuple[str, ...] = tuple(
    f"results/active_learned/run4_ood_{p.removeprefix('ood_')}" for p in OOD_PRESETS
)
"""Default run directories of the learned active loop on the OOD presets, one per preset."""


def preset_shift(preset: str) -> list[dict[str, Any]]:
    """The scene-generator ranges a preset changes relative to `train`, as
    [{property, train: [lo, hi], preset: [lo, hi]}] (copied from `RANGES`)."""
    if preset not in RANGES:
        raise ValueError(f"unknown preset {preset!r}")
    train, ood = RANGES["train"], RANGES[preset]
    return [
        {"property": f, "train": list(getattr(train, f)), "preset": list(getattr(ood, f))}
        for f in train.__dataclass_fields__
        if getattr(train, f) != getattr(ood, f)
    ]


def active_ood_section(run_dirs: Sequence[Path], engine: str) -> dict[str, Any]:
    """One `active_section` per run, keyed by the run's preset, in the order given.

    Every directory must exist and name a distinct non-train preset; anything else fails loudly,
    so a stale or misnamed run cannot be published under the wrong preset.
    """
    runs: dict[str, Any] = {}
    for d in run_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"active-loop run directory not found: {d}")
        sec = active_section(d, engine)
        preset = sec.get("preset")
        if not isinstance(preset, str) or preset == "train":
            raise ValueError(f"{d}: expected an OOD preset in summary.json, got {preset!r}")
        if preset in runs:
            raise ValueError(f"{d}: preset {preset!r} given twice")
        runs[preset] = {**sec, "shift": preset_shift(preset)}
    return {"presets": list(runs), "runs": runs}


FULL_LEARNED_RUNS: tuple[str, ...] = ("results/active_learned/run5_train",) + tuple(
    f"results/active_learned/run5_ood_{p.removeprefix('ood_')}" for p in OOD_PRESETS
)
"""Default run directories of the full-size learned comparison (500 scenes x 5 seeds per preset,
members with the learned log-mass variance head): the train preset, then each OOD preset."""

PAIRED_PAIRS: tuple[tuple[str, str], ...] = (
    ("info_gain_learned", "info_gain"),
    ("disagreement_learned", "disagreement"),
)
"""(strategy, reference) pairs compared per unit in the full-size runs: each score that uses the
learned per-member variance against the same score with the hand-given prior variance. Whether
the learned variance changes anything is the question those runs add, so the site needs the
paired difference, not two means read side by side."""

LOGMASS_CHECK: Path = REPO_ROOT / "results/active_learned/logmass_check.json"
"""Default `scripts/check_logmass_var.py --json` output: the acceptance check of the variance
head the full-size runs use."""


def active_full_section(run_dirs: Sequence[Path], engine: str) -> dict[str, Any]:
    """One `active_section` per run (train preset included), keyed by preset, in the order given.

    WHY a section apart from `active_learned` / `active_learned_ood`: these runs use other
    members (with the variance head), other strategies and another scale, so mixing them into the
    older sections would put numbers from different models side by side. Same checks as
    `active_ood_section`: every directory must exist and name a distinct preset.
    """
    runs: dict[str, Any] = {}
    for d in run_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"active-loop run directory not found: {d}")
        sec = active_section(d, engine, PAIRED_PAIRS)
        preset = sec.get("preset")
        if not isinstance(preset, str):
            raise ValueError(f"{d}: no preset in summary.json")
        if preset in runs:
            raise ValueError(f"{d}: preset {preset!r} given twice")
        runs[preset] = {**sec, "shift": preset_shift(preset) if preset != "train" else []}
    if "train" not in runs:
        raise ValueError("the full-size comparison needs a train-preset run")
    return {"presets": list(runs), "runs": runs}


LOGMASS_STRATA: tuple[str, ...] = ("c0", "c0_b0", "c1_nu0", "c1_nu1", "c2", "c3p", "c1p", "all")
"""Strata of `scripts/check_logmass_var.py` copied to the site (c = pushes of the queried object
in the context; c0 never pushed, c1p pushed at least once, all = every row)."""


def logmass_check_section(path: Path) -> dict[str, Any]:
    """The ensemble's numbers and the pass/fail list of the variance-head acceptance check.

    Per-member strata are left out: the criteria are judged on the ensemble, and the page shows
    only what the verdict rests on. A failed criterion is copied exactly like a passed one.

    WHY two lookup numbers: the check compares the head with a lookup table by push count, and
    that comparison was changed after the head had failed it. `nll_lookup` is the current rule
    (each member's own table, aggregated across members like the heads); `nll_lookup_mixture_mean`
    is the original rule (one table fitted on the ensemble mean's residuals), which is also how
    the deployed `info_gain_learned` aggregates. Both are published so neither can hide the other.
    The per-member NLL pair shows how each member compares with its own table.
    """
    doc = load_json(path)
    ens = doc["ensemble"]
    return {
        "source": rel(path),
        "members": doc.get("members"),
        "split": doc.get("split"),
        "n_scenes": doc.get("scenes"),
        "budgets": doc.get("budgets"),
        "accepted": doc.get("accepted"),
        "criteria": doc.get("criteria", []),
        "strata": {k: ens[k] for k in LOGMASS_STRATA if k in ens},
        "c0_by_budget": ens.get("c0_by_budget"),
        "nll_head": ens.get("nll_head_same_rows"),
        "nll_lookup": ens.get("nll_lookup"),
        "nll_lookup_mixture_mean": ens.get("nll_lookup_mixture_mean"),
        "per_member_nll": [
            {
                "member": norm_path(name),
                "nll_head": m.get("nll_head_same_rows"),
                "nll_lookup": m.get("nll_lookup"),
            }
            for name, m in zip(doc.get("members") or [], doc.get("per_member") or [], strict=True)
        ],
    }


LOGMASS_CHECK_FIRST_COMMIT: str = "de095480b95794500f0278e4435ffec26bd1af66"
"""Commit whose committed results.json holds the check of the FIRST variance heads (push counts
only). Those heads are the ones the full-size runs used; they were later retrained in place
(the old checkpoints moved to `ctx_var_v1`) and their check file was overwritten, so the only
copy of their numbers is the site data generated from it at the time. Read through `git show`,
never retyped."""


def logmass_check_first_section(commit: str) -> dict[str, Any]:
    """The `logmass_check` section of `apps/web/src/data/results.json` at `commit`, unchanged,
    plus where it was copied from. Fails if git or the section is missing."""
    spec = f"{commit}:apps/web/src/data/results.json"
    text = git("show", spec)
    if text is None:
        raise FileNotFoundError(f"git show {spec} failed; the first variance-head check is there")
    sec = json.loads(text).get("logmass_check")
    if not isinstance(sec, dict):
        raise ValueError(f"{spec} has no logmass_check section")
    return {**sec, "copied_from": f"git:{spec}"}


MASS_DIAGNOSIS_BEFORE: Path = REPO_ROOT / "results/active_learned/ood_mass_diagnosis.json"
MASS_DIAGNOSIS_AFTER: Path = REPO_ROOT / "results/active_learned/ood_mass_diagnosis_skip.json"
"""`scripts/diagnose_ood_mass.py` outputs: members without (before) and with (after) the direct
mass-evidence path, on the same scenes and pushes."""


def mass_diagnosis_section(before: Path, after: Path) -> dict[str, Any]:
    """Both diagnosis files, copied whole except the wall time (not a result)."""

    def one(path: Path) -> dict[str, Any]:
        doc = load_json(path)
        meta = {k: v for k, v in doc.get("meta", {}).items() if k != "wall_seconds"}
        meta["members"] = [norm_path(m) for m in meta.get("members", [])]
        return {
            "source": rel(path),
            "meta": meta,
            "per_preset": doc["per_preset"],
            "probe": doc.get("probe"),
        }

    return {"before": one(before), "after": one(after)}


MASS_EVIDENCE_PILOT: Path = REPO_ROOT / "runs/ens_skip_pilot/g0/s11/ctx_imp/last.pt"
"""The pilot member trained with the evidence gain started at 0 instead of 1 (same seed and data
as member s11): what training alone does to the gain."""


def mass_evidence_section(members: Sequence[str], pilot: Path) -> dict[str, Any]:
    """Learned weights of the direct mass-evidence path, read from the checkpoints.

    WHY from the checkpoints: the claim "the gain stayed near 1" is about these weights, and no
    eval file records them. `gain_init` comes from the run's config.yaml next to the checkpoint.
    Column order is `curio.models.latent_dynamics.MASS_EVIDENCE_FEATURES`.
    """
    import torch
    import yaml

    names = ("gain", "has_ev", "has_ref", "log1p_n")

    def one(path: Path) -> dict[str, Any]:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        w = ck["state_dict"]["evidence_head.weight"].reshape(-1).tolist()
        if len(w) != len(names):
            raise ValueError(f"{path}: evidence_head has {len(w)} weights, expected {len(names)}")
        cfg = yaml.safe_load((path.parent / "config.yaml").read_text(encoding="utf-8")) or {}
        return {
            "checkpoint": rel(path),
            "step": ck.get("step"),
            "gain_init": (cfg.get("model") or {}).get("evidence_gain_init"),
            "weights": dict(zip(names, (float(x) for x in w), strict=True)),
        }

    rows = [one(REPO_ROOT / norm_path(m)) for m in members]
    return {
        "features": list(names),
        "members": rows,
        "pilot_zero_init": one(pilot) if pilot.is_file() else None,
    }


EVIDENCE_LEARNED_RUNS: tuple[str, ...] = (
    "results/active_learned/run7_smoke_train",
    "results/active_learned/run7_smoke_ood_mass",
)
"""Small runs (60 scenes x 2 seeds) of the learned loop with the members that have the direct
mass-evidence path: the training range and heavier objects."""


def fit_engine_section(paths: Sequence[Path]) -> dict[str, Any]:
    """Summaries of `scripts/fit_engine.py --json` files (per-scene fits are left out)."""
    runs = []
    for p in paths:
        d = load_json(p)
        a = d.get("args", {})
        runs.append(
            {
                "source": rel(p),
                "preset": a.get("preset"),
                "n_scenes": a.get("scenes"),
                "seed": a.get("seed"),
                "budgets": a.get("budgets"),
                "config": d.get("config"),
                "summary": d.get("summary"),
            }
        )
    return {"runs": runs}


def export_results(web: Path, args: argparse.Namespace) -> dict[str, int]:
    baselines = baselines_section(args.baselines_json)
    m4 = m4_section(args.m4_json, args.m4_first_json)
    sections: dict[str, Any] = {
        "baselines": baselines,
        "m4": m4,
        "active_fitted": active_section(args.active_fitted, "fitted_engine"),
        "active_learned": active_section(args.active_learned, "learned_ensemble"),
        "active_learned_ood": active_ood_section(args.active_learned_ood, "learned_ensemble"),
        "active_learned_full": active_full_section(args.active_learned_full, "learned_ensemble"),
        "logmass_check": logmass_check_section(args.logmass_check),
        "logmass_check_first": logmass_check_first_section(args.logmass_check_first_commit),
        "mass_diagnosis": mass_diagnosis_section(
            args.mass_diagnosis_before, args.mass_diagnosis_after
        ),
        "logmass_check_new": logmass_check_section(args.logmass_check_new),
        "active_learned_evidence": active_full_section(
            args.active_learned_evidence, "learned_ensemble"
        ),
    }
    sections["mass_evidence"] = mass_evidence_section(
        sections["mass_diagnosis"]["after"]["meta"]["members"], args.mass_evidence_pilot
    )
    omitted: dict[str, str] = {}
    if args.fit_engine_json:
        sections["fit_engine"] = fit_engine_section(args.fit_engine_json)
    else:
        omitted["fit_engine"] = (
            "no scripts/fit_engine.py --json output was given; fitted-engine identifiability "
            "numbers are not in any results file"
        )

    def counts(sec: str) -> dict[str, Any]:
        """Source files plus the scene and seed counts each section's source records."""
        v = sections[sec]
        if sec == "baselines":
            return {
                "source": v["source"],
                "n_experiments_per_split": {k: s["n"] for k, s in v["splits"].items()},
                "training_seeds": {k: c["training_seed"] for k, c in v["checkpoints"].items()},
                "data_base_seed": {
                    k: (c["train_data"] or {}).get("base_seed") for k, c in v["checkpoints"].items()
                },
            }
        if sec == "m4":
            run = v["impulse_head"]
            first = v.get("first_run")
            return {
                "source": run["source"] + (first["source"] if first else []),
                "n_scenes_per_split": {k: s["n_scenes"] for k, s in run["splits"].items()},
                "training_seed": run["training_seed"],
                "probe_split": run["probe_split"],
            }
        if sec == "fit_engine":
            return {
                "source": [r["source"] for r in v["runs"]],
                "runs": [{"n_scenes": r["n_scenes"], "seed": r["seed"]} for r in v["runs"]],
            }
        if sec in ("logmass_check", "logmass_check_new"):
            return {"source": [v["source"]], "n_scenes": v["n_scenes"], "split": v["split"]}
        if sec == "logmass_check_first":
            return {"source": [v["copied_from"]], "n_scenes": v["n_scenes"], "split": v["split"]}
        if sec == "mass_diagnosis":
            return {
                "source": [v["before"]["source"], v["after"]["source"]],
                "n_scenes_per_preset": v["after"]["meta"].get("scenes_per_preset"),
                "seed": v["after"]["meta"].get("seed"),
            }
        if sec == "mass_evidence":
            rows = v["members"] + ([v["pilot_zero_init"]] if v["pilot_zero_init"] else [])
            return {"source": [r["checkpoint"] for r in rows]}
        if sec in ("active_learned_ood", "active_learned_full", "active_learned_evidence"):
            runs = [counts_active(r) for r in v["runs"].values()]
            return {
                "source": [s for r in runs for s in r["source"]],
                "runs": {p: r for p, r in zip(v["runs"], runs, strict=True)},
            }
        return counts_active(v)

    def counts_active(v: Mapping[str, Any]) -> dict[str, Any]:
        paired = v.get("paired_against")
        return {
            "source": [v["source"]] + ([paired["source"]] if paired else []),
            "n_scenes": v["n_scenes"],
            "seeds": v["seeds"],
            "n_units": v["n_units"],
        }

    doc = {
        "version": DATA_VERSION,
        "provenance": {
            **git_info(),
            "generated_at": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat(),
            "generator": "scripts/export_site_data.py",
            "sections": {k: counts(k) for k in sections},
            "omitted": omitted,
        },
        **sections,
    }
    out = web / "src" / "data" / "results.json"
    return {"results.json": write_json(out, clean(doc), pretty=True)}


# --- CLI ---


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--web", type=Path, default=WEB_DIR, help="apps/web directory")
    p.add_argument("--data", type=Path, default=REPO_ROOT / "data", help="dataset root")
    p.add_argument("--only", action="append", choices=STAGES, help="run only these stages")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads (default 1)")
    p.add_argument("--graph-checkpoint", type=Path, default=REPO_ROOT / "runs/graph/best.pt")
    p.add_argument("--mlp-checkpoint", type=Path, default=REPO_ROOT / "runs/mlp/best.pt")
    p.add_argument("--context-checkpoint", type=Path, default=REPO_ROOT / "runs/ctx_imp/best.pt")
    p.add_argument("--guess-split", default="multi_test_id")
    p.add_argument("--guess-items", type=int, default=8)
    p.add_argument("--budgets", type=int, nargs="+", default=[1, 5, 10])
    p.add_argument(
        "--baselines-json",
        type=Path,
        action="append",
        default=None,
        help="scripts/eval.py --json output (repeatable; first wins per model and split)",
    )
    p.add_argument(
        "--m4-json",
        type=Path,
        action="append",
        default=None,
        help="eval_context.py --json of the impulse-head model (repeatable, one per split group)",
    )
    p.add_argument("--m4-first-json", type=Path, default=REPO_ROOT / "results/m4_eval.json")
    p.add_argument("--active-fitted", type=Path, default=REPO_ROOT / "results/active/run2")
    p.add_argument(
        "--active-learned", type=Path, default=REPO_ROOT / "results/active_learned/run3_ind"
    )
    p.add_argument(
        "--active-learned-ood",
        type=Path,
        action="append",
        default=None,
        help="learned active-loop run directory on an OOD preset (repeatable; default: "
        + ", ".join(OOD_LEARNED_RUNS)
        + ")",
    )
    p.add_argument(
        "--active-learned-full",
        type=Path,
        action="append",
        default=None,
        help="full-size learned active-loop run directory, one per preset including train "
        "(repeatable; default: " + ", ".join(FULL_LEARNED_RUNS) + ")",
    )
    p.add_argument(
        "--logmass-check",
        type=Path,
        default=LOGMASS_CHECK,
        help="scripts/check_logmass_var.py --json output (the variance head's acceptance check)",
    )
    p.add_argument(
        "--logmass-check-first-commit",
        default=LOGMASS_CHECK_FIRST_COMMIT,
        help="commit whose results.json holds the check of the first variance heads",
    )
    p.add_argument(
        "--logmass-check-new",
        type=Path,
        default=REPO_ROOT / "results/active_learned/logmass_check_skip.json",
        help="check_logmass_var.py --json output for the members with the mass-evidence path",
    )
    p.add_argument("--mass-diagnosis-before", type=Path, default=MASS_DIAGNOSIS_BEFORE)
    p.add_argument("--mass-diagnosis-after", type=Path, default=MASS_DIAGNOSIS_AFTER)
    p.add_argument("--mass-evidence-pilot", type=Path, default=MASS_EVIDENCE_PILOT)
    p.add_argument(
        "--active-learned-evidence",
        type=Path,
        action="append",
        default=None,
        help="learned active-loop run with the mass-evidence members, one per preset including "
        "train (repeatable; default: " + ", ".join(EVIDENCE_LEARNED_RUNS) + ")",
    )
    p.add_argument(
        "--fit-engine-json",
        type=Path,
        action="append",
        default=[],
        help="scripts/fit_engine.py --json output (repeatable; section omitted if none)",
    )
    args = p.parse_args(argv)
    if args.baselines_json is None:
        args.baselines_json = [
            REPO_ROOT / "results/m3_eval.json",
            REPO_ROOT / "results/mlp_eval.json",
        ]
    if args.m4_json is None:
        args.m4_json = [
            REPO_ROOT / "results/m4_impulse_eval_a.json",
            REPO_ROOT / "results/m4_impulse_eval_b.json",
        ]
    if args.active_learned_ood is None:
        args.active_learned_ood = [REPO_ROOT / d for d in OOD_LEARNED_RUNS]
    if args.active_learned_full is None:
        args.active_learned_full = [REPO_ROOT / d for d in FULL_LEARNED_RUNS]
    if args.active_learned_evidence is None:
        args.active_learned_evidence = [REPO_ROOT / d for d in EVIDENCE_LEARNED_RUNS]
    return args


def report(stage: str, sizes: Mapping[str, int]) -> None:
    total = sum(sizes.values())
    big = max(sizes.values()) if sizes else 0
    print(f"{stage}: {len(sizes)} files, {total / 1024:.1f} KB (largest {big / 1024:.1f} KB)")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stages: Iterable[str] = args.only or STAGES
    web: Path = args.web
    if {"replays", "predictions", "guess"} & set(stages):
        import torch

        torch.set_num_threads(max(1, args.threads))
    chosen: list[Chosen] | None = None
    if {"replays", "predictions"} & set(stages):
        exclude, checked = training_seeds(args.data)
        chosen = choose_replays(exclude)
        for c in chosen:
            s = c.stats
            print(
                f"  {c.replay_id}: {s.n_objects} objects, {s.n_ramps} ramps, "
                f"pushed {s.pushed_object}, {s.contact_onsets} contact onsets, "
                f"{s.object_collisions} object collisions"
            )
        if "replays" in stages:
            report("replays", export_replays(web, chosen, checked))
        if "predictions" in stages:
            report(
                "predictions",
                export_predictions(web, chosen, args.graph_checkpoint, args.mlp_checkpoint),
            )
    if "guess" in stages:
        sizes, info = export_guess(
            web,
            args.data,
            args.guess_split,
            args.context_checkpoint,
            args.budgets,
            args.guess_items,
        )
        print(f"  guess scenes ({info['split']}): {info['scenes']}")
        report("guess", sizes)
    if "results" in stages:
        report("results", export_results(web, args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
