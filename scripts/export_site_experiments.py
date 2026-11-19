"""Export recorded runs of the learned active loop for the site's "Watch Curio experiment" page.

    uv run python scripts/export_site_experiments.py                  # 6 train + 2 ood_mass scenes
    uv run python scripts/export_site_experiments.py --threads 4 --train-scenes 6 --ood-scenes 2

Writes apps/web/public/experiments/<id>.json (one per scene) and index.json.

WHY a separate script: `scripts/export_site_data.py` publishes aggregate numbers from finished
eval runs; this one re-runs a handful of single runs of the active loop so a visitor can watch
what each strategy actually did, round by round. It uses the same loop (`run_learned_loop`), the
same ensemble members, the same strategy settings and the same unit protocol as
`scripts/run_active_learned.py` (unit = (seed, scene index); scene from
`derive_seed(seed, "active_testbed/<preset>", index)`, loop rng from
`derive_seed(seed, "active_loop", index)`, identical candidate pools for every strategy). So a
train-preset unit here is the same unit as in a `run_active_learned.py` run with seed 0, and its
per-round choices can be checked against that run's rows.json (up to float differences from a
different torch thread count, which can flip near-ties).

Scene choice is a rule, not a list: scan unit indices 0, 1, 2, ... of `--seed` and keep the first
ones with at least `--min-objects` objects (with two objects "covers every object" is trivial).

What a file holds per strategy and round: the push (object, angle, impulse), the true trajectory
it produced (index into a de-duplicated experiment table: strategies often make the same push
from the same candidate pool), and the belief after that round: each member's mass estimate, the
ensemble mean and the across-member std. The true mass is exported for comparison on the page
only; it is read from the scene after the loop has run and never reaches the model (the loop
scores against it, as in every eval run). Coordinates are rounded to 1 decimal (px), angles to
2 (rad), so a 4-object scene stays around 250 KB.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
WEB_DIR: Path = REPO_ROOT / "apps" / "web"

DATA_VERSION: int = 1
"""Version of the files written here; bump with the loader in apps/web/src/lib/experiment.ts."""

POS_DECIMALS: int = 1
ANGLE_DECIMALS: int = 2
MASS_DECIMALS: int = 3
FRAME_STRIDE: int = 2
"""Keep every 2nd recorded frame (30 fps instead of 60). A scene holds up to 40 distinct
trajectories (4 strategies x 10 rounds), and at full rate a 4-object scene is ~330 KB; at half
rate ~170 KB. `meta.fps` is set to match, so the player still plays in real time."""

DEFAULT_MEMBERS: tuple[str, ...] = tuple(
    f"runs/ens_ind/s{s}/ctx_imp/last.pt" for s in (11, 12, 13, 14, 15)
)

STRATEGIES: tuple[str, ...] = ("random", "heuristic", "info_gain", "info_gain_naive")
LABELS: dict[str, str] = {
    "random": "Random",
    "heuristic": "Heuristic",
    "info_gain": "Information gain",
    "info_gain_naive": "Information gain (spread only)",
}
DESCRIPTIONS: dict[str, str] = {
    "random": "picks one of the candidate pushes uniformly at random (the control).",
    "heuristic": (
        "a hand-written rule with no model: push the least-tested object towards its nearest "
        "neighbour or a surface."
    ),
    "info_gain": (
        "prefers the push whose imagined outcome is expected to shrink the summed mass "
        "uncertainty the most, counting a never-pushed object as having the full prior "
        "uncertainty."
    ),
    "info_gain_naive": (
        "the original information-gain score: the expected shrinkage of the spread of the "
        "members' mass estimates, with no prior for never-pushed objects."
    ),
}

# Strategy settings: the defaults of scripts/run_active_learned.py, as used for run3_ind.
N_CANDIDATES: int = 64
N_HELDOUT: int = 6
IG_CANDIDATES: int = 16
IG_NAIVE_HORIZON: int = 40
IG_NAIVE_CANDIDATES: int = 32


# --- pure helpers (tested in packages/curio/tests/test_export_site_experiments.py) ---


def pose_frames(
    obs: np.ndarray, mask: np.ndarray, stride: int = FRAME_STRIDE
) -> list[list[list[float]]]:
    """[T'][n][x, y, angle] of the real objects of one experiment's observations [T, 6, 8],
    every `stride`-th frame from frame 0, rounded for the site (x, y to `POS_DECIMALS`, angle
    to `ANGLE_DECIMALS`)."""
    ids = np.flatnonzero(np.asarray(mask, dtype=bool))
    o = np.asarray(obs, dtype=np.float64)
    return [
        [
            [
                round(float(o[t, i, 0]), POS_DECIMALS),
                round(float(o[t, i, 1]), POS_DECIMALS),
                round(float(o[t, i, 4]), ANGLE_DECIMALS),
            ]
            for i in ids
        ]
        for t in range(0, o.shape[0], stride)
    ]


def action_dict(action: np.ndarray) -> dict[str, float | int]:
    """{object_id, angle, magnitude} of an action row [3], as the replay format stores it."""
    a = np.asarray(action, dtype=np.float64)
    return {
        "object_id": int(round(float(a[0]))),
        "angle": round(float(a[1]), 3),
        "magnitude": round(float(a[2]), 3),
    }


def action_key(action: np.ndarray) -> tuple[int, float, float]:
    """Hashable identity of a push. Candidates are float32-rounded, so equal pushes from the
    same pool compare exactly; the simulator is deterministic, so equal pushes give equal
    trajectories and can share one entry of the experiment table."""
    a = np.asarray(action, dtype=np.float32)
    return int(round(float(a[0]))), float(a[1]), float(a[2])


@dataclass(frozen=True)
class Coverage:
    """How a sequence of pushes spread over a scene's objects."""

    distinct: int
    """Objects pushed at least once."""
    n_objects: int
    repeats_while_unpushed: int
    """Rounds that pushed an already-pushed object while some object had never been pushed."""
    all_pushed_by: int | None
    """First round (1-based) after which every object had been pushed; None if never."""
    max_share: float
    """Largest fraction of all rounds spent on one object."""


def coverage(pushed: Sequence[int], object_ids: Sequence[int]) -> Coverage:
    """Coverage statistics of the pushed object ids, in round order."""
    ids = set(int(i) for i in object_ids)
    seen: set[int] = set()
    repeats = 0
    done: int | None = None
    counts: dict[int, int] = {}
    for r, o in enumerate(pushed, start=1):
        o = int(o)
        if o not in ids:
            raise ValueError(f"pushed object {o} is not one of {sorted(ids)}")
        if o in seen and seen != ids:
            repeats += 1
        seen.add(o)
        counts[o] = counts.get(o, 0) + 1
        if done is None and seen == ids:
            done = r
    share = max(counts.values()) / len(pushed) if pushed else 0.0
    return Coverage(len(seen), len(ids), repeats, done, round(share, 3))


def pick_units(n_objects_of: Sequence[int], count: int, min_objects: int) -> list[int]:
    """Indices of the first `count` units whose scene has at least `min_objects` objects."""
    out = [i for i, n in enumerate(n_objects_of) if n >= min_objects][:count]
    if len(out) < count:
        raise RuntimeError(f"only {len(out)} of {count} units with >= {min_objects} objects")
    return out


def rounded(values: np.ndarray, decimals: int) -> list[float]:
    return [round(float(v), decimals) for v in np.asarray(values, dtype=np.float64)]


# --- running the loop ---


def make_strategy(name: str) -> Any:
    from curio.active.learned_strategies import (
        EnsembleInfoGainStrategy,
        NaiveEnsembleInfoGainStrategy,
    )
    from curio.active.strategies import HeuristicStrategy, RandomStrategy
    from curio.env.scene import T

    if name == "random":
        return RandomStrategy()
    if name == "heuristic":
        return HeuristicStrategy()
    if name == "info_gain":
        return EnsembleInfoGainStrategy(horizon=T, max_candidates=IG_CANDIDATES)
    if name == "info_gain_naive":
        return NaiveEnsembleInfoGainStrategy(
            horizon=IG_NAIVE_HORIZON, max_candidates=IG_NAIVE_CANDIDATES
        )
    raise SystemExit(f"unknown strategy {name!r}; choose from {STRATEGIES}")


def unit_scene(seed: int, preset: str, index: int) -> Any:
    from curio.env.generator import RANGES, generate_scene
    from curio.utils.seeding import derive_seed

    return generate_scene(derive_seed(seed, f"active_testbed/{preset}", index), RANGES[preset])


def export_unit(
    engine: Any, seed: int, preset: str, index: int, budget: int, strategies: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(scene file dict, index entry) for one unit, every strategy run on it."""
    from curio.active.learned_loop import run_learned_loop
    from curio.active.loop import HELDOUT_HORIZONS, heldout_actions_for, run_experiment
    from curio.data.replay import replay_from_trajectory
    from curio.env.generator import RANGES
    from curio.env.simulate import scene_hidden_array, simulate
    from curio.utils.seeding import derive_seed

    scene = unit_scene(seed, preset, index)
    heldout = [
        run_experiment(scene, a)
        for a in heldout_actions_for(scene.seed, N_HELDOUT, scene.n_objects)
    ]
    # Geometry and frame-0 poses in the replay format (no action, no hidden labels).
    still = replay_from_trajectory(
        simulate(scene, None, n_frames=1),
        preset=preset,
        gravity=scene.gravity,
        decimals=POS_DECIMALS,
        include_hidden=False,
    )
    experiments: list[dict[str, Any]] = []
    exp_index: dict[tuple[int, float, float], int] = {}
    runs: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    mask: np.ndarray | None = None
    for name in strategies:
        t0 = time.perf_counter()
        log_mass: list[np.ndarray] = []
        res, _ = run_learned_loop(
            scene,
            make_strategy(name),
            budget,
            np.random.default_rng(derive_seed(seed, "active_loop", index)),
            engine=engine,
            n_candidates=N_CANDIDATES,
            heldout=heldout,
            member_log_mass=log_mass,
        )
        mask = res.mask
        ids = np.flatnonzero(res.mask)
        rounds = []
        for r in range(budget + 1):
            cell: dict[str, Any] = {
                "mass_mean": rounded(res.estimates[r][ids, 0], MASS_DECIMALS),
                "mass_std": rounded(res.uncertainty[r][ids, 0], MASS_DECIMALS),
                # [K][n] each member's mass estimate (log_mass is NaN only on padded slots).
                "mass_members": [rounded(np.exp(lm[ids]), MASS_DECIMALS) for lm in log_mass[r]],
                "mass_rel_error": round(float(res.mass_rel_error[r]), 4),
                "heldout_error": {
                    str(h): round(float(res.heldout_error[r, k]), 2)
                    for k, h in enumerate(HELDOUT_HORIZONS)
                },
            }
            if r > 0:
                a = res.actions[r - 1]
                key = action_key(a)
                if key not in exp_index:
                    exp_index[key] = len(experiments)
                    experiments.append(
                        {
                            "action": action_dict(a),
                            "frames": pose_frames(res.observations[r - 1], res.mask),
                        }
                    )
                cell["experiment"] = exp_index[key]
                cell["action"] = action_dict(a)
            else:
                cell["experiment"] = None
                cell["action"] = None
            rounds.append(cell)
        pushed = [int(round(float(a[0]))) for a in res.actions]
        cov = coverage(pushed, ids.tolist())
        secs = time.perf_counter() - t0
        print(f"    {name}: pushed {''.join(map(str, pushed))} in {secs:.1f} s", flush=True)
        runs.append({"name": name, "label": LABELS[name], "rounds": rounds})
        summary[name] = {
            "pushed": pushed,
            "distinct": cov.distinct,
            "repeats_while_unpushed": cov.repeats_while_unpushed,
            "all_pushed_by": cov.all_pushed_by,
            "max_share": cov.max_share,
            "mass_rel_error_first": round(float(res.mass_rel_error[0]), 4),
            "mass_rel_error_last": round(float(res.mass_rel_error[budget]), 4),
        }
    assert mask is not None
    ids = np.flatnonzero(mask)
    # Ground truth for display and scoring only; read after every loop on this scene has run.
    true_mass = scene_hidden_array(scene)[ids, 0]
    sid = f"{preset.replace('_', '-')}-unit-{index}"
    doc = {
        "version": DATA_VERSION,
        "id": sid,
        "preset": preset,
        "unit": {"seed": seed, "index": index},
        "scene_seed": int(scene.seed),
        "meta": dict(still["meta"]),
        "statics": still["statics"],
        "objects": still["objects"],
        "initial": still["frames"][0],
        "true_mass": rounded(true_mass, MASS_DECIMALS),
        "mass_range": {
            "preset": [float(v) for v in RANGES[preset].mass],
            "train": [float(v) for v in RANGES["train"].mass],
        },
        "budget": budget,
        "experiments": experiments,
        "strategies": runs,
    }
    doc["meta"]["n_frames"] = len(experiments[0]["frames"]) if experiments else 1
    doc["meta"]["record_every"] = still["meta"]["record_every"] * FRAME_STRIDE
    doc["meta"]["fps"] = still["meta"]["fps"] / FRAME_STRIDE
    entry = {
        "id": sid,
        "file": f"experiments/{sid}.json",
        "preset": preset,
        "unit": {"seed": seed, "index": index},
        "scene_seed": int(scene.seed),
        "n_objects": int(len(ids)),
        "n_ramps": sum(1 for s in still["statics"] if s["kind"] == 2),
        "summary": summary,
    }
    return doc, entry


def aggregate(entries: Sequence[dict[str, Any]], strategies: Sequence[str]) -> dict[str, Any]:
    """Per strategy, over the exported scenes: totals and means of the per-scene summaries."""
    out: dict[str, Any] = {}
    for name in strategies:
        cells = [e["summary"][name] for e in entries]
        out[name] = {
            "n_scenes": len(cells),
            "scenes_all_pushed": sum(1 for c in cells if c["all_pushed_by"] is not None),
            "distinct_total": sum(c["distinct"] for c in cells),
            "objects_total": sum(e["n_objects"] for e in entries),
            "repeats_while_unpushed_total": sum(c["repeats_while_unpushed"] for c in cells),
            "mean_max_share": round(float(np.mean([c["max_share"] for c in cells])), 3),
            "mean_mass_rel_error_first": round(
                float(np.mean([c["mass_rel_error_first"] for c in cells])), 4
            ),
            "mean_mass_rel_error_last": round(
                float(np.mean([c["mass_rel_error_last"] for c in cells])), 4
            ),
        }
    return out


def write_json(path: Path, obj: Any) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    return path.stat().st_size


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--members", default=",".join(DEFAULT_MEMBERS), help="comma-separated paths")
    p.add_argument("--web", type=Path, default=WEB_DIR, help="apps/web directory")
    p.add_argument("--seed", type=int, default=0, help="unit seed (as run_active_learned --seeds)")
    p.add_argument("--train-scenes", type=int, default=6)
    p.add_argument("--ood-preset", default="ood_mass")
    p.add_argument("--ood-scenes", type=int, default=2)
    p.add_argument("--min-objects", type=int, default=3)
    p.add_argument("--budget", type=int, default=10)
    p.add_argument("--strategies", default=",".join(STRATEGIES))
    p.add_argument("--workers", type=int, default=4, help="processes, one scene each at a time")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads per worker")
    return p.parse_args(argv)


_ENGINE: Any = None


def _init(members: list[str], threads: int) -> None:
    """Worker initialiser: one engine per process (checkpoints load once, not once per scene)."""
    global _ENGINE
    import torch

    from curio.active.learned import LatentEnsembleEngine

    torch.set_num_threads(max(1, threads))
    _ENGINE = LatentEnsembleEngine.from_checkpoints(members)


def _run(job: tuple[int, str, int, int, tuple[str, ...]]) -> tuple[dict[str, Any], dict[str, Any]]:
    seed, preset, index, budget, strategies = job
    print(f"  {preset} unit {index}: start", flush=True)
    return export_unit(_ENGINE, seed, preset, index, budget, strategies)


def resolve(path: str) -> str:
    """A checkpoint path as given, or relative to the repo root."""
    p = Path(path)
    return str(p if p.exists() else REPO_ROOT / p)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    strategies = tuple(s.strip() for s in args.strategies.split(",") if s.strip())
    for s in strategies:
        if s not in LABELS:
            raise SystemExit(f"unknown strategy {s!r}; choose from {STRATEGIES}")
    members = [m.strip() for m in args.members.split(",") if m.strip()]
    missing = [m for m in members if not Path(resolve(m)).exists()]
    if missing:
        raise SystemExit(f"missing checkpoints: {missing}")

    plan: list[tuple[int, str, int, int, tuple[str, ...]]] = []
    for preset, count in (("train", args.train_scenes), (args.ood_preset, args.ood_scenes)):
        if count <= 0:
            continue
        scan = [unit_scene(args.seed, preset, i).n_objects for i in range(200)]
        for i in pick_units(scan, count, args.min_objects):
            plan.append((args.seed, preset, i, args.budget, strategies))

    t0 = time.perf_counter()
    init = ([resolve(m) for m in members], args.threads)
    if args.workers > 1:
        import multiprocessing

        with multiprocessing.Pool(min(args.workers, len(plan)), _init, init) as pool:
            results = pool.map(_run, plan, chunksize=1)
    else:
        _init(*init)
        results = [_run(job) for job in plan]

    out_dir = args.web / "public" / "experiments"
    if out_dir.is_dir():
        for old in out_dir.glob("*.json"):
            old.unlink()
    entries = []
    for doc, entry in results:
        size = write_json(out_dir / f"{doc['id']}.json", doc)
        entry["bytes"] = size
        entries.append(entry)
        print(f"  wrote {doc['id']}.json ({size / 1024:.0f} KB)", flush=True)
    index_doc = {
        "version": DATA_VERSION,
        "generator": "scripts/export_site_experiments.py",
        "members": members,
        "budget": args.budget,
        "n_candidates": N_CANDIDATES,
        "n_heldout": N_HELDOUT,
        "unit_seed": args.seed,
        "min_objects": args.min_objects,
        "strategies": [
            {"name": s, "label": LABELS[s], "description": DESCRIPTIONS[s]} for s in strategies
        ],
        "scenes": entries,
        "aggregate": aggregate(entries, strategies),
    }
    write_json(out_dir / "index.json", index_doc)
    print(json.dumps(index_doc["aggregate"], indent=1))
    print(f"{len(entries)} scenes in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
