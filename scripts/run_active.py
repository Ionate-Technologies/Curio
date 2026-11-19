"""Budgeted active-experimentation comparison: does choosing experiments beat random?

    uv run python scripts/run_active.py --scenes 60 --budget 10 \
        --strategies random,heuristic,expected_info --seeds 0,1 --workers 8 \
        --out results/active/run1 --max-sims 600

For every seed s and scene index i, a fresh scene is generated from
`derive_seed(s, "active_testbed/<preset>", i)` (a namespace no dataset split uses), so each
(scene, seed) pair is an independent unit. Within a unit every strategy gets the same loop rng
(`derive_seed(s, "active_loop", i)`: identical candidate pools per round) and the same held-out
experiments (fixed per scene seed), so differences between strategies are paired.

Writes to `--out`:
- `rows.csv` / `rows.json`: one row per (scene, seed, strategy, round), round 0 = prior;
- `summary.json` + `summary.txt`: per strategy and budget, mean and 95% CI over units of each
  metric, and the PAIRED difference vs random (strategy - random; negative = better) with its CI.
The hidden properties are used only for scoring, inside the loop.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import time
from pathlib import Path
from typing import Any

import numpy as np

from curio.active.engines import FittedEngineInference
from curio.active.loop import (
    HELDOUT_HORIZONS,
    heldout_actions_for,
    run_active_loop,
    run_experiment,
)
from curio.active.strategies import STRATEGIES
from curio.env.generator import RANGES, generate_scene
from curio.env.scene import HIDDEN_FEATURES
from curio.utils.seeding import derive_seed

METRICS: tuple[str, ...] = (
    *(f"{p}_ae" for p in HIDDEN_FEATURES),
    "mass_rel",
    *(f"heldout@{h}" for h in HELDOUT_HORIZONS),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--scenes", type=int, default=10)
    p.add_argument("--budget", type=int, default=10)
    p.add_argument("--strategies", default="random,heuristic,expected_info")
    p.add_argument("--preset", default="train", choices=sorted(RANGES))
    p.add_argument("--seeds", default="0")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-sims", type=int, default=600)
    p.add_argument("--n-candidates", type=int, default=64)
    p.add_argument("--n-heldout", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("results/active/run1"))
    return p.parse_args(argv)


def run_unit(
    job: tuple[int, int, str, int, tuple[str, ...], int, int, int],
) -> list[dict[str, Any]]:
    """All strategies on one (seed, scene) unit. Module-level so it pickles under spawn."""
    seed, index, preset, budget, strategies, max_sims, n_cand, n_held = job
    scene = generate_scene(derive_seed(seed, f"active_testbed/{preset}", index), RANGES[preset])
    held_act = heldout_actions_for(scene.seed, n_held, scene.n_objects)
    heldout = [run_experiment(scene, a) for a in held_act]
    rows: list[dict[str, Any]] = []
    for name in strategies:
        t0 = time.perf_counter()
        res = run_active_loop(
            scene,
            STRATEGIES[name](),
            budget,
            np.random.default_rng(derive_seed(seed, "active_loop", index)),
            engine=FittedEngineInference(max_sims=max_sims),
            n_candidates=n_cand,
            heldout=heldout,
        )
        secs = time.perf_counter() - t0
        for r in range(budget + 1):
            row: dict[str, Any] = {
                "seed": seed,
                "scene": index,
                "scene_seed": scene.seed,
                "n_objects": scene.n_objects,
                "strategy": name,
                "round": r,
                "seconds": secs,
            }
            if r > 0:
                a = res.actions[r - 1]
                row.update(object_id=int(a[0]), angle=float(a[1]), magnitude=float(a[2]))
                row["chosen_index"] = int(res.chosen_index[r - 1])
            for p, pname in enumerate(HIDDEN_FEATURES):
                row[f"{pname}_ae"] = float(res.prop_abs_error[r, p])
            row["mass_rel"] = float(res.mass_rel_error[r])
            for k, h in enumerate(HELDOUT_HORIZONS):
                row[f"heldout@{h}"] = float(res.heldout_error[r, k])
            row["estimates"] = res.estimates[r][res.mask].tolist()
            row["uncertainty"] = res.uncertainty[r][res.mask].tolist()
            rows.append(row)
    return rows


def _ci(x: np.ndarray) -> tuple[float, float]:
    """Mean and 95% half-width (normal approx., ddof 1) over units."""
    x = x[np.isfinite(x)]
    if x.size < 2:
        return float(x.mean()) if x.size else float("nan"), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(x.size))


def summarise(
    rows: list[dict[str, Any]], strategies: tuple[str, ...], budget: int
) -> dict[str, Any]:
    """{strategy: {metric: {round: {mean, ci, diff, diff_ci, n}}}} with paired diffs vs random."""
    table: dict[tuple[str, int, int, int], dict[str, Any]] = {
        (r["strategy"], r["seed"], r["scene"], r["round"]): r for r in rows
    }
    units = sorted({(r["seed"], r["scene"]) for r in rows})
    out: dict[str, Any] = {}
    for s in strategies:
        out[s] = {}
        for m in METRICS:
            out[s][m] = {}
            for rd in range(budget + 1):
                v = np.array([table[(s, a, b, rd)][m] for a, b in units])
                mean, ci = _ci(v)
                cell = {"mean": mean, "ci": ci, "n": len(units)}
                if "random" in strategies and s != "random":
                    base = np.array([table[("random", a, b, rd)][m] for a, b in units])
                    cell["diff"], cell["diff_ci"] = _ci(v - base)
                out[s][m][str(rd)] = cell
    return out


def format_summary(summary: dict[str, Any], budget: int, title: str) -> str:
    lines = [
        title,
        "",
        "mean [95% CI half-width]; d = paired (strategy - random), negative = better",
    ]
    for m in METRICS:
        lines += ["", f"== {m} =="]
        names = list(summary)
        lines.append("B   " + "".join(f"{n:>34}" for n in names))
        for rd in range(budget + 1):
            cells = []
            for n in names:
                c = summary[n][m][str(rd)]
                txt = f"{c['mean']:.3f}+-{c['ci']:.3f}"
                if "diff" in c:
                    txt += f" d{c['diff']:+.3f}+-{c['diff_ci']:.3f}"
                cells.append(f"{txt:>34}")
            lines.append(f"{rd:<4}" + "".join(cells))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    strategies = tuple(s.strip() for s in args.strategies.split(",") if s.strip())
    for s in strategies:
        if s not in STRATEGIES:
            raise SystemExit(f"unknown strategy {s!r}; choose from {sorted(STRATEGIES)}")
    seeds = [int(s) for s in args.seeds.split(",")]
    jobs = [
        (
            seed,
            i,
            args.preset,
            args.budget,
            strategies,
            args.max_sims,
            args.n_candidates,
            args.n_heldout,
        )
        for seed in seeds
        for i in range(args.scenes)
    ]
    t0 = time.perf_counter()
    if args.workers > 1:
        with multiprocessing.Pool(args.workers) as pool:
            chunks = pool.map(run_unit, jobs, chunksize=1)
    else:
        chunks = [run_unit(j) for j in jobs]
    wall = time.perf_counter() - t0
    rows = [r for c in chunks for r in c]
    args.out.mkdir(parents=True, exist_ok=True)
    flat_keys = [k for k in rows[0] if k not in ("estimates", "uncertainty")]
    flat_keys += [
        k for k in ("object_id", "angle", "magnitude", "chosen_index") if k not in flat_keys
    ]
    with (args.out / "rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=flat_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (args.out / "rows.json").write_text(json.dumps(rows))
    summary = summarise(rows, strategies, args.budget)
    secs = {
        s: float(np.mean([r["seconds"] for r in rows if r["strategy"] == s and r["round"] == 0]))
        for s in strategies
    }
    meta = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "wall_seconds": wall,
        "seconds_per_run": secs,
        "n_units": len(jobs),
    }
    (args.out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=1))
    title = (
        f"active loop, fitted engine (max_sims {args.max_sims}), preset {args.preset}, "
        f"{args.scenes} scenes x seeds {seeds} = {len(jobs)} units, budget {args.budget}, "
        f"{args.n_candidates} candidates, {args.n_heldout} held-out; {wall:.0f} s wall; "
        f"s/run {', '.join(f'{k} {v:.1f}' for k, v in secs.items())}"
    )
    text = format_summary(summary, args.budget, title)
    (args.out / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
