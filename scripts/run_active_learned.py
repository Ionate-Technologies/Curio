"""Active-experimentation comparison with the LEARNED ensemble as the agent's model (Milestone 5).

    uv run python scripts/run_active_learned.py --members runs/ctx_imp/last.pt,runs/ens/m1/last.pt \
        --scenes 60 --budget 10 --strategies random,heuristic,disagreement,info_gain \
        --workers 12 --out results/active_learned/run1 --json

Same testbed protocol as `scripts/run_active.py`: unit (seed s, scene i) = a fresh scene from
`derive_seed(s, "active_testbed/<preset>", i)`; every strategy in a unit gets the same loop rng
(`derive_seed(s, "active_loop", i)`: identical candidate pools) and the same held-out
experiments, so strategy differences are PAIRED. The loop is `run_learned_loop` (the protocol of
`run_active_loop`, with batched held-out scoring). Pymunk runs only for the chosen experiment
and the held-out set.

Metrics per budget (round 0 = prior): `mass_rel` (|m_est - m| / m, ensemble-mean mass),
`heldout@10` / `heldout@50` (px, ensemble-mean prediction from the pre-impulse state, i.e. from
the model's own predicted frame 0), `mass_spread` (across-member std of mass, mean over real
objects). Friction / elasticity are not reported: the learned model has no explicit estimate.
Calibration of the ensemble (curio.eval.calibration) on held-out experiments at round 0 and at
the final round of the `random` runs. Writes rows.json, summary.json, summary.txt to --out.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from curio.active.learned import LatentEnsembleEngine
from curio.active.learned_loop import run_learned_loop
from curio.active.learned_strategies import EnsembleDisagreementStrategy, EnsembleInfoGainStrategy
from curio.active.loop import HELDOUT_HORIZONS, heldout_actions_for, run_experiment
from curio.active.strategies import HeuristicStrategy, RandomStrategy
from curio.env.generator import RANGES, generate_scene
from curio.eval.calibration import calibration_report
from curio.utils.seeding import derive_seed

METRICS: tuple[str, ...] = (
    "mass_rel",
    *(f"heldout@{h}" for h in HELDOUT_HORIZONS),
    "mass_spread",
)
NAMES: tuple[str, ...] = ("random", "heuristic", "disagreement", "info_gain")

_ENGINE: LatentEnsembleEngine | None = None
_OPTS: dict[str, int] = {}


def make_strategy(name: str) -> Any:
    if name == "random":
        return RandomStrategy()
    if name == "heuristic":
        return HeuristicStrategy()
    if name == "disagreement":
        return EnsembleDisagreementStrategy(horizon=_OPTS["dis_horizon"])
    if name == "info_gain":
        return EnsembleInfoGainStrategy(
            horizon=_OPTS["ig_horizon"], max_candidates=_OPTS["ig_candidates"]
        )
    raise SystemExit(f"unknown strategy {name!r}; choose from {NAMES}")


def _init(members: list[str], opts: dict[str, int], threads: int) -> None:
    global _ENGINE
    torch.set_num_threads(threads)
    _ENGINE = LatentEnsembleEngine.from_checkpoints(members)
    _OPTS.update(opts)


def run_unit(job: tuple[int, int, str, int, tuple[str, ...], int, int]) -> dict[str, Any]:
    """All strategies on one (seed, scene) unit; rows + calibration arrays."""
    seed, index, preset, budget, strategies, n_cand, n_held = job
    assert _ENGINE is not None
    scene = generate_scene(derive_seed(seed, f"active_testbed/{preset}", index), RANGES[preset])
    heldout = [
        run_experiment(scene, a) for a in heldout_actions_for(scene.seed, n_held, scene.n_objects)
    ]
    rows: list[dict[str, Any]] = []
    calib: dict[str, Any] = {}
    f = max(HELDOUT_HORIZONS) + 1
    for name in strategies:
        t0 = time.perf_counter()
        res, kept = run_learned_loop(
            scene,
            make_strategy(name),
            budget,
            np.random.default_rng(derive_seed(seed, "active_loop", index)),
            engine=_ENGINE,
            n_candidates=n_cand,
            heldout=heldout,
            keep_member_predictions=(name == "random"),
        )
        secs = time.perf_counter() - t0
        if kept:
            target = np.stack([np.asarray(h["obs"][1:f, :, :4]) for h in heldout])
            for rd in (0, budget):
                mem = kept[rd][:, :, 1:, :, :4]  # frames 1..50, state only
                calib[str(rd)] = (mem.mean(0), mem.std(0), target, res.mask)
        for r in range(budget + 1):
            row: dict[str, Any] = {
                "seed": seed,
                "scene": index,
                "n_objects": scene.n_objects,
                "strategy": name,
                "round": r,
                "seconds": secs,
                "mass_rel": float(res.mass_rel_error[r]),
                "mass_spread": float(np.mean(res.uncertainty[r][res.mask, 0])),
            }
            for k, h in enumerate(HELDOUT_HORIZONS):
                row[f"heldout@{h}"] = float(res.heldout_error[r, k])
            if r > 0:
                a = res.actions[r - 1]
                row.update(object_id=int(a[0]), angle=float(a[1]), magnitude=float(a[2]))
            rows.append(row)
    return {"rows": rows, "calib": calib}


def _ci(x: np.ndarray) -> tuple[float, float]:
    """Mean and 95% half-width (normal approx., ddof 1) over units."""
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (float(x.mean()) if x.size else float("nan")), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(x.size))


def summarise(rows: list[dict[str, Any]], strategies: tuple[str, ...], budget: int) -> dict:
    """{strategy: {metric: {round: {mean, ci, n[, diff, diff_ci]}}}}; diff = paired vs random
    (strategy - random, negative = better), plus diff vs disagreement for info_gain."""
    table = {(r["strategy"], r["seed"], r["scene"], r["round"]): r for r in rows}
    units = sorted({(r["seed"], r["scene"]) for r in rows})
    out: dict[str, Any] = {}
    for s in strategies:
        out[s] = {}
        for m in METRICS:
            out[s][m] = {}
            for rd in range(budget + 1):
                v = np.array([table[(s, a, b, rd)][m] for a, b in units])
                mean, ci = _ci(v)
                cell: dict[str, float] = {"mean": mean, "ci": ci, "n": len(units)}
                for ref, key in (("random", "diff"), ("disagreement", "diff_dis")):
                    if ref in strategies and s != ref and (key == "diff" or s == "info_gain"):
                        base = np.array([table[(ref, a, b, rd)][m] for a, b in units])
                        cell[key], cell[key + "_ci"] = _ci(v - base)
                out[s][m][str(rd)] = cell
    return out


def format_summary(summary: dict[str, Any], budget: int, title: str) -> str:
    lines = [
        title,
        "",
        "mean+-95%CI; d = paired (strategy - random), negative = better;"
        " dD = info_gain - disagreement",
    ]
    for m in METRICS:
        lines += ["", f"== {m} =="]
        names = list(summary)
        lines.append("B   " + "".join(f"{n:>32}" for n in names))
        for rd in range(budget + 1):
            cells = []
            for n in names:
                c = summary[n][m][str(rd)]
                txt = f"{c['mean']:.3f}+-{c['ci']:.3f}"
                if "diff" in c:
                    txt += f" d{c['diff']:+.3f}+-{c['diff_ci']:.3f}"
                cells.append(f"{txt:>32}")
            line = f"{rd:<4}" + "".join(cells)
            ig = summary.get("info_gain", {}).get(m, {}).get(str(rd), {})
            if "diff_dis" in ig:
                line += f"   dD {ig['diff_dis']:+.3f}+-{ig['diff_dis_ci']:.3f}"
            lines.append(line)
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--members", required=True, help="comma-separated checkpoint paths")
    p.add_argument("--scenes", type=int, default=10)
    p.add_argument("--budget", type=int, default=10)
    p.add_argument("--strategies", default=",".join(NAMES))
    p.add_argument("--preset", default="train", choices=sorted(RANGES))
    p.add_argument("--seeds", default="0")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    p.add_argument("--n-candidates", type=int, default=64)
    p.add_argument("--n-heldout", type=int, default=6)
    p.add_argument("--dis-horizon", type=int, default=30)
    p.add_argument("--ig-horizon", type=int, default=40)
    p.add_argument("--ig-candidates", type=int, default=32)
    p.add_argument("--out", type=Path, default=Path("results/active_learned/run1"))
    p.add_argument("--json", action="store_true", help="also print summary.json to stdout")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    strategies = tuple(s.strip() for s in args.strategies.split(",") if s.strip())
    for s in strategies:
        if s not in NAMES:
            raise SystemExit(f"unknown strategy {s!r}; choose from {NAMES}")
    members = [m.strip() for m in args.members.split(",") if m.strip()]
    opts = {
        "dis_horizon": args.dis_horizon,
        "ig_horizon": args.ig_horizon,
        "ig_candidates": args.ig_candidates,
    }
    seeds = [int(s) for s in args.seeds.split(",")]
    jobs = [
        (seed, i, args.preset, args.budget, strategies, args.n_candidates, args.n_heldout)
        for seed in seeds
        for i in range(args.scenes)
    ]
    t0 = time.perf_counter()
    init = (members, opts, args.threads)
    if args.workers > 1:
        with multiprocessing.Pool(args.workers, initializer=_init, initargs=init) as pool:
            outs = pool.map(run_unit, jobs, chunksize=1)
    else:
        _init(*init)
        outs = [run_unit(j) for j in jobs]
    wall = time.perf_counter() - t0
    rows = [r for o in outs for r in o["rows"]]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rows.json").write_text(json.dumps(rows))
    summary = summarise(rows, strategies, args.budget)
    secs = {
        s: float(np.mean([r["seconds"] for r in rows if r["strategy"] == s and r["round"] == 0]))
        for s in strategies
    }
    calib_txt: dict[str, str] = {}
    for rd in ("0", str(args.budget)):
        parts = [o["calib"][rd] for o in outs if rd in o["calib"]]
        if parts:
            mean, std, tgt = (np.concatenate([p[i] for p in parts]) for i in range(3))
            mask = np.concatenate([np.repeat(p[3][None], p[0].shape[0], 0) for p in parts])
            calib_txt[rd] = calibration_report(mean, std, tgt, mask)
    meta = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "members": members,
        "wall_seconds": wall,
        "seconds_per_run": secs,
        "n_units": len(jobs),
    }
    payload = {"meta": meta, "summary": summary, "calibration": calib_txt}
    (args.out / "summary.json").write_text(json.dumps(payload, indent=1))
    title = (
        f"active loop, learned ensemble K={len(members)}, preset {args.preset}, {args.scenes} "
        f"scenes x seeds {seeds} = {len(jobs)} units, budget {args.budget}, {args.n_candidates} "
        f"candidates, {args.n_heldout} held-out; {wall:.0f} s wall; s/run "
        + ", ".join(f"{k} {v:.1f}" for k, v in secs.items())
    )
    text = format_summary(summary, args.budget, title)
    for rd, txt in calib_txt.items():
        text += f"\n\n== ensemble calibration on held-out frames 1-50, random runs, round {rd} ==\n"
        text += txt
    (args.out / "summary.txt").write_text(text)
    print(text)
    if args.json:
        print(json.dumps(payload))


if __name__ == "__main__":
    main()
