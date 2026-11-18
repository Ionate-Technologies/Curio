"""Evaluate the fitted-engine baseline: property recovery and held-out rollouts vs. budget.

    uv run python scripts/fit_engine.py --scenes 100 --workers 8
    uv run python scripts/fit_engine.py --preset ood_mass --scenes 50 --workers 8 --json out.json

For each of `--scenes` fresh scenes (seeds from the namespace `fit_engine_eval/<preset>`, which
no dataset split uses) it simulates max(budgets) + `--held-out` experiments with random
float32-rounded actions, fits the hidden properties on the first B experiments for every budget
B, and reports
- property recovery over all objects of all scenes (MAE, median AE, relative mass error, R^2,
  fraction flagged identified), with a prior-mean row for reference;
- held-out rollout position error (px) 1/5/10/50 frames after frame 0 on the `--held-out`
  experiments of the same scene, with reference rows: `oracle` (true properties, same exact-
  insertion replay), `oracle_sfo` (true properties through `scene_from_observation`, the older
  replay path) and `prior_mean` (every object at the train prior mean).
Experiments are stored as float32 exactly like dataset shards, so the numbers include storage
rounding. Hidden properties are used only to score, never passed to the fit.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path
from typing import Any

import numpy as np

from curio.env.actions import Action, sample_action
from curio.env.generator import RANGES, generate_scene
from curio.env.scene import HIDDEN_FEATURES, MAX_OBJ
from curio.env.simulate import simulate
from curio.eval.identifiability import property_recovery
from curio.eval.metrics import rollout_position_error
from curio.models.baselines import scene_from_observation
from curio.models.fitted_engine import PRIOR_MEAN, FitConfig, fit_scene, predict_experiment
from curio.utils.seeding import derive_seed

HORIZONS: tuple[int, ...] = (1, 5, 10, 50)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--scenes", type=int, default=20)
    p.add_argument("--preset", default="train", choices=sorted(RANGES))
    p.add_argument("--budgets", default="1,2,3,5,10", help="comma-separated experiment budgets")
    p.add_argument("--held-out", type=int, default=6, help="held-out experiments per scene")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-sims", type=int, default=FitConfig.max_sims)
    p.add_argument("--horizon", type=int, default=FitConfig.horizon)
    p.add_argument("--clip", type=float, default=FitConfig.clip_px)
    p.add_argument("--json", type=Path, default=None, help="write summary + per-scene fits here")
    return p.parse_args(argv)


def scene_experiments(
    seed: int, preset: str, index: int, n: int
) -> tuple[list[dict[str, np.ndarray]], np.ndarray]:
    """n random experiments of fresh scene `index` (float32 storage) and its true hidden [6,3]."""
    scene = generate_scene(derive_seed(seed, f"fit_engine_eval/{preset}", index), RANGES[preset])
    rng = np.random.default_rng(derive_seed(seed, f"fit_engine_actions/{preset}", index))
    exps: list[dict[str, np.ndarray]] = []
    hidden = np.zeros((MAX_OBJ, 3))
    for _ in range(n):
        a = sample_action(rng, scene.n_objects)
        # Round to float32 before simulating, as the dataset writer does: the stored action is
        # then exactly the one that ran.
        a = Action(a.object_id, float(np.float32(a.angle)), float(np.float32(a.magnitude)))
        tr = simulate(scene, a)
        hidden = tr.hidden
        exps.append(
            {
                "obs": tr.obs.astype(np.float32),
                "action": tr.action.astype(np.float32),
                "mask": tr.mask,
                "statics": tr.statics.astype(np.float32),
                "static_mask": tr.static_mask,
            }
        )
    return exps, hidden


def _rollouts(hidden: np.ndarray, held: list[dict[str, np.ndarray]], n: int) -> np.ndarray:
    """Predicted states [len(held), n, 6, 4] for frames 1..n with properties `hidden`."""
    return np.stack(
        [
            predict_experiment(
                hidden, e["obs"][0], e["mask"], e["statics"], e["static_mask"], n + 1, e["action"]
            )[1:, :, :4]
            for e in held
        ]
    )


def run_scene(job: tuple[int, str, int, tuple[int, ...], int, FitConfig]) -> dict[str, Any]:
    """Pool worker (module-level so it pickles under Windows' spawn)."""
    seed, preset, index, budgets, n_held, cfg = job
    exps, hidden = scene_experiments(seed, preset, index, max(budgets) + n_held)
    held = exps[max(budgets) :]
    mask = exps[0]["mask"]
    n = max(HORIZONS)
    true = np.stack([e["obs"][1 : n + 1, :, :4] for e in held]).astype(np.float64)
    prior = np.where(mask[:, None], PRIOR_MEAN, 0.0)
    sfo = np.stack(
        [
            simulate(
                scene_from_observation(e["obs"][0], mask, e["statics"], e["static_mask"], hidden),
                None,
                n_frames=n + 1,
            ).obs[1:, :, :4]
            for e in held
        ]
    )
    out: dict[str, Any] = {
        "index": index,
        "n_objects": int(mask.sum()),
        "mask": mask,
        "true_hidden": hidden[mask],
        "shape": exps[0]["obs"][0, mask, 6],
        "true_roll": true,
        "roll": {
            "oracle": _rollouts(hidden, held, n),
            "oracle_sfo": sfo,
            "prior_mean": _rollouts(prior, held, n),
        },
        "fits": {},
    }
    for b in budgets:
        t0 = time.perf_counter()
        fit = fit_scene(exps[:b], config=cfg)
        seconds = time.perf_counter() - t0
        out["fits"][b] = {
            "hidden": fit.hidden[mask],
            "identified": fit.identified[mask],
            "sensitivity": fit.sensitivity[mask],
            "loss": fit.loss,
            "n_sims": fit.n_sims,
            "seconds": seconds,
        }
        out["roll"][f"fitted B={b}"] = _rollouts(fit.hidden, held, n)
    return out


def summarise(results: list[dict[str, Any]], budgets: tuple[int, ...]) -> dict[str, Any]:
    true_h = np.concatenate([r["true_hidden"] for r in results])
    prop: dict[str, dict[str, float]] = {
        "prior_mean": property_recovery(true_h, np.broadcast_to(PRIOR_MEAN, true_h.shape))
    }
    timing: dict[str, dict[str, float]] = {}
    for b in budgets:
        fits = [r["fits"][b] for r in results]
        prop[f"fitted B={b}"] = property_recovery(
            true_h,
            np.concatenate([f["hidden"] for f in fits]),
            np.concatenate([f["identified"] for f in fits]),
        )
        secs = np.array([f["seconds"] for f in fits])
        timing[f"fitted B={b}"] = {
            "seconds_mean": float(secs.mean()),
            "seconds_max": float(secs.max()),
            "n_sims_mean": float(np.mean([f["n_sims"] for f in fits])),
            "loss_mean": float(np.mean([f["loss"] for f in fits])),
        }
    true_r = np.concatenate([r["true_roll"] for r in results])
    masks = np.concatenate([np.repeat(r["mask"][None], len(r["true_roll"]), 0) for r in results])
    roll: dict[str, dict[str, float]] = {}
    for name in results[0]["roll"]:
        pred = np.concatenate([r["roll"][name] for r in results])
        errs = rollout_position_error(pred, true_r, masks, HORIZONS)
        roll[name] = {f"rollout@{h}": v for h, v in errs.items()}
        # Median over held-out experiments of the per-experiment mean error at h = 50: the
        # mean is dominated by a few chaotic experiments.
        d = np.linalg.norm(pred[:, 49, :, :2] - true_r[:, 49, :, :2], axis=-1)
        per_exp = (d * masks).sum(1) / masks.sum(1)
        roll[name]["median@50"] = float(np.median(per_exp))
    return {"properties": prop, "rollout": roll, "timing": timing}


def _f(v: float) -> str:
    """3 decimals; scientific below 1e-3 so the oracle's rounding error never prints as 0."""
    if v != v:
        return "-"
    if v != 0.0 and abs(v) < 1e-3:
        return f"{v:.0e}"
    return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"


def _align(rows: list[list[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    out = []
    for r in rows:
        cells = (c.rjust(w) for c, w in zip(r[1:], widths[1:], strict=True))
        out.append("  ".join([r[0].ljust(widths[0]), *cells]))
    return out


def format_tables(summary: dict[str, Any], title: str) -> str:
    names = HIDDEN_FEATURES
    head = ["", "mass MAE", "mass rel", "mass R2"]
    head += [f"{n[:5]} {s}" for n in names[1:] for s in ("MAE", "medAE", "R2")]
    head += [f"ident {n[0]}" for n in names] + ["s/fit", "sims"]
    rows = [head]
    for name, m in summary["properties"].items():
        t = summary["timing"].get(name, {})
        row = [name, _f(m["mass_mae"]), _f(m["mass_rel"]), _f(m["mass_r2"])]
        row += [_f(m[f"{n}_{s}"]) for n in names[1:] for s in ("mae", "median_ae", "r2")]
        row += [_f(m.get(f"{n}_ident", float("nan"))) for n in names]
        row += [_f(t.get("seconds_mean", float("nan"))), _f(t.get("n_sims_mean", float("nan")))]
        rows.append(row)
    lines = [title, "", *_align(rows)]
    lines += ["", "held-out rollout position error (px), from frame 0"]
    rrows = [["", *(f"roll@{h}" for h in HORIZONS), "median@50"]]
    for name, m in summary["rollout"].items():
        rrows.append([name, *(_f(m[f"rollout@{h}"]) for h in HORIZONS), _f(m["median@50"])])
    lines += _align(rrows)
    return "\n".join(lines)


def _jsonable(a: np.ndarray) -> list[Any]:
    """Nested lists with non-finite floats (inf = exact closed-form mass) as None, so the file
    is strict JSON."""
    if a.dtype.kind != "f":
        return a.tolist()
    obj = a.astype(object)
    obj[~np.isfinite(a)] = None
    return obj.tolist()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    budgets = tuple(sorted({int(b) for b in args.budgets.split(",")}))
    cfg = FitConfig(max_sims=args.max_sims, horizon=args.horizon, clip_px=args.clip)
    jobs = [(args.seed, args.preset, i, budgets, args.held_out, cfg) for i in range(args.scenes)]
    t0 = time.perf_counter()
    if args.workers > 1:
        with multiprocessing.Pool(args.workers) as pool:
            results = pool.map(run_scene, jobs, chunksize=1)
    else:
        results = [run_scene(j) for j in jobs]
    wall = time.perf_counter() - t0
    summary = summarise(results, budgets)
    title = (
        f"fitted engine, preset {args.preset}, {args.scenes} scenes, held-out {args.held_out}, "
        f"max_sims {cfg.max_sims}, horizon {cfg.horizon}, clip {cfg.clip_px} px "
        f"({wall:.0f} s wall, {args.workers} workers)"
    )
    print(format_tables(summary, title))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "config": cfg.__dict__,
            "summary": summary,
            "per_scene": [
                {
                    "index": r["index"],
                    "n_objects": r["n_objects"],
                    "true_hidden": r["true_hidden"].tolist(),
                    "shape": r["shape"].tolist(),
                    "fits": {
                        str(b): {
                            k: (_jsonable(v) if isinstance(v, np.ndarray) else v)
                            for k, v in f.items()
                        }
                        for b, f in r["fits"].items()
                    },
                }
                for r in results
            ],
        }
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
