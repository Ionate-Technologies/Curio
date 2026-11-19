"""Active-experimentation comparison with the LEARNED ensemble as the agent's model (Milestone 5).

    uv run python scripts/run_active_learned.py --members runs/ctx_imp/last.pt,runs/ens/m1/last.pt \
        --scenes 60 --budget 10 --strategies random,heuristic,disagreement,info_gain \
        --workers 12 --out results/active_learned/run1 --json

Strategies (curio.active.learned_strategies): `disagreement` and `info_gain` give a never-pushed
object the generator's prior log-mass variance (the members agree there, so their spread says
nothing) and use the member spread only for pushed objects; `disagreement_naive` and
`info_gain_naive` are the original spread-only scores, kept as the negative result (both lost to
random). `--ig-horizon` applies to `info_gain_naive` only: `info_gain` imagines full-length
experiments (the loop's n_frames), because its "after" belief extends the untruncated one the
loop holds. `--dis-horizon` applies to `disagreement_naive` only.

`disagreement_learned` and `info_gain_learned` are the same two scores built only on each
member's LEARNED predictive log-mass Gaussian (no prior variance handed in); they need members
with a log-mass variance head (stage 4 of scripts/train_ensemble_member.py, `<member>/ctx_var/
last.pt`), and the run stops before any work if a member has none. Old strategies give
identical numbers on such members, so all can be compared in one run:

    uv run python scripts/run_active_learned.py \
        --members runs/ens_ind/s11/ctx_var/last.pt,...,runs/ens_ind/s15/ctx_var/last.pt \
        --scenes 200 --seeds 0,1,2 --budget 10 --workers 12 \
        --strategies random,heuristic,disagreement,info_gain,disagreement_learned,info_gain_learned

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
Calibration of the ensemble (curio.eval.calibration, with the K-member reference coverage and
the t predictive interval) on held-out experiments at round 0 and at the final round of the
`random` runs. Log-mass diagnostic, `random` runs, per round: mean across-member std of log-mass
and mean |log m_est - log m_true| (m_est = ensemble-mean mass), separately for pushed and
never-pushed objects (is the member spread small where the error is large?). With variance-head
members, also per strategy and round: calibration of the learned log-mass Gaussians against
the true log-mass (coverage at 50/90%, predicted std split into the heads' own part and the
member spread, RMSE, NLL; pushed vs never-pushed; `summary.json` `logmass_calibration`), and the
metric `mass_rel_learned` (mass = exp of the mixture mean of log-mass). Paired differences: every
strategy vs random, info_gain vs disagreement, info_gain_learned vs info_gain,
disagreement_learned vs disagreement, and both learned strategies vs heuristic. Writes
rows.json, summary.json, summary.txt to --out.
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
from curio.active.learned_strategies import (
    EnsembleDisagreementStrategy,
    EnsembleInfoGainStrategy,
    LearnedDisagreementStrategy,
    LearnedInfoGainStrategy,
    NaiveEnsembleDisagreementStrategy,
    NaiveEnsembleInfoGainStrategy,
)
from curio.active.loop import HELDOUT_HORIZONS, heldout_actions_for, run_experiment
from curio.active.strategies import HeuristicStrategy, RandomStrategy
from curio.env.generator import RANGES, generate_scene
from curio.env.scene import T
from curio.env.simulate import scene_hidden_array
from curio.eval.calibration import (
    LOGMASS_GROUPS,
    calibration_report,
    logmass_interval_sums,
)
from curio.utils.seeding import derive_seed

METRICS: tuple[str, ...] = (
    "mass_rel",
    *(f"heldout@{h}" for h in HELDOUT_HORIZONS),
    "mass_spread",
)
NAMES: tuple[str, ...] = (
    "random",
    "heuristic",
    "disagreement",
    "info_gain",
    "disagreement_naive",
    "info_gain_naive",
    "disagreement_learned",
    "info_gain_learned",
)
LEARNED: tuple[str, ...] = ("disagreement_learned", "info_gain_learned")
"""Strategies that need members with a learned log-mass variance head."""
PAIRS: tuple[tuple[str, str, str], ...] = (
    ("info_gain", "disagreement", "diff_dis"),
    ("info_gain_learned", "info_gain", "diff_ig"),
    ("disagreement_learned", "disagreement", "diff_dis"),
    ("info_gain_learned", "heuristic", "diff_heur"),
    ("disagreement_learned", "heuristic", "diff_heur"),
)
"""(strategy, reference, key) paired differences reported besides `diff` (vs random)."""
LM_TABLE_STRATEGIES: tuple[str, ...] = ("random", "info_gain_learned")
"""Strategies whose learned log-mass calibration table goes into summary.txt."""
DIAG_KEYS: tuple[str, ...] = ("std_pushed", "err_pushed", "std_unpushed", "err_unpushed")

_ENGINE: LatentEnsembleEngine | None = None
_OPTS: dict[str, Any] = {}


def make_strategy(name: str) -> Any:
    if name == "random":
        return RandomStrategy()
    if name == "heuristic":
        return HeuristicStrategy()
    if name == "disagreement":
        return EnsembleDisagreementStrategy(secondary_weight=_OPTS["dis_secondary"])
    if name == "info_gain":
        # Full-length imagination: run_learned_loop records T-frame experiments by default.
        return EnsembleInfoGainStrategy(horizon=T, max_candidates=_OPTS["ig_candidates"])
    if name == "disagreement_naive":
        return NaiveEnsembleDisagreementStrategy(horizon=_OPTS["dis_horizon"])
    if name == "info_gain_naive":
        return NaiveEnsembleInfoGainStrategy(
            horizon=_OPTS["ig_horizon"], max_candidates=_OPTS["ig_naive_candidates"]
        )
    if name == "disagreement_learned":
        return LearnedDisagreementStrategy(secondary_weight=_OPTS["dis_secondary"])
    if name == "info_gain_learned":
        return LearnedInfoGainStrategy(horizon=T, max_candidates=_OPTS["ig_candidates"])
    raise SystemExit(f"unknown strategy {name!r}; choose from {NAMES}")


def logmass_diagnostic(
    log_mass: list[np.ndarray], actions: np.ndarray, mask: np.ndarray, true_mass: np.ndarray
) -> list[dict[str, float]]:
    """Per round: sums (and counts) over real objects of the across-member std of log-mass and
    of |log m_est - log m_true| (m_est = ensemble-mean mass, the reported estimate), split into
    objects pushed before that round and never-pushed ones. Sums, so units pool exactly."""
    out = []
    for r, lm in enumerate(log_mass):
        pushed = np.zeros(mask.size, dtype=bool)
        pushed[actions[:r, 0].astype(np.int64)] = True
        std = lm.std(axis=0)
        # Padded slots have true mass 0; they are masked out below, 1.0 only avoids log(0).
        err = np.abs(np.log(np.exp(lm).mean(axis=0)) - np.log(np.where(mask, true_mass, 1.0)))
        cell: dict[str, float] = {}
        for tag, sel in (("pushed", mask & pushed), ("unpushed", mask & ~pushed)):
            cell[f"std_{tag}"] = float(std[sel].sum())
            cell[f"err_{tag}"] = float(err[sel].sum())
            cell[f"n_{tag}"] = float(sel.sum())
        out.append(cell)
    return out


def logmass_calibration_sums(
    dists: list[tuple[np.ndarray, np.ndarray]],
    actions: np.ndarray,
    mask: np.ndarray,
    true_mass: np.ndarray,
) -> list[dict[str, float]]:
    """Per round: `logmass_interval_sums` of the members' learned log-mass Gaussians against
    the true log-mass (evaluation only), pushed = pushed before that round."""
    true_logm = np.log(np.where(mask, true_mass, 1.0))  # padded slots are masked out
    out = []
    for r, (mean, var) in enumerate(dists):
        pushed = np.zeros(mask.size, dtype=bool)
        pushed[actions[:r, 0].astype(np.int64)] = True
        out.append(logmass_interval_sums(mean, var, true_logm, mask, pushed))
    return out


def picked_least_pushed(past: np.ndarray, action: np.ndarray, mask: np.ndarray) -> int:
    """1 if `action` pushes a real object with the fewest pushes in `past` [r, 3], else 0.

    WHY: in distribution the learned variance is mostly a function of push counts, so the
    `*_learned` strategies may be nothing more than "push the least-pushed object"; the share of
    picks that follow that rule shows per run whether they do anything else."""
    counts = np.bincount(past[:, 0].astype(np.int64), minlength=mask.size)[: mask.size]
    return int(counts[int(action[0])] == counts[mask].min())


def least_pushed_share(rows: list[dict[str, Any]], strategies: tuple[str, ...]) -> dict:
    """{strategy: share of picks (rounds >= 1, all units) that pushed a least-pushed object}."""
    out = {}
    for s in strategies:
        v = [r["least_pushed"] for r in rows if r["strategy"] == s and "least_pushed" in r]
        out[s] = float(np.mean(v)) if v else float("nan")
    return out


def checkpoints_without_var_head(members: list[str]) -> list[str]:
    """Checkpoints whose stored model kwargs have no `logmass_var_head` (read without building
    the model, so the check costs nothing before the workers start)."""
    bad = []
    for path in members:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if not ckpt.get("model_kwargs", {}).get("logmass_var_head", False):
            bad.append(path)
    return bad


def _init(members: list[str], opts: dict[str, Any], threads: int) -> None:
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
    diag: list[dict[str, float]] = []
    f = max(HELDOUT_HORIZONS) + 1
    lm_calib: dict[str, list[dict[str, float]]] = {}
    for name in strategies:
        log_mass: list[np.ndarray] | None = [] if name == "random" else None
        lm_dists: list[tuple[np.ndarray, np.ndarray]] | None = (
            [] if _ENGINE.has_logmass_var else None
        )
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
            member_log_mass=log_mass,
            member_logmass_dist=lm_dists,
        )
        secs = time.perf_counter() - t0
        true_mass = scene_hidden_array(scene)[:, 0]  # scoring only, after the loop
        if log_mass:
            diag = logmass_diagnostic(log_mass, res.actions, res.mask, true_mass)
        rel_learned: list[float] = []
        if lm_dists:
            lm_calib[name] = logmass_calibration_sums(lm_dists, res.actions, res.mask, true_mass)
            for mean, _var in lm_dists:
                m_hat = np.exp(mean.mean(axis=0))[res.mask]
                t_m = true_mass[res.mask]
                rel_learned.append(float(np.mean(np.abs(m_hat - t_m) / t_m)))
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
            if rel_learned:
                row["mass_rel_learned"] = rel_learned[r]
            if r > 0:
                a = res.actions[r - 1]
                row.update(object_id=int(a[0]), angle=float(a[1]), magnitude=float(a[2]))
                row["least_pushed"] = picked_least_pushed(res.actions[: r - 1], a, res.mask)
            rows.append(row)
    return {"rows": rows, "calib": calib, "diag": diag, "lm_calib": lm_calib}


def pool_logmass_calibration(
    parts: list[list[dict[str, float]]], budget: int
) -> list[dict[str, float]]:
    """Per round, pooled over units: coverage, mean stds, RMSE, mean NLL per group."""
    out = []
    for r in range(budget + 1):
        tot = {k: sum(p[r][k] for p in parts) for k in parts[0][r]}
        cell: dict[str, float] = {"round": r}
        for g in LOGMASS_GROUPS:
            n = tot[f"n_{g}"]
            nan = float("nan")
            cell[f"n_{g}"] = n
            cell[f"cov50_{g}"] = tot[f"in50_{g}"] / n if n else nan
            cell[f"cov90_{g}"] = tot[f"in90_{g}"] / n if n else nan
            cell[f"std_{g}"] = tot[f"s_{g}"] / n if n else nan
            cell[f"std_alea_{g}"] = tot[f"s_alea_{g}"] / n if n else nan
            cell[f"std_epi_{g}"] = tot[f"s_epi_{g}"] / n if n else nan
            cell[f"rmse_{g}"] = float(np.sqrt(tot[f"e2_{g}"] / n)) if n else nan
            cell[f"mae_{g}"] = tot[f"abs_e_{g}"] / n if n else nan
            cell[f"nll_{g}"] = tot[f"nll_{g}"] / n if n else nan
        out.append(cell)
    return out


LM_COLS: tuple[str, ...] = ("cov50", "cov90", "std", "std_alea", "std_epi", "rmse", "nll")


def format_logmass_calibration(rows: list[dict[str, float]]) -> str:
    head = "B   " + "".join(f"{c + '_p':>11}" for c in LM_COLS) + " |"
    head += "".join(f"{c + '_u':>11}" for c in LM_COLS) + f" |{'n_p':>7}{'n_u':>7}"
    lines = [head]
    for c in rows:
        line = f"{int(c['round']):<4}" + "".join(f"{c[k + '_pushed']:>11.4f}" for k in LM_COLS)
        line += " |" + "".join(f"{c[k + '_unpushed']:>11.4f}" for k in LM_COLS)
        line += f" |{int(c['n_pushed']):>7}{int(c['n_unpushed']):>7}"
        lines.append(line)
    return "\n".join(lines)


def pool_diagnostic(parts: list[list[dict[str, float]]], budget: int) -> list[dict[str, float]]:
    """Per round, pooled over units and objects: mean std / error for pushed and unpushed."""
    out = []
    for r in range(budget + 1):
        tot = {k: sum(p[r][k] for p in parts) for k in parts[0][r]}
        cell: dict[str, float] = {"round": r}
        for key in DIAG_KEYS:
            n = tot["n_" + key.split("_")[1]]
            cell[key] = tot[key] / n if n else float("nan")
        cell["n_pushed"], cell["n_unpushed"] = tot["n_pushed"], tot["n_unpushed"]
        out.append(cell)
    return out


def format_diagnostic(rows: list[dict[str, float]]) -> str:
    lines = [
        "B   " + "".join(f"{k:>14}" for k in DIAG_KEYS) + f"{'n_pushed':>10}{'n_unpushed':>11}"
    ]
    for c in rows:
        lines.append(
            f"{int(c['round']):<4}"
            + "".join(f"{c[k]:>14.4f}" for k in DIAG_KEYS)
            + f"{int(c['n_pushed']):>10}{int(c['n_unpushed']):>11}"
        )
    return "\n".join(lines)


def _ci(x: np.ndarray) -> tuple[float, float]:
    """Mean and 95% half-width (normal approx., ddof 1) over units."""
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (float(x.mean()) if x.size else float("nan")), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(x.size))


def summarise(rows: list[dict[str, Any]], strategies: tuple[str, ...], budget: int) -> dict:
    """{strategy: {metric: {round: {mean, ci, n[, diff, diff_ci, ...]}}}}; diff = paired vs
    random (strategy - random, negative = better), plus the `PAIRS` differences (e.g. diff_dis
    = info_gain - disagreement) when both strategies ran. `mass_rel_learned` is included when
    the rows carry it (variance-head members)."""
    table = {(r["strategy"], r["seed"], r["scene"], r["round"]): r for r in rows}
    units = sorted({(r["seed"], r["scene"]) for r in rows})
    metrics = METRICS + (("mass_rel_learned",) if rows and "mass_rel_learned" in rows[0] else ())
    out: dict[str, Any] = {}
    for s in strategies:
        out[s] = {}
        refs = [("random", "diff")] if s != "random" else []
        refs += [(ref, key) for name, ref, key in PAIRS if name == s]
        for m in metrics:
            out[s][m] = {}
            for rd in range(budget + 1):
                v = np.array([table[(s, a, b, rd)][m] for a, b in units])
                mean, ci = _ci(v)
                cell: dict[str, float] = {"mean": mean, "ci": ci, "n": len(units)}
                for ref, key in refs:
                    if ref in strategies:
                        base = np.array([table[(ref, a, b, rd)][m] for a, b in units])
                        cell[key], cell[key + "_ci"] = _ci(v - base)
                out[s][m][str(rd)] = cell
    return out


def format_summary(summary: dict[str, Any], budget: int, title: str) -> str:
    lines = [
        title,
        "",
        "mean+-95%CI; d = paired (strategy - random), negative = better; paired blocks below"
        " each table: strategy - reference",
    ]
    names = list(summary)
    metrics = list(summary[names[0]]) if names else []
    pairs = [(s, ref, key) for s, ref, key in PAIRS if s in summary and ref in summary]
    for m in metrics:
        lines += ["", f"== {m} =="]
        lines.append("B   " + "".join(f"{n:>32}" for n in names))
        for rd in range(budget + 1):
            cells = []
            for n in names:
                c = summary[n][m][str(rd)]
                txt = f"{c['mean']:.3f}+-{c['ci']:.3f}"
                if "diff" in c:
                    txt += f" d{c['diff']:+.3f}+-{c['diff_ci']:.3f}"
                cells.append(f"{txt:>32}")
            lines.append(f"{rd:<4}" + "".join(cells))
        if pairs:
            lines.append("    " + "".join(f"{s + ' - ' + ref:>40}" for s, ref, _k in pairs))
            for rd in range(budget + 1):
                cells = []
                for s, _ref, key in pairs:
                    c = summary[s][m][str(rd)]
                    cells.append(f"{c[key]:+.3f}+-{c[key + '_ci']:.3f}".rjust(40))
                lines.append(f"{rd:<4}" + "".join(cells))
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
    p.add_argument(
        "--dis-secondary",
        type=float,
        default=0.1,
        help="disagreement: weight of the early-frame outcome-disagreement term",
    )
    p.add_argument("--dis-horizon", type=int, default=30, help="disagreement_naive only")
    p.add_argument("--ig-horizon", type=int, default=40, help="info_gain_naive only")
    p.add_argument(
        "--ig-candidates",
        type=int,
        default=16,
        help="info_gain: candidates scored per round (full-length imagination is costly)",
    )
    p.add_argument(
        "--ig-naive-candidates", type=int, default=32, help="info_gain_naive: candidates scored"
    )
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
    if any(s in LEARNED for s in strategies):
        bad = checkpoints_without_var_head(members)
        if bad:
            raise SystemExit(
                f"{[s for s in strategies if s in LEARNED]} need members with a learned log-mass "
                f"variance head (logmass_var_head=True); these checkpoints have none: {bad}. "
                "Train stage 4 with configs/context_var.yaml (scripts/train_ensemble_member.py "
                "--var-steps) and pass <member>/ctx_var/last.pt."
            )
    opts = {
        "dis_secondary": args.dis_secondary,
        "dis_horizon": args.dis_horizon,
        "ig_horizon": args.ig_horizon,
        "ig_candidates": args.ig_candidates,
        "ig_naive_candidates": args.ig_naive_candidates,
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
        if parts and len(members) >= 2:  # a single member has no spread to calibrate
            mean, std, tgt =(np.concatenate([p[i] for p in parts]) for i in range(3))
            mask = np.concatenate([np.repeat(p[3][None], p[0].shape[0], 0) for p in parts])
            calib_txt[rd] = calibration_report(mean, std, tgt, mask, n_members=len(members))
    diag_parts = [o["diag"] for o in outs if o["diag"]]
    diag = pool_diagnostic(diag_parts, args.budget) if diag_parts else []
    lm_calib: dict[str, list[dict[str, float]]] = {}
    for s in strategies:
        parts = [o["lm_calib"][s] for o in outs if s in o.get("lm_calib", {})]
        if parts:
            lm_calib[s] = pool_logmass_calibration(parts, args.budget)
    meta = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "members": members,
        "wall_seconds": wall,
        "seconds_per_run": secs,
        "n_units": len(jobs),
    }
    payload = {
        "meta": meta,
        "summary": summary,
        "calibration": calib_txt,
        "logmass_diagnostic_random": diag,
        "least_pushed_share": least_pushed_share(rows, strategies),
    }
    if lm_calib:
        payload["logmass_calibration"] = lm_calib
    (args.out / "summary.json").write_text(json.dumps(payload, indent=1))
    title = (
        f"active loop, learned ensemble K={len(members)}, preset {args.preset}, {args.scenes} "
        f"scenes x seeds {seeds} = {len(jobs)} units, budget {args.budget}, {args.n_candidates} "
        f"candidates, {args.n_heldout} held-out; {wall:.0f} s wall; s/run "
        + ", ".join(f"{k} {v:.1f}" for k, v in secs.items())
    )
    text = format_summary(summary, args.budget, title)
    text += "\n\n== share of picks that pushed a least-pushed object (rounds >= 1) ==\n"
    text += "\n".join(f"{s:<24}{v:.3f}" for s, v in payload["least_pushed_share"].items())
    for rd, txt in calib_txt.items():
        text += f"\n\n== ensemble calibration on held-out frames 1-50, random runs, round {rd} ==\n"
        text += txt
    if diag:
        text += (
            "\n\n== log-mass diagnostic, random runs: mean across-member std vs mean"
            " |log m_est - log m_true|, pushed / never-pushed objects ==\n"
        )
        text += format_diagnostic(diag)
    for s in LM_TABLE_STRATEGIES:
        if s in lm_calib:
            text += (
                f"\n\n== learned log-mass Gaussians vs true log-mass, {s} runs (moment-matched"
                " mixture read as Gaussian; calibrated: cov50 0.5, cov90 0.9, std ~ rmse;"
                " _p pushed before the round, _u never pushed) ==\n"
            )
            text += format_logmass_calibration(lm_calib[s])
    (args.out / "summary.txt").write_text(text)
    print(text)
    if args.json:
        print(json.dumps(payload))


if __name__ == "__main__":
    main()
