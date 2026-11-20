"""Acceptance check of the learned log-mass variance head (cheap: no active-loop run).

    uv run python scripts/check_logmass_var.py \
        --members runs/ens_ind/s11/ctx_var/last.pt,...,runs/ens_ind/s15/ctx_var/last.pt \
        --split multi_val --scenes 500

Does each member's learned predictive Gaussian of log-mass say "wide" for an object it never
saw pushed and "narrow" for one it did, and are those widths honest? On every val scene and
every context budget b in {0, 1, 2, 3, 5, 10}: z from the scene's first b stored (random)
experiments, push counts from those b actions, and the queries are the pushed objects of the
6 held-out target experiments 10..15. The observed value is y = log((dv_obs . J) / |J|^2)
(label-free, = -log m to ~1e-5); the split's hidden true mass is loaded ONLY to report the
same numbers against the truth.

Strata by c = pushes of the queried object in the context: c0 (all), c0_b0 (no context at
all), c1_nu0 (pushed once, no unpushed reference experiment), c1_nu1 (pushed once, with one),
c2, c3p, and c1p (c >= 1). Per member and for the ensemble (mixture mean, total variance =
mean of member variances + variance of member means): mean predicted std, residual RMS and
their ratio, mean z^2 = (y - mean)^2 / var, coverage of the 50% / 90% Gaussian intervals, the
same against true log-mass, Gaussian NLL, and Spearman(std, |residual|) within c >= 1: pooled
(which mostly measures the push counts, since they set most of the std) and WITHIN fixed
(min(c, 3), n_u > 0, b) cells, row-weighted (only this one says whether the width depends on z
beyond the counts); never-pushed std vs RMS per budget b (the pooled c0 numbers can average
opposite errors at different b away). Diagnostic for the ensemble: the same table with the
variance of the MIXTURE MEAN's error, max(mean_k var_k - Var_k mu_k, floor) (see
`ensemble_mean_error_var`), next to the specified total variance. Baseline:
a count lookup (per (min(c, 3), n_u > 0, b = 0) stratum, the empirical residual variance of
the same mean on --lookup-scenes train scenes); the head should match or beat it. Both sides
are fitted on train scenes and scored on the same val rows. For the ensemble the lookup goes
through the SAME aggregation as the heads: each member's own lookup in place of its head's
variance, then mean_k var_k + Var_k mu_k. WHY: a lookup fitted directly on the mixture mean's
residuals (reported as `nll_lookup_mixture_mean`) skips that rule, and the rule double counts
the members' disagreement for a noise-free target (`ensemble_mean_error_var`); on pushed
objects that disagreement is about as large as the error, so that comparison measures the
aggregation rule, not whether the head knows more than the counts. Regression:
max |mass_estimate| difference against the stage-3 checkpoint each member was warm-started from
(read from its config; `--baselines` overrides) must be exactly 0.

Pass criteria (design section 6; on the ensemble):
  1. c0: std in [0.30, 0.45], std/RMSE in [0.8, 1.25], cov90 in [0.85, 0.95]
  2. c1p: std at least 4x below c0's, std/RMSE in [0.7, 1.4], cov90 >= 0.8
  3. std(c1_nu0) > std(c1_nu1): the missing-reference effect was learned
  4. the head moved from its init std 0.14 both ways (c0 above, c1p below) and val NLL <= the
     count-lookup NLL + 0.02
  5. mass_estimate identical to the stage-3 checkpoint (max |diff| == 0)
  6. never pushed, at every budget b with >= 100 rows: std/RMSE in [0.85, 1.15]
Exit code 0 if all pass, 1 otherwise. `--json PATH` writes every number.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from curio.data.multi import load_multi_shard
from curio.eval.calibration import _gaussian_z, spearman
from curio.models.latent_dynamics import LV_MIN, LatentDynamics
from curio.train.context_trainer import (
    LM_VAL_BUDGETS,
    MultiTensors,
    infer_z_budget,
    logmass_queries,
)
from curio.train.trainer import load_checkpoint

INIT_STD: float = math.exp(0.5 * 0.5 * (math.log(1e-4) + math.log(4.0)))
"""Predicted std of the zero-initialised head (midpoint of [LV_MIN, LV_MAX]): ~0.14."""
STRATA: tuple[str, ...] = ("c0", "c0_b0", "c1_nu0", "c1_nu1", "c2", "c3p", "c1p")
LOG_2PI: float = math.log(2.0 * math.pi)


def load_multi_head(data_dir: Path, split: str, n: int) -> dict[str, Any]:
    """The first `n` scenes of a multi split, reading only the shards needed (the val/train
    splits are hundreds of MB; a check needs a few hundred scenes)."""
    shards = sorted((data_dir / split).glob("shard_*.npz"))
    if not shards:
        raise SystemExit(f"no shards in {data_dir / split}")
    parts, got = [], 0
    for p in shards:
        parts.append(load_multi_shard(p))
        got += len(parts[-1]["obs"])
        if got >= n:
            break
    keys = ("obs", "action", "mask", "statics", "static_mask", "hidden")
    out = {k: np.concatenate([q[k] for q in parts])[:n] for k in keys}
    out["split"] = split
    return out


def strata_masks(c: np.ndarray, n_u: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "c0": c == 0,
        "c0_b0": (c == 0) & (b == 0),
        "c1_nu0": (c == 1) & (n_u == 0),
        "c1_nu1": (c == 1) & (n_u > 0),
        "c2": c == 2,
        "c3p": c >= 3,
        "c1p": c >= 1,
    }


def lookup_key(c: np.ndarray, n_u: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Count-lookup stratum id: min(c, 3), n_u > 0, b == 0."""
    return np.minimum(c, 3) * 4 + (n_u > 0) * 2 + (b == 0)


MIN_CELL: int = 20
"""Smallest cell for a within-cell Spearman (fewer rows give a meaningless rank correlation)."""


def within_cell_spearman(
    std: np.ndarray, resid: np.ndarray, key: np.ndarray
) -> tuple[float, dict[str, dict[str, float]]]:
    """(row-weighted mean, per cell {rho, n}) of Spearman(std, |resid|) inside each `key` cell
    of >= MIN_CELL rows. WHY: pooled over cells the correlation mostly says that the cells
    differ (e.g. pushed twice is narrower and more accurate than pushed once); within a cell
    it says whether the head tells apart objects the counts cannot."""
    cells: dict[str, dict[str, float]] = {}
    num = den = 0.0
    for k in np.unique(key):
        sel = key == k
        n = int(sel.sum())
        if n < MIN_CELL:
            continue
        rho = spearman(std[sel], np.abs(resid[sel]))
        cells[str(int(k))] = {"rho": rho, "n": n}
        if np.isfinite(rho):
            num += rho * n
            den += n
    return (num / den if den else float("nan")), cells


def cell_key(c: np.ndarray, n_u: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Within-cell id: min(c, 3), n_u > 0, budget b (b < 100)."""
    return (np.minimum(c, 3) * 2 + (n_u > 0)) * 100 + b


def per_budget_c0(
    y: np.ndarray, mean: np.ndarray, var: np.ndarray, c: np.ndarray, b: np.ndarray, ok: np.ndarray
) -> dict[str, dict[str, float]]:
    """Never-pushed rows per budget b: n, mean predicted std, residual RMS, their ratio."""
    out = {}
    for bb in np.unique(b):
        sel = ok & (c == 0) & (b == bb)
        if not sel.any():
            continue
        std = float(np.sqrt(var[sel]).mean())
        rmse = float(np.sqrt(np.mean((y[sel] - mean[sel]) ** 2)))
        out[str(int(bb))] = {"n": int(sel.sum()), "std": std, "rmse": rmse, "ratio": std / rmse}
    return out


def ensemble_mean_error_var(means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """Predictive variance of the MIXTURE MEAN's error, max(mean_k var_k - Var_k mu_k, floor).

    WHY a diagnostic: the target y is noise-free, so each head learns its own member's squared
    error E[(y - mu_k)^2]; for any K values (y - mu_bar)^2 = mean_k (y - mu_k)^2 - Var_k mu_k
    exactly, so the specified total variance mean_k var_k + Var_k mu_k is 2 Var_k mu_k too wide
    for the error of mu_bar. Reported next to it to show how much that matters (little where
    the members agree, e.g. never-pushed objects)."""
    return np.maximum(variances.mean(0) - means.var(0), math.exp(LV_MIN))


def queries(
    model: LatentDynamics, data: MultiTensors, budgets: tuple[int, ...]
) -> dict[str, np.ndarray]:
    """`logmass_queries` pooled over budgets, with `b`, plus each budget's z-based mass for the
    regression check (`mass` [n_budgets, N, O])."""
    parts: dict[str, list[np.ndarray]] = {}
    masses = []
    for b in budgets:
        z = infer_z_budget(model, data, b)
        with torch.no_grad():
            masses.append(model.mass_estimate(z, data.obs[:, 0, 0]).double().numpy())
        t = logmass_queries(model, data, b, z=z)
        t["b"] = np.full(len(t["y"]), b)
        for k, v in t.items():
            parts.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["mass"] = np.stack(masses)
    return out


def score(
    y: np.ndarray, mean: np.ndarray, var: np.ndarray, truth: np.ndarray, sel: np.ndarray
) -> dict[str, float]:
    """Calibration numbers of N(mean, var) for observed `y` and true log inverse mass `truth`
    over rows `sel`."""
    if not sel.any():
        return {"n": 0}
    yy, mm, vv, tt = y[sel], mean[sel], var[sel], truth[sel]
    s = np.sqrt(vv)
    r, rt = yy - mm, tt - mm
    rmse = float(np.sqrt(np.mean(r**2)))
    z50, z90 = _gaussian_z(0.5), _gaussian_z(0.9)
    return {
        "n": int(sel.sum()),
        "std": float(s.mean()),
        "rmse": rmse,
        "ratio": float(s.mean() / rmse) if rmse > 0 else float("nan"),
        "z2": float(np.mean(r**2 / vv)),
        "cov50": float(np.mean(np.abs(r) <= z50 * s)),
        "cov90": float(np.mean(np.abs(r) <= z90 * s)),
        "rmse_true": float(np.sqrt(np.mean(rt**2))),
        "cov50_true": float(np.mean(np.abs(rt) <= z50 * s)),
        "cov90_true": float(np.mean(np.abs(rt) <= z90 * s)),
        "nll": float(np.mean(0.5 * (LOG_2PI + np.log(vv)) + r**2 / (2 * vv))),
    }


def evaluate(
    y: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    truth: np.ndarray,
    c: np.ndarray,
    n_u: np.ndarray,
    b: np.ndarray,
    ok: np.ndarray,
    lookup_var: np.ndarray,
) -> dict[str, Any]:
    """Calibration tables of N(mean, var), plus its NLL next to the count lookup's N(mean,
    lookup_var) on the same rows (`lookup_var` per row, NaN where the lookup has no cell)."""
    out: dict[str, Any] = {}
    for name, sel in strata_masks(c, n_u, b).items():
        out[name] = score(y, mean, var, truth, sel & ok)
    out["all"] = score(y, mean, var, truth, ok)
    c1 = ok & (c >= 1)
    out["spearman_c1p"] = spearman(np.sqrt(var[c1]), np.abs(y[c1] - mean[c1]))
    key = cell_key(c, n_u, b)
    out["spearman_c1p_within"], out["spearman_c1p_cells"] = within_cell_spearman(
        np.sqrt(var[c1]), y[c1] - mean[c1], key[c1]
    )
    c0 = ok & (c == 0)
    out["spearman_c0_within"], out["spearman_c0_cells"] = within_cell_spearman(
        np.sqrt(var[c0]), y[c0] - mean[c0], key[c0]
    )
    out["c0_by_budget"] = per_budget_c0(y, mean, var, c, b, ok)
    lv = lookup_var
    use = ok & np.isfinite(lv)
    r2 = (y - mean) ** 2
    out["nll_lookup"] = float(np.mean(0.5 * (LOG_2PI + np.log(lv[use])) + r2[use] / (2 * lv[use])))
    out["nll_head_same_rows"] = float(
        np.mean(0.5 * (LOG_2PI + np.log(var[use])) + r2[use] / (2 * var[use]))
    )
    return out


def fit_lookup(t: dict[str, np.ndarray]) -> dict[int, float]:
    """Per count stratum: mean squared residual of the head's own mean (train scenes)."""
    ok = t["ok"].astype(bool)
    key = lookup_key(t["c"], t["n_u"], t["b"])
    r2 = (t["y"] - t["ell"]) ** 2
    return {int(k): float(r2[ok & (key == k)].mean()) for k in np.unique(key[ok])}


def lookup_rows(
    lookup: dict[int, float], c: np.ndarray, n_u: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Per row: the lookup variance of its count stratum (NaN for a stratum unseen on train)."""
    return np.array([lookup.get(int(k), np.nan) for k in lookup_key(c, n_u, b)])


def criteria(ens: dict[str, Any], max_mass_diff: float | None) -> list[tuple[str, bool, str]]:
    c0, c1p = ens["c0"], ens["c1p"]
    a, b = ens["c1_nu0"], ens["c1_nu1"]
    out = [
        (
            "1 c0 std in [0.30, 0.45]",
            0.30 <= c0["std"] <= 0.45,
            f"{c0['std']:.3f}",
        ),
        ("1 c0 std/RMSE in [0.8, 1.25]", 0.8 <= c0["ratio"] <= 1.25, f"{c0['ratio']:.3f}"),
        ("1 c0 cov90 in [0.85, 0.95]", 0.85 <= c0["cov90"] <= 0.95, f"{c0['cov90']:.3f}"),
        (
            "2 c0 std / c1p std >= 4",
            c0["std"] / c1p["std"] >= 4.0,
            f"{c0['std'] / c1p['std']:.2f}",
        ),
        ("2 c1p std/RMSE in [0.7, 1.4]", 0.7 <= c1p["ratio"] <= 1.4, f"{c1p['ratio']:.3f}"),
        ("2 c1p cov90 >= 0.8", c1p["cov90"] >= 0.8, f"{c1p['cov90']:.3f}"),
        (
            "3 std(c1, n_u=0) > std(c1, n_u>0)",
            a.get("n", 0) > 0 and b.get("n", 0) > 0 and a["std"] > b["std"],
            f"{a.get('std', float('nan')):.4f} vs {b.get('std', float('nan')):.4f}",
        ),
        (
            f"4 moved from init std {INIT_STD:.3f} both ways",
            c0["std"] > INIT_STD > c1p["std"],
            f"c0 {c0['std']:.3f}, c1p {c1p['std']:.4f}",
        ),
        (
            "4 val NLL <= count-lookup NLL + 0.02",
            ens["nll_head_same_rows"] <= ens["nll_lookup"] + 0.02,
            f"{ens['nll_head_same_rows']:.4f} vs {ens['nll_lookup']:.4f}",
        ),
    ]
    if max_mass_diff is not None:
        out.append(
            ("5 mass_estimate == stage 3", max_mass_diff == 0.0, f"max |diff| {max_mass_diff:g}")
        )
    per_b = {k: v for k, v in ens["c0_by_budget"].items() if v["n"] >= 100}
    out.append(
        (
            "6 c0 std/RMSE in [0.85, 1.15] at every budget",
            bool(per_b) and all(0.85 <= v["ratio"] <= 1.15 for v in per_b.values()),
            ", ".join(f"b{k} {v['ratio']:.2f}" for k, v in per_b.items()),
        )
    )
    return out


COLS: tuple[str, ...] = (
    "n",
    "std",
    "rmse",
    "ratio",
    "z2",
    "cov50",
    "cov90",
    "rmse_true",
    "cov50_true",
    "cov90_true",
    "nll",
)


def table(res: dict[str, Any]) -> str:
    lines = [f"{'stratum':<8}" + "".join(f"{c:>11}" for c in COLS)]
    for s in (*STRATA, "all"):
        cell = res[s]
        if not cell.get("n"):
            lines.append(f"{s:<8}{0:>11}")
            continue
        lines.append(f"{s:<8}{cell['n']:>11}" + "".join(f"{cell[c]:>11.4f}" for c in COLS[1:]))
    lines.append(
        f"Spearman(std, |resid|) c>=1: pooled {res['spearman_c1p']:.3f}, within (c, ref, b) "
        f"cells {res['spearman_c1p_within']:.3f}; c=0 within b {res['spearman_c0_within']:.3f}"
    )
    lines.append(
        f"NLL head {res['nll_head_same_rows']:.4f} vs count lookup {res['nll_lookup']:.4f}"
    )
    lines.append(
        "c0 std/RMSE by budget: "
        + ", ".join(
            f"b{k} {v['std']:.3f}/{v['rmse']:.3f}={v['ratio']:.2f} (n={v['n']})"
            for k, v in res["c0_by_budget"].items()
        )
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--members", required=True, help="comma-separated ctx_var checkpoints")
    p.add_argument("--split", default="multi_val")
    p.add_argument("--scenes", type=int, default=500)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--lookup-split", default="multi_train")
    p.add_argument("--lookup-scenes", type=int, default=1000)
    p.add_argument("--budgets", default=",".join(map(str, LM_VAL_BUDGETS)))
    p.add_argument(
        "--baselines",
        default=None,
        help="comma-separated stage-3 checkpoints for the regression check (default: each "
        "member's context.warm_start; 'none' skips it)",
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--json", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    members = [m.strip() for m in args.members.split(",") if m.strip()]
    budgets = tuple(int(b) for b in args.budgets.split(","))
    raw_val = load_multi_head(args.data, args.split, args.scenes)
    raw_tr = load_multi_head(args.data, args.lookup_split, args.lookup_scenes)
    val = MultiTensors.from_multi(raw_val)
    tr = MultiTensors.from_multi(raw_tr)
    hidden = raw_val["hidden"]  # evaluation only: never enters a model input
    del raw_val, raw_tr

    per_member: list[dict[str, Any]] = []
    ells, variances, tr_ells, lookup_vars = [], [], [], []
    ref: dict[str, np.ndarray] | None = None
    tr_ref: dict[str, np.ndarray] | None = None
    max_diff: float | None = 0.0
    baselines = None if args.baselines is None else args.baselines.split(",")
    for i, path in enumerate(members):
        model, ckpt = load_checkpoint(path)
        if not isinstance(model, LatentDynamics) or not model.logmass_var_head:
            raise SystemExit(f"{path}: not a LatentDynamics checkpoint with logmass_var_head")
        if val.frame_feats is None:
            val.cache_frame_features(model.encoder)
            tr.cache_frame_features(model.encoder)
        t = queries(model, val, budgets)
        t_tr = queries(model, tr, budgets)
        lookup = fit_lookup(t_tr)
        tr_ref = t_tr if tr_ref is None else tr_ref
        tr_ells.append(t_tr["ell"])
        if ref is None:
            ref = t
        elif not (np.array_equal(ref["y"], t["y"]) and np.array_equal(ref["c"], t["c"])):
            raise SystemExit("members disagree on the query set (different data?)")
        truth = -np.log(hidden[t["scene"], t["obj"], 0].astype(np.float64))
        ok = t["ok"].astype(bool)
        var = np.exp(t["lv"])
        lk = lookup_rows(lookup, t["c"], t["n_u"], t["b"])
        lookup_vars.append(lk)
        res = evaluate(t["y"], t["ell"], var, truth, t["c"], t["n_u"], t["b"], ok, lk)
        # Regression: the stage-3 checkpoint this member continues gives the same masses.
        if baselines is None:
            base = ckpt.get("config", {}).get("context", {}).get("warm_start")
        else:
            base = baselines[i] if baselines[0] != "none" else None
        if base and Path(base).exists():
            bmodel, _ = load_checkpoint(base)
            bm = np.stack(
                [
                    bmodel.mass_estimate(infer_z_budget(bmodel, val, b), val.obs[:, 0, 0])
                    .detach()
                    .double()
                    .numpy()
                    for b in budgets
                ]
            )
            m = val.mask.numpy()[None]
            diff = float(np.abs(np.where(m, bm - t["mass"], 0.0)).max())
            res["max_mass_diff_vs_stage3"] = diff
            res["stage3"] = base
            max_diff = diff if max_diff is None else max(max_diff, diff)
        else:
            print(
                f"note: no stage-3 checkpoint for {path} (warm start {base!r}); regression skipped"
            )
            max_diff = None
        res["lookup"] = {str(k): v for k, v in lookup.items()}
        res["drop"] = int((~ok).sum())
        per_member.append(res)
        ells.append(t["ell"])
        variances.append(var)
        print(f"\n== member {i}: {path} ({res['drop']} of {len(ok)} queries unusable) ==")
        print(table(res))

    assert ref is not None
    e = np.stack(ells)
    v = np.stack(variances)
    mean = e.mean(0)
    tot = v.mean(0) + e.var(0)
    truth = -np.log(hidden[ref["scene"], ref["obj"], 0].astype(np.float64))
    ok = ref["ok"].astype(bool)
    # Ensemble lookup baseline: each member's train-fitted lookup through the same total-variance
    # rule as the heads (see the module docstring for why).
    lk_tot = np.stack(lookup_vars).mean(0) + e.var(0)
    ens = evaluate(ref["y"], mean, tot, truth, ref["c"], ref["n_u"], ref["b"], ok, lk_tot)
    # Diagnostic only: a lookup fitted on the mixture mean's own train residuals (no rule).
    assert tr_ref is not None
    lk_mix = lookup_rows(
        fit_lookup({**tr_ref, "ell": np.stack(tr_ells).mean(0)}), ref["c"], ref["n_u"], ref["b"]
    )
    use = ok & np.isfinite(lk_mix)
    r2 = (ref["y"] - mean) ** 2
    ens["nll_lookup_mixture_mean"] = float(
        np.mean(0.5 * (LOG_2PI + np.log(lk_mix[use])) + r2[use] / (2 * lk_mix[use]))
    )
    ens["std_alea_c0"] = float(np.sqrt(v.mean(0))[ok & (ref["c"] == 0)].mean())
    ens["std_epi_c0"] = float(np.sqrt(e.var(0))[ok & (ref["c"] == 0)].mean())
    ens["std_alea_c1p"] = float(np.sqrt(v.mean(0))[ok & (ref["c"] >= 1)].mean())
    ens["std_epi_c1p"] = float(np.sqrt(e.var(0))[ok & (ref["c"] >= 1)].mean())
    print(f"\n== ensemble K={len(members)} (total variance) ==")
    print(table(ens))
    print(
        f"std split: c0 heads {ens['std_alea_c0']:.4f} members {ens['std_epi_c0']:.4f}; "
        f"c1p heads {ens['std_alea_c1p']:.4f} members {ens['std_epi_c1p']:.4f}"
    )
    print(
        f"diagnostic: count lookup fitted on the mixture mean's train residuals (no total-variance "
        f"rule) NLL {ens['nll_lookup_mixture_mean']:.4f}"
    )
    mean_err = evaluate(
        ref["y"],
        mean,
        ensemble_mean_error_var(e, v),
        truth,
        ref["c"],
        ref["n_u"],
        ref["b"],
        ok,
        lk_mix,
    )
    print(f"\n== diagnostic, ensemble K={len(members)}: variance of the mixture mean's error ==")
    print(table(mean_err))
    checks = criteria(ens, max_diff)
    print("\n== pass criteria (ensemble) ==")
    for name, passed, val_txt in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {val_txt}")
    all_ok = all(p for _n, p, _v in checks)
    print("ACCEPTED" if all_ok else "NOT ACCEPTED")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "members": members,
            "split": args.split,
            "scenes": len(val),
            "budgets": list(budgets),
            "per_member": per_member,
            "ensemble": ens,
            "ensemble_mean_error_var": mean_err,
            "criteria": [{"name": n, "pass": p, "value": v} for n, p, v in checks],
            "accepted": all_ok,
        }
        args.json.write_text(json.dumps(payload, indent=1, default=float))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
