"""Milestone 4 gate: held-out rollout error vs context budget, and linear probes from z.

    uv run python scripts/eval_context.py --checkpoint runs/ctx/best.pt \
        --ablation runs/ctx_abl/best.pt --baseline runs/graph/best.pt --json results/m4_eval.json

For each split (`multi_test_id` and the four `multi_test_ood_*`) and each context budget B in
{0, 1, 2, 3, 5, 10}: z is inferred from the FIRST B experiments of each scene (the stored random
actions, i.e. the "random strategy") and experiments 10..15 are held-out targets, rolled out for
50 steps from frame 0.

(a) Rollout position error @1/5/10/50 (mean over real objects, plus the median @50) for the
    z-model, the no-z ablation (same architecture and training budget, z = prior) and the
    original Milestone 3 graph model. The last two do not use context, so they are one row each.
(b) Linear probe z -> mass, log-mass, friction, elasticity (`curio.eval.probes`): fitted on z of
    `multi_val` scenes at the same budget, scored on the test split's scenes (held-out R^2 with
    a scene-bootstrap 95% CI and a shuffled-label control). Hidden labels are read ONLY here.
(c) The same probe's R^2 on objects pushed at least once in the context vs never pushed.

For checkpoints with an impulse-response head (`impulse_head: true`), also:
(d) Launch velocity of the pushed object in each held-out experiment, predicted from the
    PRE-impulse state + action + z (`LatentDynamics.apply_impulse`): mean |error| in px/s and
    median relative error |error| / |v0 - v_pre|, split by whether the target's pushed object
    was pushed in the context. "Prior mass" is the z-model at B = 0.
(e) The head's mass estimate 1 / inv_mass against the true mass (scoring only): median and mean
    relative error and R^2 (no fit) over all real objects, and split pushed / not pushed.
(f) Held-out rollout error from the PREDICTED post-impulse frame 0 (the active loop's protocol,
    `LatentDynamics.predict_experiment`), next to the true-frame-0 protocol of (a).
`--compare old.json` prints the earlier run's roll@50 per budget next to this one.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from curio.data.multi import load_multi_split
from curio.eval.probes import MASS_R2_TARGET, PROBE_TARGETS, fit_linear_probe
from curio.models.latent_dynamics import LatentDynamics
from curio.train.context_trainer import (
    MultiTensors,
    heldout_rollout_errors,
    infer_z_budget,
    launch_errors,
)
from curio.train.trainer import load_checkpoint

SPLITS: tuple[str, ...] = (
    "multi_test_id",
    "multi_test_ood_mass",
    "multi_test_ood_friction",
    "multi_test_ood_elasticity",
    "multi_test_ood_objects",
)
BUDGETS: tuple[int, ...] = (0, 1, 2, 3, 5, 10)
STEPS: tuple[int, ...] = (1, 5, 10, 50)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="z-model (LatentDynamics)")
    p.add_argument("--ablation", type=Path, default=None, help="no-z ablation checkpoint")
    p.add_argument("--baseline", type=Path, default=Path("runs/graph/best.pt"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    p.add_argument("--budgets", nargs="+", type=int, default=list(BUDGETS))
    p.add_argument("--max-scenes", type=int, default=None, help="first N scenes per split")
    p.add_argument("--probe-split", default="multi_val", help="scenes the probe is fitted on")
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--compare", type=Path, default=None, help="earlier --json to compare with")
    return p.parse_args(argv)


def rollout_summary(err: np.ndarray) -> dict[str, float]:
    """err [N, targets, horizon, MAX_OBJ] (NaN on padding) -> mean @steps and median @50."""
    out = {f"roll@{s}": float(np.nanmean(err[:, :, s - 1])) for s in STEPS}
    out["median@50"] = float(np.nanmedian(err[:, :, 49]))
    return out


def pushed_in_context(action: np.ndarray, budget: int) -> np.ndarray:
    """[N, MAX_OBJ] bool: object pushed in at least one of the first `budget` experiments."""
    n, n_obj = action.shape[0], 6
    out = np.zeros((n, n_obj), dtype=bool)
    for e in range(budget):
        ids = np.round(action[:, e, 0]).astype(int)
        ok = ids >= 0
        out[np.arange(n)[ok], ids[ok]] = True
    return out


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    sst = float(((y - y.mean()) ** 2).sum())
    return float(1.0 - ((y - pred) ** 2).sum() / sst) if sst > 0 and len(y) > 1 else float("nan")


def mass_metrics(est: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Relative error and R^2 (no fit) of mass estimates; also R^2 in log space."""
    if len(true) == 0:
        return {"n": 0.0}
    rel = np.abs(est - true) / true
    return {
        "n": float(len(true)),
        "rel_median": float(np.median(rel)),
        "rel_mean": float(np.mean(rel)),
        "r2": _r2(true, est),
        "r2_log": _r2(np.log(true), np.log(est)),
    }


def impulse_metrics(
    model: LatentDynamics,
    data: MultiTensors,
    z: torch.Tensor,
    hidden: np.ndarray,
    mask: np.ndarray,
    pushed: np.ndarray,
) -> dict[str, Any]:
    """(d), (e) and (f) for one model and one z."""
    le = launch_errors(model, data, z)
    in_ctx = pushed[le["scene"], le["obj"]]
    launch: dict[str, Any] = {}
    for name, sel in (("all", np.ones_like(in_ctx)), ("pushed", in_ctx), ("not", ~in_ctx)):
        a, r = le["abs"][sel], le["rel"][sel]
        launch[name] = {
            "n": float(np.isfinite(a).sum()),
            "abs_mean": float(np.nanmean(a)) if np.isfinite(a).any() else float("nan"),
            "rel_median": float(np.nanmedian(r)) if np.isfinite(r).any() else float("nan"),
        }
    with torch.no_grad():
        est = model.mass_estimate(z, data.obs[:, 0, 0]).double().numpy()
    true = hidden[..., 0].astype(np.float64)
    mass = {
        "all": mass_metrics(est[mask], true[mask]),
        "pushed": mass_metrics(est[mask & pushed], true[mask & pushed]),
        "not": mass_metrics(est[mask & ~pushed], true[mask & ~pushed]),
    }
    roll_pre = rollout_summary(heldout_rollout_errors(model, data, z, from_pre=True))
    return {"launch": launch, "mass": mass, "roll_from_pre": roll_pre}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    model, _ = load_checkpoint(args.checkpoint)
    if not isinstance(model, LatentDynamics):
        raise SystemExit(f"{args.checkpoint} is not a LatentDynamics checkpoint")
    ablation = load_checkpoint(args.ablation)[0] if args.ablation else None
    baseline = load_checkpoint(args.baseline)[0] if args.baseline else None

    probe_raw = load_multi_split(args.data, args.probe_split)
    probe_data = MultiTensors.from_multi(probe_raw)
    probe_hidden, probe_mask = probe_raw["hidden"], probe_raw["mask"]
    # The probe reads the encoder's z only (`latent`): with mass_evidence the belief also holds
    # the pooled log evidence, and a probe on that would test the formula, not what z learned.
    z_probe = {b: model.latent(infer_z_budget(model, probe_data, b)).numpy() for b in args.budgets}
    old = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else None

    results: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "ablation": str(args.ablation) if args.ablation else None,
        "baseline": str(args.baseline) if args.baseline else None,
        "probe_split": args.probe_split,
        "compare": str(args.compare) if args.compare else None,
        "splits": {},
    }
    for split in args.splits:
        t0 = time.perf_counter()
        raw = load_multi_split(args.data, split)
        data = MultiTensors.from_multi(raw, args.max_scenes)
        n = len(data)
        hidden, mask = raw["hidden"][:n], raw["mask"][:n]
        action = raw["action"][:n]
        res: dict[str, Any] = {"n_scenes": n, "budgets": {}}
        if ablation is not None:
            res["ablation"] = rollout_summary(heldout_rollout_errors(ablation, data, None))
            if getattr(ablation, "impulse_head", False):
                assert isinstance(ablation, LatentDynamics)
                res["ablation_impulse"] = impulse_metrics(
                    ablation,
                    data,
                    ablation.prior_z(data.mask),
                    hidden,
                    mask,
                    np.zeros_like(mask),
                )
        if baseline is not None:
            res["baseline"] = rollout_summary(heldout_rollout_errors(baseline, data, None))
        for b in args.budgets:
            z = infer_z_budget(model, data, b)
            row: dict[str, Any] = rollout_summary(heldout_rollout_errors(model, data, z))
            pushed = pushed_in_context(action, b)
            if b > 0:
                pr = fit_linear_probe(
                    z_probe[b],
                    probe_hidden,
                    probe_mask,
                    model.latent(z).numpy(),
                    hidden,
                    mask,
                    groups_test=pushed.astype(int),
                    group_names={0: "never", 1: "pushed"},
                )
                row["probe"] = {
                    "r2": pr.r2,
                    "ci95": pr.ci95,
                    "r2_shuffled": pr.r2_shuffled,
                    "r2_train": pr.r2_train,
                    "by_group": pr.r2_by_group,
                    "passes_mass_gate": pr.passes_gate(),
                }
            row["frac_pushed"] = float(pushed[mask].mean())
            if model.impulse_head:
                row["impulse"] = impulse_metrics(model, data, z, hidden, mask, pushed)
            res["budgets"][str(b)] = row
        res["seconds"] = time.perf_counter() - t0
        results["splits"][split] = res
        print_split(split, res)
        if model.impulse_head:
            print_impulse(res)
        if old is not None and split in old.get("splits", {}):
            print_compare(res, old["splits"][split])
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


def print_split(split: str, res: dict[str, Any]) -> None:
    print(
        f"\n=== {split} ({res['n_scenes']} scenes, held-out experiments 10-15, "
        f"{res['seconds']:.0f}s) ==="
    )
    head = f"{'model':<22}" + "".join(f"{'roll@' + str(s):>9}" for s in STEPS) + f"{'med@50':>9}"
    print(head)

    def line(name: str, r: dict[str, float]) -> None:
        cells = "".join(f"{r[f'roll@{s}']:>9.2f}" for s in STEPS)
        print(f"{name:<22}{cells}{r['median@50']:>9.2f}")

    if "baseline" in res:
        line("graph (M3, no z)", res["baseline"])
    if "ablation" in res:
        line("no-z ablation", res["ablation"])
    for b, r in res["budgets"].items():
        line(f"z-model B={b}", r)
    print(
        f"\nlinear probe (fit on val z, held-out R^2 [95% CI] / shuffled), "
        f"gate: mass R^2 >= {MASS_R2_TARGET}"
    )
    print(
        f"{'B':>3} "
        + "".join(f"{t:>28}" for t in PROBE_TARGETS)
        + f"{'mass pushed/never':>22}{'frac pushed':>12}"
    )
    for b, r in res["budgets"].items():
        if "probe" not in r:
            continue
        p = r["probe"]
        cells = ""
        for t in PROBE_TARGETS:
            lo, hi = p["ci95"][t]
            cells += f"{p['r2'][t]:>7.3f} [{lo:>6.3f},{hi:>6.3f}]/{p['r2_shuffled'][t]:>6.3f}"
        g = p["by_group"]
        pm = g.get("pushed", {}).get("mass", float("nan"))
        nm = g.get("never", {}).get("mass", float("nan"))
        print(f"{b:>3} {cells}{pm:>11.3f}/{nm:>9.3f}{r['frac_pushed']:>12.2f}")
    print("probe log_mass R^2, pushed in context / never pushed:")
    for b, r in res["budgets"].items():
        if "probe" in r:
            g = r["probe"]["by_group"]
            pl = g.get("pushed", {}).get("log_mass", float("nan"))
            nl = g.get("never", {}).get("log_mass", float("nan"))
            print(f"  B={b:<3} {pl:>7.3f} / {nl:>7.3f}")


def print_impulse(res: dict[str, Any]) -> None:
    """Tables (d), (e), (f)."""
    rows = [(f"z-model B={b}", r["impulse"]) for b, r in res["budgets"].items()]
    if "ablation_impulse" in res:
        rows.insert(0, ("no-z ablation", res["ablation_impulse"]))
    print("\nlaunch velocity of the pushed object from the PRE-impulse state (held-out exps):")
    print(f"{'model':<18}{'|err| px/s':>11}{'rel med':>9}   {'rel med: pushed in ctx / not':>30}")
    for name, m in rows:
        la = m["launch"]
        print(
            f"{name:<18}{la['all']['abs_mean']:>11.2f}{la['all']['rel_median']:>9.3f}   "
            f"{la['pushed']['rel_median']:>14.3f} (n={la['pushed']['n']:.0f}) / "
            f"{la['not']['rel_median']:.3f} (n={la['not']['n']:.0f})"
        )
    print("\nmass estimate 1/inv_mass vs true mass (labels for scoring only):")
    print(
        f"{'model':<18}{'all: rel med':>13}{'rel mean':>9}{'R2':>8}{'R2 log':>8}"
        f"{'pushed: rel med':>17}{'R2 log':>8}{'not: rel med':>14}{'R2 log':>8}"
    )
    for name, m in rows:
        a, p, q = m["mass"]["all"], m["mass"]["pushed"], m["mass"]["not"]
        print(
            f"{name:<18}{a['rel_median']:>13.3f}{a['rel_mean']:>9.3f}{a['r2']:>8.3f}"
            f"{a['r2_log']:>8.3f}{p.get('rel_median', float('nan')):>17.3f}"
            f"{p.get('r2_log', float('nan')):>8.3f}{q.get('rel_median', float('nan')):>14.3f}"
            f"{q.get('r2_log', float('nan')):>8.3f}"
        )
    print("\nheld-out rollout from the PREDICTED post-impulse frame 0 (active-loop protocol):")
    for name, m in rows:
        r = m["roll_from_pre"]
        cells = "".join(f"{r[f'roll@{s}']:>9.2f}" for s in STEPS)
        print(f"{name:<22}{cells}{r['median@50']:>9.2f}")


def print_compare(res: dict[str, Any], old: dict[str, Any]) -> None:
    """roll@50 (true frame 0) of this run vs an earlier --json, per budget."""
    print("\nroll@50 vs earlier run (true-frame-0 protocol): this / earlier")
    if "ablation" in res and "ablation" in old:
        print(
            f"  no-z ablation  {res['ablation']['roll@50']:.2f} / {old['ablation']['roll@50']:.2f}"
        )
    for b, r in res["budgets"].items():
        if b in old.get("budgets", {}):
            print(f"  z-model B={b:<3} {r['roll@50']:.2f} / {old['budgets'][b]['roll@50']:.2f}")


if __name__ == "__main__":
    raise SystemExit(main())
