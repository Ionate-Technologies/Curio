"""Why does the learned ensemble plateau near 40% mass error on the heavier-mass preset?

    uv run python scripts/diagnose_ood_mass.py \
        --members runs/ens_ind/s11/ctx_var/last.pt,...,runs/ens_ind/s15/ctx_var/last.pt \
        --scenes 100 --workers 6 --out results/active_learned/ood_mass_diagnosis.json

WHY this script exists: on `ood_mass` (mass 3-5, train 0.5-2) every strategy ends at ~0.40
relative mass error after 10 pushes and the learned 90% intervals almost never cover. That can
mean three different things, and each needs a different fix:

1. the observations do not pin the mass down (then no model change helps);
2. the observations do, but the learned readout (encoder MLP -> z -> linear inverse-mass head)
   does not extrapolate past the training range (then change the readout);
3. the dynamics model itself is off for heavy scenes (then the training range must widen).

So for the SAME heuristic loop as the full-size run (`run_learned_loop`, same unit seeds, so
unit (s, i) here is unit (s, i) of results/active_learned/run5_*) the script records, per object
after the final round:

- the model's mass (ensemble mean of `mass_estimate`, what the loop reports), and the learned
  log-mass Gaussian (mixture mean, total variance) with its 90% interval;
- the DIRECT physics estimate from observables only: for every push, inverse mass =
  (v0_post - v_pre) . J / |J|^2 with v_pre from the pre-impulse scene view (`observe_scene`,
  which an experimenter always has) and v0_post the recorded frame 0 (recorded after the impulse
  and before any physics step); pushes are pooled as m = 1 / mean(inverse mass);
- the members' z, for a linear probe fitted on the train preset and applied out of range.

Held-out prediction error at the final round is computed three ways, to separate the mass
readout from the dynamics: (model) as the loop does, launch with the model's mass; (direct) the
same z and dynamics, but the launch uses the direct inverse mass of the pushed object;
(oracle) roll out from the observed post-impulse frame 0, so no mass enters the launch at all.
Heavy objects move slower, so errors are also given relative to the mean true displacement.

Presets: `train`, `ood_mass`, and `sweep` (mass uniform on 0.3-6.0, everything else as train),
which traces the readout curve across and beyond the train range in one run. Hidden masses are
read only for scoring, after each loop.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from curio.active.engines import EXPERIMENT_KEYS, observe_scene
from curio.active.learned import LatentEnsembleEngine, full_frames
from curio.active.learned_loop import run_learned_loop
from curio.active.loop import heldout_actions_for, run_experiment
from curio.active.strategies import HeuristicStrategy
from curio.env.generator import RANGES, SceneRanges, generate_scene
from curio.env.scene import MAX_OBJ
from curio.env.simulate import scene_hidden_array
from curio.train.features import action_features
from curio.utils.seeding import derive_seed

PRESETS: dict[str, SceneRanges] = {
    "train": RANGES["train"],
    "ood_mass": RANGES["ood_mass"],
    "sweep": replace(RANGES["train"], mass=(0.3, 6.0)),
}
"""`sweep` is not a generator preset: it reuses the train ranges with a wide mass range, so the
readout curve can be read off one run. Its scene seeds use the tag `active_testbed/sweep`."""
MASS_BINS: tuple[float, ...] = (0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0)
HORIZONS: tuple[int, ...] = (10, 50)
Z90: float = 1.6448536269514722

_ENGINE: LatentEnsembleEngine | None = None


def _init(members: list[str], threads: int) -> None:
    global _ENGINE
    torch.set_num_threads(threads)
    _ENGINE = LatentEnsembleEngine.from_checkpoints(members)


def direct_inverse_mass(
    pre_obs: np.ndarray, experiments: list[dict[str, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """(mean inverse mass [MAX_OBJ] (NaN if never pushed), push counts [MAX_OBJ], per-push
    perpendicular residual |dv x J| / |J|^2) from observables only.

    WHY the perpendicular part: an impulse at the centre of mass changes velocity only along J,
    so a nonzero perpendicular component would mean frame 0 already contains something else
    (a contact, a physics step); it is the check that the measurement is clean."""
    sums = np.zeros(MAX_OBJ)
    counts = np.zeros(MAX_OBJ, dtype=np.int64)
    perp: list[float] = []
    v_pre = np.asarray(pre_obs, dtype=np.float64)[:, 2:4]
    for e in experiments:
        a = np.asarray(e["action"], dtype=np.float64)
        i = int(round(a[0]))
        j = np.array([a[2] * np.cos(a[1]), a[2] * np.sin(a[1])])
        dv = np.asarray(e["obs"][0, i, 2:4], dtype=np.float64) - v_pre[i]
        j2 = float(j @ j)
        sums[i] += float(dv @ j) / j2
        counts[i] += 1
        perp.append(abs(float(dv[0] * j[1] - dv[1] * j[0])) / j2)
    with np.errstate(invalid="ignore", divide="ignore"):
        inv = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return inv, counts, perp


@torch.no_grad()
def raw_log_inv_mass(
    engine: LatentEnsembleEngine, z: np.ndarray, pre_obs: np.ndarray
) -> np.ndarray:
    """[K, MAX_OBJ] inverse-mass head output BEFORE `log_inv_mass`'s [-6, 6] clamp, to show
    whether the clamp is ever reached."""
    obs = torch.as_tensor(pre_obs, dtype=torch.float32)[None]
    out = []
    for mem, zk in zip(engine.members, z, strict=True):
        zt = torch.as_tensor(zk, dtype=torch.float32)[None]
        out.append(mem.log_inv_mass_raw(zt, obs)[0].double().numpy())
    return np.stack(out)


@torch.no_grad()
def heldout_errors(
    engine: LatentEnsembleEngine,
    belief: Any,
    view: dict[str, np.ndarray],
    heldout: list[dict[str, np.ndarray]],
    inv_direct: np.ndarray,
) -> dict[str, list[list[float]]]:
    """{variant: [[err@10, err@50, disp@10, disp@50] per held-out experiment]} for the three
    launch variants (model / direct / oracle), ensemble-mean prediction, mean over real objects
    of the position error (px); disp = mean true displacement from frame 0 (px)."""
    mask = view["mask"]
    f = max(HORIZONS)
    acts = np.stack([np.asarray(h["action"], dtype=np.float64) for h in heldout])
    act_t = torch.as_tensor(acts, dtype=torch.float32)
    c = len(heldout)
    pre = torch.as_tensor(view["pre_obs"], dtype=torch.float32)[None].expand(c, -1, -1)
    mk = torch.as_tensor(mask)[None].expand(c, -1)
    st = torch.as_tensor(view["statics"], dtype=torch.float32)[None].expand(c, -1, -1)
    sm = torch.as_tensor(view["static_mask"])[None].expand(c, -1)
    true = np.stack([np.asarray(h["obs"], dtype=np.float64) for h in heldout])

    af = action_features(act_t)  # [C, O, 3]
    preds: dict[str, list[np.ndarray]] = {"model": [], "direct": [], "oracle": []}
    oracle_post = torch.as_tensor(true[:, 0], dtype=torch.float32)
    for mem, z in zip(engine.members, belief.z, strict=True):
        zz = torch.as_tensor(z, dtype=torch.float32)[None].expand(c, -1, -1)
        model_inv = mem.inv_mass(zz, pre)  # [C, O]
        d = torch.as_tensor(inv_direct, dtype=torch.float32)[None].expand(c, -1)
        inv_d = torch.where(torch.isfinite(d), d, model_inv)
        posts = {
            "model": mem.apply_impulse(pre, act_t, zz, mk),
            "direct": torch.cat(
                [
                    pre[..., :2],
                    pre[..., 2:4] + af[..., 1:3] * (inv_d * af[..., 0] * mk.float())[..., None],
                    pre[..., 4:],
                ],
                dim=-1,
            ),
            "oracle": oracle_post,
        }
        for name, post in posts.items():
            hist = post[:, None].expand(-1, mem.features.history, -1, -1)
            states = mem.rollout(hist, st, act_t, f, mk, sm, zz)
            preds[name].append(full_frames(post, states).double().numpy())
    out: dict[str, list[list[float]]] = {}
    for name, p in preds.items():
        mean = np.mean(p, axis=0)  # [C, F+1, 6, 8]
        rows = []
        for i in range(c):
            r = [
                float(np.linalg.norm(mean[i, h, mask, :2] - true[i, h, mask, :2], axis=-1).mean())
                for h in HORIZONS
            ]
            r += [
                float(np.linalg.norm(true[i, h, mask, :2] - true[i, 0, mask, :2], axis=-1).mean())
                for h in HORIZONS
            ]
            rows.append(r)
        out[name] = rows
    return out


def run_unit(job: tuple[str, int, int, int, int]) -> dict[str, Any]:
    """One (preset, seed, scene) unit: heuristic loop, then the final-round diagnostics."""
    preset, seed, index, budget, n_held = job
    engine = _ENGINE
    assert engine is not None
    scene = generate_scene(derive_seed(seed, f"active_testbed/{preset}", index), PRESETS[preset])
    heldout = [
        run_experiment(scene, a) for a in heldout_actions_for(scene.seed, n_held, scene.n_objects)
    ]
    dists: list[tuple[np.ndarray, np.ndarray]] = []
    res, _ = run_learned_loop(
        scene,
        HeuristicStrategy(),
        budget,
        np.random.default_rng(derive_seed(seed, "active_loop", index)),
        engine=engine,
        heldout=heldout,
        member_logmass_dist=dists,
    )
    view = observe_scene(scene)
    exps = [
        {
            "obs": res.observations[r],
            "action": res.actions[r].astype(np.float32),
            "mask": view["mask"],
            "statics": view["statics"].astype(np.float32),
            "static_mask": view["static_mask"],
        }
        for r in range(budget)
    ]
    belief = engine.update([{k: e[k] for k in EXPERIMENT_KEYS} for e in exps])
    inv_direct, counts, perp = direct_inverse_mass(view["pre_obs"], exps)
    true_mass = scene_hidden_array(scene)[:, 0]  # scoring only
    log_inv_raw = raw_log_inv_mass(engine, belief.z, view["pre_obs"])
    lm_mean, lm_var = dists[-1]
    objects = []
    for i in np.flatnonzero(view["mask"]):
        mix_mean = float(lm_mean[:, i].mean())
        mix_var = float(lm_var[:, i].mean() + lm_mean[:, i].var())
        objects.append(
            {
                "true_mass": float(true_mass[i]),
                "n_pushes": int(counts[i]),
                "model_mass": float(belief.mass[:, i].mean()),
                "model_member_mass": belief.mass[:, i].tolist(),
                "log_inv_raw": log_inv_raw[:, i].tolist(),
                "learned_logm_mean": mix_mean,
                "learned_logm_std": float(np.sqrt(mix_var)),
                "direct_mass": float(1.0 / inv_direct[i]) if counts[i] > 0 else float("nan"),
                "shape": float(view["pre_obs"][i, 6]),
                "size": float(view["pre_obs"][i, 7]),
                # The encoder's z only: with mass_evidence the belief also carries the pooled
                # log evidence, and a probe on that would test the formula, not z.
                "z": belief.z[:, i, : engine.members[0].z_dim].tolist(),
            }
        )
    held = heldout_errors(engine, belief, view, heldout, inv_direct)
    return {
        "preset": preset,
        "seed": seed,
        "scene": index,
        "loop_mass_rel_final": float(res.mass_rel_error[-1]),
        "loop_heldout_final": res.heldout_error[-1].tolist(),
        "objects": objects,
        "perp_residual": perp,
        "heldout": held,
    }


def _bin_table(objs: list[dict[str, Any]]) -> list[dict[str, float]]:
    """Per true-mass bin: model vs direct vs learned-interval statistics."""
    rows = []
    t = np.array([o["true_mass"] for o in objs])
    for lo, hi in zip(MASS_BINS[:-1], MASS_BINS[1:], strict=True):
        sel = [o for o, m in zip(objs, t, strict=True) if lo <= m < hi]
        if not sel:
            continue
        tm = np.array([o["true_mass"] for o in sel])
        mm = np.array([o["model_mass"] for o in sel])
        dm = np.array([o["direct_mass"] for o in sel])
        lmu = np.array([o["learned_logm_mean"] for o in sel])
        lsd = np.array([o["learned_logm_std"] for o in sel])
        member = np.array([o["model_member_mass"] for o in sel])
        inside = np.abs(np.log(tm) - lmu) <= Z90 * lsd
        rows.append(
            {
                "bin": f"[{lo}, {hi})",
                "n": len(sel),
                "true_mean": float(tm.mean()),
                "model_mean": float(mm.mean()),
                "model_min": float(mm.min()),
                "model_max": float(mm.max()),
                "model_over_true_median": float(np.median(mm / tm)),
                "model_rel_err": float(np.mean(np.abs(mm - tm) / tm)),
                "model_logratio_std": float(np.std(np.log(mm / tm))),
                "member_logmass_std": float(np.mean(np.log(member).std(axis=1))),
                "direct_rel_err": float(np.nanmean(np.abs(dm - tm) / tm)),
                "direct_rel_err_max": float(np.nanmax(np.abs(dm - tm) / tm)),
                "learned_mass_mean": float(np.exp(lmu).mean()),
                "learned_logm_std_mean": float(lsd.mean()),
                "learned_cov90": float(inside.mean()),
            }
        )
    return rows


def _push_table(objs: list[dict[str, Any]]) -> list[dict[str, float]]:
    """Model relative mass error by how often the object was pushed (0, 1, 2, 3+). WHY: if a
    push pins a mass down, the loop's remaining error sits on objects it did not push, which is
    what keeps the choice of experiment a real question."""
    rows = []
    n = np.array([o["n_pushes"] for o in objs])
    for lo, hi, tag in ((0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 10**6, "3+")):
        sel = [o for o, k in zip(objs, n, strict=True) if lo <= k <= hi]
        if not sel:
            continue
        tm = np.array([o["true_mass"] for o in sel])
        mm = np.array([o["model_mass"] for o in sel])
        rows.append(
            {
                "n_pushes": tag,
                "n": len(sel),
                "model_rel_err": float(np.mean(np.abs(mm - tm) / tm)),
                "learned_logm_std_mean": float(np.mean([o["learned_logm_std"] for o in sel])),
            }
        )
    return rows


def _ols(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    a = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    pred = a @ coef
    r2 = 1.0 - float(((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))
    return {"slope": float(coef[0]), "intercept": float(coef[1]), "r2": r2, "n": int(x.size)}


def _probe_x(objs: list[dict[str, Any]], k: int) -> np.ndarray:
    return np.array([o["z"][k] + [o["shape"], o["size"] / 30.0] for o in objs])


def _ridge_fit(x: np.ndarray, y: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    mu, sd = x.mean(0), x.std(0) + 1e-8
    xs = np.hstack([(x - mu) / sd, np.ones((len(x), 1))])
    reg = lam * np.eye(xs.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(xs.T @ xs / len(x) + reg, xs.T @ y / len(x))
    return np.concatenate([w, mu, sd])


def _ridge_predict(params: np.ndarray, x: np.ndarray) -> np.ndarray:
    d = x.shape[1]
    w, mu, sd = params[: d + 1], params[d + 1 : 2 * d + 1], params[2 * d + 1 :]
    return np.hstack([(x - mu) / sd, np.ones((len(x), 1))]) @ w


def probe_report(by_preset: dict[str, list[dict[str, Any]]], k: int) -> dict[str, Any]:
    """Linear probe log m ~ [z, shape, size] per member (ensemble-averaged prediction).

    Fitted on the train preset and applied to the others: does a NEW linear readout of the
    same z extrapolate? Also fitted in-sample on ood_mass with 5-fold CV: is the mass
    variation inside 3-5 still present in z at all (z not saturated)?"""
    out: dict[str, Any] = {}
    train = by_preset.get("train", [])
    if train:
        y_tr = np.log([o["true_mass"] for o in train])
        params = [_ridge_fit(_probe_x(train, j), y_tr) for j in range(k)]
        for name, objs in by_preset.items():
            y = np.log([o["true_mass"] for o in objs])
            pred = np.mean([_ridge_predict(p, _probe_x(objs, j)) for j, p in enumerate(params)], 0)
            mass = np.exp(pred)
            tm = np.exp(y)
            out[f"train_fit_on_{name}"] = {
                "rel_err": float(np.mean(np.abs(mass - tm) / tm)),
                "fit_of_pred_on_true_logm": _ols(y, pred),
            }
    for name in ("ood_mass", "sweep"):
        objs = by_preset.get(name, [])
        if len(objs) < 20:
            continue
        y = np.log([o["true_mass"] for o in objs])
        rng = np.random.default_rng(0)
        fold = rng.integers(0, 5, size=len(objs))
        pred = np.zeros_like(y)
        for f in range(5):
            tr, te = fold != f, fold == f
            ps = [_ridge_fit(_probe_x(objs, j)[tr], y[tr]) for j in range(k)]
            pred[te] = np.mean(
                [_ridge_predict(p, _probe_x(objs, j)[te]) for j, p in enumerate(ps)], 0
            )
        tm = np.exp(y)
        out[f"cv_in_sample_{name}"] = {
            "rel_err": float(np.mean(np.abs(np.exp(pred) - tm) / tm)),
            "fit_of_pred_on_true_logm": _ols(y, pred),
        }
    return out


def heldout_report(units: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for variant in ("model", "direct", "oracle"):
        rows = np.array([r for u in units for r in u["heldout"][variant]])
        cell: dict[str, float] = {}
        for j, h in enumerate(HORIZONS):
            cell[f"err@{h}"] = float(rows[:, j].mean())
            cell[f"disp@{h}"] = float(rows[:, 2 + j].mean())
            cell[f"err_over_disp@{h}"] = float(rows[:, j].sum() / rows[:, 2 + j].sum())
        out[variant] = cell
    return out


def summarise(units: list[dict[str, Any]], k: int) -> dict[str, Any]:
    by: dict[str, list[dict[str, Any]]] = {}
    for u in units:
        by.setdefault(u["preset"], []).extend(u["objects"])
    report: dict[str, Any] = {"per_preset": {}}
    for preset, objs in by.items():
        pu = [u for u in units if u["preset"] == preset]
        tm = np.array([o["true_mass"] for o in objs])
        mm = np.array([o["model_mass"] for o in objs])
        dm = np.array([o["direct_mass"] for o in objs])
        raw = np.array([o["log_inv_raw"] for o in objs])
        perp = np.array([x for u in pu for x in u["perp_residual"]])
        ok = np.isfinite(dm)
        lmu = np.array([o["learned_logm_mean"] for o in objs])
        lsd = np.array([o["learned_logm_std"] for o in objs])
        report["per_preset"][preset] = {
            "n_units": len(pu),
            "n_objects": len(objs),
            "share_objects_pushed": float(ok.mean()),
            "loop_mass_rel_final": float(np.mean([u["loop_mass_rel_final"] for u in pu])),
            "model_rel_err": float(np.mean(np.abs(mm - tm) / tm)),
            "direct_rel_err": float(np.mean(np.abs(dm[ok] - tm[ok]) / tm[ok])),
            "direct_rel_err_max": float(np.max(np.abs(dm[ok] - tm[ok]) / tm[ok])),
            "direct_perp_residual_max": float(perp.max()) if perp.size else float("nan"),
            "learned_cov90": float(np.mean(np.abs(np.log(tm) - lmu) <= Z90 * lsd)),
            "learned_logm_std_mean": float(lsd.mean()),
            "learned_logm_abs_err_mean": float(np.mean(np.abs(np.log(tm) - lmu))),
            "head_log_inv_raw_range": [float(raw.min()), float(raw.max())],
            "fit_log_model_on_log_true": _ols(np.log(tm), np.log(mm)),
            "fit_log_model_on_log_direct": _ols(np.log(dm[ok]), np.log(mm[ok])),
            "model_mass_range": [float(mm.min()), float(mm.max())],
            "true_mass_range": [float(tm.min()), float(tm.max())],
            "bins": _bin_table(objs),
            "by_pushes": _push_table(objs),
            "heldout_final_round": heldout_report(pu),
        }
    report["probe"] = probe_report(by, k)
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--members", required=True, help="comma-separated checkpoint paths")
    p.add_argument("--presets", default="train,ood_mass,sweep")
    p.add_argument("--scenes", type=int, default=100, help="scenes per preset")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=10)
    p.add_argument("--n-heldout", type=int, default=6)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    p.add_argument(
        "--out", type=Path, default=Path("results/active_learned/ood_mass_diagnosis.json")
    )
    args = p.parse_args(argv)
    members = [m.strip() for m in args.members.split(",") if m.strip()]
    presets = [s.strip() for s in args.presets.split(",") if s.strip()]
    jobs = [
        (pr, args.seed, i, args.budget, args.n_heldout)
        for pr in presets
        for i in range(args.scenes)
    ]
    t0 = time.perf_counter()
    if args.workers > 1:
        with multiprocessing.Pool(
            args.workers, initializer=_init, initargs=(members, args.threads)
        ) as pool:
            units = pool.map(run_unit, jobs, chunksize=1)
    else:
        _init(members, args.threads)
        units = [run_unit(j) for j in jobs]
    wall = time.perf_counter() - t0
    k = len(members)
    payload = {
        "meta": {
            "members": members,
            "presets": {pr: {"mass": list(PRESETS[pr].mass)} for pr in presets},
            "scenes_per_preset": args.scenes,
            "seed": args.seed,
            "budget": args.budget,
            "strategy": "heuristic",
            "wall_seconds": wall,
        },
        **summarise(units, k),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
