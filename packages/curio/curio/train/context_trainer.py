"""End-to-end training of the context encoder + z-conditioned graph model (Milestone 4).

Recipe (one step):

1. Sample `n_scenes = batch_size // windows_per_scene` scenes of a multi-experiment split and a
   random permutation of each scene's experiments. The first `k_max` of the permutation are
   context candidates, of which the first k are used (k uniform in {0..k_max} per scene, so the
   prior, k = 0, is trained too); the next `windows_per_scene` experiments are the TARGETS, so a
   target is never in its own context.
2. z = encoder(context experiments) [n_scenes, MAX_OBJ, z_dim], repeated for each target window.
3. Loss = `curio.train.trainer.multistep_loss` of the z-conditioned dynamics on one random
   window of each target experiment, with the same noise injection and K curriculum as the
   Milestone 3 trainer. The gradient flows into the encoder ONLY through this next-state loss:
   hidden labels are never loaded into the tensors used here (`MultiTensors` drops them).
4. AdamW with separate learning rates for the encoder (fresh) and the warm-started dynamics.

Ablation (`ablate_context: true`): identical architecture, data, steps and schedule, but k = 0
always, so z is the learned prior (a constant per-object vector) and the model is the warm-start
graph model fine-tuned on the same multi-experiment data without context. It is the fair "no-z"
comparison: any gap between it and the context model is due to the context, not to extra
training or the different data.

Validation (`validate_context`): rollouts of 50 steps from frame 0 of held-out experiments
10..15 of the first `val_scenes` val scenes, with the first `val_budget` experiments as context
(0 for the ablation); `best.pt` is the checkpoint with the lowest mean error over the 50 steps.

Learned log-mass variance (stage 4, `var_only: true`, needs `logmass_var_head: true`): every
parameter except `logmass_var_net.*` is frozen, z is inferred without gradient, and the only
loss is `var_weight * logmass_nll`: the Gaussian NLL of the observed log inverse mass
y = log((dv_obs . J) / |J|^2) of the pushed object of each target experiment (exact
self-supervision from motion: frame 0 is recorded after the impulse and before any physics
step, so dv_obs = J / m up to ~1e-5). Batches are unchanged: k ~ U{0..k_max} context
experiments, so ~27% of queries are objects never pushed in their context (a third of them with
no context at all) and the rest pushed 1..10 times. The head's inputs besides z are the push
counts and measurement-quality features of the context (`latent_dynamics.logmass_inputs`); the
proximity features need every frame, so they come from `MultiTensors.proximity` (observed
positions and sizes only, not the engine's contact labels), computed once per split.
Validation is `validate_logmass` and `best.pt` the lowest `lm_nll`. With `var_weight > 0` and
`var_only: false` the term is added to the stage-3 loss instead; the detaches inside
`LatentDynamics.logmass_head` keep it off the backbone.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from curio.env.scene import MAX_OBJ
from curio.models.base import STATE_DIM, rollout_states
from curio.models.context_encoder import ContextEncoder
from curio.models.latent_dynamics import LatentDynamics, experiment_proximity, logmass_inputs
from curio.train.features import action_features, history_windows
from curio.train.trainer import (
    TrainConfig,
    WindowBatch,
    add_state_noise,
    curriculum_k,
    lr_factor,
    multistep_loss,
    save_checkpoint,
)

HELD_OUT: tuple[int, ...] = tuple(range(10, 16))
"""Held-out target experiments of the active-learning test bed (`configs/data_multi.yaml`)."""
MULTI_INPUT_KEYS: tuple[str, ...] = ("obs", "action", "mask", "statics", "static_mask")


@dataclass
class ContextConfig:
    """The `context:` section of a config."""

    k_max: int = 10
    """Largest number of context experiments sampled in training (k is uniform in 0..k_max)."""
    windows_per_scene: int = 2
    """Target experiments (one window each) per sampled scene; batch_size must be a multiple."""
    ablate_context: bool = False
    """k = 0 always: the no-z ablation with the same architecture and budget."""
    encoder_lr: float = 1e-3
    val_scenes: int = 100
    val_budget: int = 5
    warm_start: str | None = "runs/graph/best.pt"
    """A no-z `GraphDynamics` checkpoint (z input columns zeroed) or a `LatentDynamics` one
    (loaded whole; a missing impulse head keeps its zero init)."""
    impulse_weight: float = 0.0
    """Weight of the launch-velocity (impulse-response) loss; needs `impulse_head: true`."""
    var_only: bool = False
    """Stage 4: train ONLY the learned log-mass variance head on a frozen member (needs
    `logmass_var_head: true` and `var_weight > 0`); z, the mass head and the dynamics stay
    bit-identical."""
    var_weight: float = 0.0
    """Weight of `logmass_nll` (the learned log-mass variance head's likelihood)."""
    var_mean_offset: bool = True
    """Learn an offset on the point head's log inverse mass; False keeps the point head's mean
    (its offset output stays exactly 0) and lets the variance absorb its bias."""

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ContextConfig:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown context config keys {unknown}; known: {sorted(known)}")
        return cls(**dict(d))


@dataclass
class MultiTensors:
    """A multi-experiment split as CPU tensors, inputs only (`hidden`/`contacts` never copied)."""

    obs: torch.Tensor  # [N, E, T, MAX_OBJ, 8]
    action: torch.Tensor  # [N, E, 3]
    mask: torch.Tensor  # [N, MAX_OBJ]
    statics: torch.Tensor  # [N, MAX_STATIC, 5]
    static_mask: torch.Tensor  # [N, MAX_STATIC]
    provenance: dict[str, Any]
    frame_feats: torch.Tensor | None = None
    _pre: tuple[torch.Tensor, torch.Tensor] | None = None
    _proximity: torch.Tensor | None = None

    def proximity(self, chunk: int = 50) -> torch.Tensor:
        """[N, E, MAX_OBJ] bool `experiment_proximity` of every experiment, computed once.
        Derived from `obs` only (positions and sizes), never from the engine's `contacts` labels,
        which `from_multi` does not copy. WHY cached: the log-mass head's proximity features
        need every frame, but the context batches carry only frame 0 when frame features are
        cached (`cache_frame_features`)."""
        if self._proximity is None:
            parts = [
                experiment_proximity(self.obs[lo : lo + chunk], self.mask[lo : lo + chunk])
                for lo in range(0, len(self), chunk)
            ]
            self._proximity = torch.cat(parts)
        return self._proximity

    def pre_velocity(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(v_pre [N, MAX_OBJ, 2], has_pre [N, MAX_OBJ] bool): each object's PRE-impulse velocity.

        Label-free: all experiments of a scene start from the same state, so an object's frame-0
        velocity in any experiment where it was NOT pushed is its pre-impulse velocity (they
        agree to 1e-5 px/s in the data). `has_pre` is False if it was pushed in every
        experiment. The pre-impulse state is treated as an observed scene state (the active
        loop sees it before acting), so all experiments of the scene may supply it.
        """
        if self._pre is None:
            ids = torch.round(self.action[..., 0]).long()  # [N, E]
            pushed = ids[..., None] == torch.arange(MAX_OBJ)  # [N, E, O]
            un = (~pushed).to(self.obs.dtype)
            n = un.sum(1)
            v = (self.obs[:, :, 0, :, 2:4] * un[..., None]).sum(1) / n.clamp(min=1.0)[..., None]
            self._pre = (v, (n > 0) & self.mask)
        return self._pre

    """Optional cache of `ContextEncoder.frame_features` [N, E, F, MAX_OBJ, FRAME_FEATURES]."""

    @classmethod
    def from_multi(cls, data: Mapping[str, Any], max_n: int | None = None) -> MultiTensors:
        n = len(data["obs"]) if max_n is None else min(max_n, len(data["obs"]))

        def t(key: str, dtype: Any) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(np.asarray(data[key][:n], dtype=dtype)))

        prov = {k: data[k] for k in ("split", "preset", "base_seed") if k in data}
        prov["n"] = n
        return cls(
            obs=t("obs", np.float32),
            action=t("action", np.float32),
            mask=t("mask", np.bool_),
            statics=t("statics", np.float32),
            static_mask=t("static_mask", np.bool_),
            provenance=prov,
        )

    def __len__(self) -> int:
        return int(self.obs.shape[0])

    @torch.no_grad()
    def cache_frame_features(self, encoder: ContextEncoder, chunk: int = 100) -> None:
        """Precompute the encoder's parameter-free per-frame features for every experiment.
        WHY: they are ~half the cost of an encoder pass and identical at every step, so caching
        them (~25 MB per 1000 scenes) doubles training throughput."""
        parts = []
        for lo in range(0, len(self), chunk):
            sl = slice(lo, min(len(self), lo + chunk))
            parts.append(
                encoder.frame_features(
                    self.obs[sl], self.statics[sl], self.mask[sl], self.static_mask[sl]
                )
            )
        self.frame_feats = torch.cat(parts)


@dataclass
class ContextBatch:
    """Context experiments of each sampled scene plus target windows (w per scene)."""

    ctx_obs: torch.Tensor  # [S, k_max, T, MAX_OBJ, 8]
    ctx_action: torch.Tensor  # [S, k_max, 3]
    ctx_mask: torch.Tensor  # [S, k_max] bool
    ctx_frame_feats: torch.Tensor | None  # cached per-frame features, if the data has them
    statics: torch.Tensor  # [S, MAX_STATIC, 5]
    static_mask: torch.Tensor
    mask: torch.Tensor  # [S, MAX_OBJ]
    windows: WindowBatch  # S * w rows, scene-major
    tgt_pre: torch.Tensor  # [S*w, MAX_OBJ, 8] target's frame 0 with pre-impulse velocities
    tgt_v0: torch.Tensor  # [S*w, MAX_OBJ, 2] target's observed (post-impulse) frame-0 velocity
    imp_valid: torch.Tensor  # [S*w] bool: the pushed object's pre-impulse velocity is known
    ctx_proximity: torch.Tensor | None = None  # [S, k_max, MAX_OBJ] `experiment_proximity`


def pre_impulse_frame(
    data: MultiTensors, rows: torch.Tensor, exps: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(pre-impulse frame [n, MAX_OBJ, 8], valid [n]) of experiments `exps` of scenes `rows`:
    frame 0 with every object's velocity replaced by its pre-impulse velocity. `valid` is False
    when the pushed object's pre-impulse velocity is unknown (or nothing was pushed)."""
    v_pre, has_pre = data.pre_velocity()
    f0 = data.obs[rows, exps, 0]
    vel = torch.where(has_pre[rows][..., None], v_pre[rows], f0[..., 2:4])
    pre = torch.cat([f0[..., :2], vel, f0[..., 4:]], dim=-1)
    obj = torch.round(data.action[rows, exps, 0]).long()
    ok = (obj >= 0) & has_pre[rows].gather(1, obj.clamp(min=0)[:, None])[:, 0]
    return pre, ok


def impulse_loss(
    model: LatentDynamics,
    pre: torch.Tensor,
    action: torch.Tensor,
    v0: torch.Tensor,
    z: torch.Tensor,
    mask: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Relative launch-velocity error of the pushed object, mean over `valid` rows.

    |dv_pred - dv_obs|^2 / (|dv_obs|^2 + 1) with dv = v0 - v_pre: scale-free, so a light object
    hit hard and a heavy one tapped weigh the same, and it is (1 - inv_mass_pred/inv_mass)^2 when
    the direction is right. Labels never enter: dv_obs is observed.
    """
    post = model.apply_impulse(pre, action, z, mask)
    obj = torch.round(action[:, 0]).long().clamp(min=0)
    pick = obj[:, None, None].expand(-1, 1, 2)
    dv_pred = (post[..., 2:4] - pre[..., 2:4]).gather(1, pick)[:, 0]
    dv_obs = (v0 - pre[..., 2:4]).gather(1, pick)[:, 0]
    err = (dv_pred - dv_obs).square().sum(-1) / (dv_obs.square().sum(-1) + 1.0)
    w = valid.to(err.dtype)
    return (err * w).sum() / w.sum().clamp(min=1.0)


LM_STRATA: tuple[tuple[str, int, int], ...] = (("c0", 0, 0), ("c1", 1, 1), ("c2p", 2, 10**6))
"""(tag, lo, hi) strata of the queried object's push count in its context, for logging."""


def logmass_terms(
    model: LatentDynamics,
    pre: torch.Tensor,
    action: torch.Tensor,
    v0: torch.Tensor,
    z: torch.Tensor,
    counts: torch.Tensor,
    valid: torch.Tensor,
    mean_offset: bool = True,
) -> dict[str, torch.Tensor]:
    """Per-row terms of the log-mass likelihood for the pushed object of each row [n]:

    `y` observed log inverse mass log((dv_obs . J) / |J|^2) with dv_obs = v0 - v_pre (label-free;
    = -log m to ~1e-5), `ell`/`lv` the head's mean of log inverse mass and log-variance, `nll`
    0.5 * (lv + (y - ell)^2 / exp(lv)) (Gaussian NLL without its constant), `ok` = valid and
    r > 1e-3 (log needs r > 0), `c` the queried object's push count in the context and `n_u` its
    count of unpushed context experiments (from `counts` [n, O, >= 3] = `logmass_inputs`, whose
    first 3 columns are `push_counts`).

    WHY in log space: along J, u = dv_obs . J/|J| = |J| exp(l) is lognormal when l ~ N(ell, s^2),
    so the Gaussian density of y is the exact likelihood of the observed velocity change up to a
    parameter-free Jacobian; no linearisation, and the skew at s ~ 0.4 is kept.
    """
    obj = torch.round(action[:, 0]).long().clamp(min=0)
    rows = torch.arange(len(obj))
    j = action_features(action, pre.dtype)[rows, obj, 1:3]  # [n, 2]
    dv = (v0 - pre[..., 2:4])[rows, obj]
    r = (dv * j).sum(-1) / j.square().sum(-1).clamp(min=1e-6)
    ok = valid.to(torch.bool) & (r > 1e-3)
    y = torch.log(r.clamp(min=1e-3))
    ell, lv = model.logmass_head(z, pre, counts, mean_offset=mean_offset)
    ell, lv = ell[rows, obj], lv[rows, obj]
    nll = 0.5 * (lv + (y - ell).square() * torch.exp(-lv))
    cnt = counts[rows, obj]
    return {
        "y": y,
        "ell": ell,
        "lv": lv,
        "nll": nll,
        "ok": ok,
        "c": torch.round(torch.expm1(cnt[:, 0])).long(),
        "n_u": torch.round(torch.expm1(cnt[:, 1])).long(),
    }


def logmass_nll(
    model: LatentDynamics,
    pre: torch.Tensor,
    action: torch.Tensor,
    v0: torch.Tensor,
    z: torch.Tensor,
    counts: torch.Tensor,
    valid: torch.Tensor,
    mean_offset: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """(mean Gaussian NLL over usable rows, per-row terms of `logmass_terms`).

    Shapes: pre [n, O, 8] (pre-impulse frame), action [n, 3], v0 [n, O, 2] (observed frame-0
    velocity), z [n, O, z_dim], counts [n, O, >= 3] (`logmass_inputs`), valid [n] bool. A plain
    Gaussian NLL, not beta-NLL: the mean it could starve is detached (only the small offset is
    trained here)."""
    t = logmass_terms(model, pre, action, v0, z, counts, valid, mean_offset)
    w = t["ok"].to(t["nll"].dtype)
    return (t["nll"] * w).sum() / w.sum().clamp(min=1.0), t


def logmass_strata(t: Mapping[str, torch.Tensor]) -> dict[str, float]:
    """Sums per stratum of c (see `LM_STRATA`): n, nll, predicted std, squared residual; plus the
    number of rows dropped by the r > 1e-3 mask (valid rows only). Sums, so steps and budgets
    pool exactly."""
    out: dict[str, float] = {}
    std = torch.exp(0.5 * t["lv"].detach())
    sq = (t["y"] - t["ell"].detach()).square()
    nll = t["nll"].detach()
    for tag, lo, hi in LM_STRATA:
        sel = t["ok"] & (t["c"] >= lo) & (t["c"] <= hi)
        out[f"n_{tag}"] = float(sel.sum())
        out[f"nll_{tag}"] = float(nll[sel].sum())
        out[f"std_{tag}"] = float(std[sel].sum())
        out[f"sq_{tag}"] = float(sq[sel].sum())
    return out


def strata_means(sums: Mapping[str, float], prefix: str = "lm_") -> dict[str, float]:
    """Per stratum: mean NLL, mean predicted std and residual RMS from `logmass_strata` sums."""
    out: dict[str, float] = {}
    nan = float("nan")
    for tag, _lo, _hi in LM_STRATA:
        n = sums.get(f"n_{tag}", 0.0)
        out[f"{prefix}nll_{tag}"] = sums[f"nll_{tag}"] / n if n else nan
        out[f"{prefix}std_{tag}"] = sums[f"std_{tag}"] / n if n else nan
        out[f"{prefix}rmse_{tag}"] = float(np.sqrt(sums[f"sq_{tag}"] / n)) if n else nan
    return out


def sample_context_batch(
    data: MultiTensors,
    gen: torch.Generator,
    n_scenes: int,
    k_max: int,
    windows_per_scene: int,
    history: int,
    k_roll: int,
    ablate: bool = False,
    with_proximity: bool = False,
) -> ContextBatch:
    """Random scenes, a random context of size k in {0..k_max} and DIFFERENT target experiments.
    `with_proximity` adds the context experiments' cached `MultiTensors.proximity` (the
    log-mass head's inputs need them)."""
    n_exp, t_len = int(data.obs.shape[1]), int(data.obs.shape[2])
    if k_max + windows_per_scene > n_exp:
        raise ValueError(f"k_max + windows_per_scene must be <= {n_exp} experiments")
    rows = torch.randint(len(data), (n_scenes,), generator=gen)
    perm = torch.rand(n_scenes, n_exp, generator=gen).argsort(dim=1)
    ctx_idx = perm[:, :k_max]
    k = torch.randint(k_max + 1, (n_scenes,), generator=gen)
    if ablate:
        k = torch.zeros_like(k)
    ctx_mask = torch.arange(k_max)[None, :] < k[:, None]
    tgt = perm[:, k_max : k_max + windows_per_scene]  # [S, w]
    w_rows = rows.repeat_interleave(windows_per_scene)
    tgt_obs = data.obs[w_rows, tgt.reshape(-1)]  # [S*w, T, O, 8]
    t = torch.randint(t_len - k_roll, (len(w_rows),), generator=gen)
    local = torch.arange(len(w_rows))
    fut = t[:, None] + torch.arange(1, k_roll + 1)[None, :]
    windows = WindowBatch(
        history=history_windows(tgt_obs, local, t, history),
        future=tgt_obs[local[:, None], fut][..., :STATE_DIM],
        statics=data.statics[w_rows],
        static_mask=data.static_mask[w_rows],
        action=data.action[w_rows, tgt.reshape(-1)],
        mask=data.mask[w_rows],
    )
    cached = data.frame_feats is not None
    ctx_obs = data.obs[:, :, :1] if cached else data.obs  # only frame 0 is read with a cache
    tgt_pre, imp_valid = pre_impulse_frame(data, w_rows, tgt.reshape(-1))
    proximity = data.proximity()[rows[:, None], ctx_idx] if with_proximity else None
    return ContextBatch(
        ctx_obs=ctx_obs[rows[:, None], ctx_idx],
        ctx_action=data.action[rows[:, None], ctx_idx],
        ctx_mask=ctx_mask,
        ctx_frame_feats=data.frame_feats[rows[:, None], ctx_idx] if cached else None,
        statics=data.statics[rows],
        static_mask=data.static_mask[rows],
        mask=data.mask[rows],
        windows=windows,
        tgt_pre=tgt_pre,
        tgt_v0=tgt_obs[:, 0, :, 2:4],
        imp_valid=imp_valid,
        ctx_proximity=proximity,
    )


@torch.no_grad()
def infer_z_budget(
    model: LatentDynamics, data: MultiTensors, budget: int, batch_scenes: int = 128
) -> torch.Tensor:
    """z [N, MAX_OBJ, z_dim] of every scene from its FIRST `budget` experiments (the stored
    random actions, in order: the "random strategy"); budget 0 gives the prior."""
    model.eval()
    out = []
    for lo in range(0, len(data), batch_scenes):
        sl = slice(lo, min(len(data), lo + batch_scenes))
        if budget == 0:
            out.append(model.prior_z(data.mask[sl]))
            continue
        ff = None if data.frame_feats is None else data.frame_feats[sl, :budget]
        out.append(
            model.infer_z(
                data.obs[sl, :budget, :1] if ff is not None else data.obs[sl, :budget],
                data.action[sl, :budget],
                data.statics[sl],
                data.mask[sl],
                data.static_mask[sl],
                None,
                ff,
            )
        )
    return torch.cat(out)


@torch.no_grad()
def heldout_rollout_errors(
    model: nn.Module,
    data: MultiTensors,
    z: torch.Tensor | None,
    targets: tuple[int, ...] = HELD_OUT,
    horizon: int = 50,
    batch_scenes: int = 64,
    from_pre: bool = False,
) -> np.ndarray:
    """Position errors [N, len(targets), horizon, MAX_OBJ] (px, NaN on padded slots) of rollouts
    from frame 0 of each target experiment. `z` [N, MAX_OBJ, z_dim] is held fixed per scene;
    `z=None` calls the model without z (a plain graph model, or a LatentDynamics' prior).

    `from_pre=True` is the active loop's protocol: start from the PRE-impulse frame and let the
    model apply the impulse itself (`LatentDynamics.predict_experiment`; needs the impulse head
    and a z). Rows whose pushed object has no known pre-impulse velocity are NaN."""
    model.eval()
    history = int(model.features.history)  # type: ignore[union-attr]
    w = len(targets)
    tgt = torch.tensor(targets)
    out = []
    for lo in range(0, len(data), batch_scenes):
        hi = min(len(data), lo + batch_scenes)
        s = hi - lo
        obs = data.obs[lo:hi][:, tgt].reshape(s * w, *data.obs.shape[2:])
        rep = torch.arange(lo, hi).repeat_interleave(w)
        start = torch.zeros(s * w, dtype=torch.long)  # rollouts from frame 0
        hist = history_windows(obs, torch.arange(s * w), start, history)
        zz = None if z is None else z[lo:hi].repeat_interleave(w, dim=0)
        act = data.action[lo:hi][:, tgt].reshape(s * w, 3)
        keep = data.mask[rep][:, None, :]
        if from_pre:
            if zz is None:
                raise ValueError("from_pre needs z")
            pre, ok = pre_impulse_frame(data, rep, tgt.repeat(s))
            _post, pred = model.predict_experiment(  # type: ignore[operator]
                pre, data.statics[rep], act, horizon, data.mask[rep], data.static_mask[rep], zz
            )
            keep = keep & ok[:, None, None]
        else:
            pred = rollout_states(
                model,
                hist,
                data.statics[rep],
                act,
                horizon,
                data.mask[rep],
                data.static_mask[rep],
                zz,
            )
        err = torch.linalg.vector_norm(pred[..., :2] - obs[:, 1 : horizon + 1, :, :2], dim=-1)
        err = torch.where(keep, err, float("nan"))
        out.append(err.reshape(s, w, horizon, -1).double().numpy())
    return np.concatenate(out)


def validate_context(
    model: LatentDynamics, val: MultiTensors, budget: int, horizon: int = 50
) -> dict[str, float]:
    """Held-out rollout metrics on `val` with the first `budget` experiments as context."""
    z = infer_z_budget(model, val, budget)
    err = heldout_rollout_errors(model, val, z, horizon=horizon)
    per_step = np.nanmean(err, axis=(0, 1, 3))
    out = {
        "roll@1": float(per_step[0]),
        "roll@10": float(per_step[min(10, horizon) - 1]),
        f"roll@{horizon}": float(per_step[-1]),
        "roll_mean": float(per_step.mean()),
    }
    if getattr(model, "impulse_head", False):
        out["launch_rel"] = float(np.nanmedian(launch_errors(model, val, z)["rel"]))
    return out


@torch.no_grad()
def launch_errors(
    model: LatentDynamics, data: MultiTensors, z: torch.Tensor, targets: tuple[int, ...] = HELD_OUT
) -> dict[str, np.ndarray]:
    """Launch-velocity errors of the pushed object on target experiments, flattened over
    (scene, target): `abs` |v0_pred - v0| (px/s), `rel` that divided by |v0 - v_pre| (NaN where
    the pre-impulse velocity is unknown), `obj` the pushed slot and `scene` the scene index."""
    n, w = len(data), len(targets)
    rows = torch.arange(n).repeat_interleave(w)
    exps = torch.tensor(targets).repeat(n)
    pre, ok = pre_impulse_frame(data, rows, exps)
    post = model.apply_impulse(pre, data.action[rows, exps], z[rows], data.mask[rows])
    obj = torch.round(data.action[rows, exps, 0]).long().clamp(min=0)
    pick = obj[:, None, None].expand(-1, 1, 2)
    v_pred = post[..., 2:4].gather(1, pick)[:, 0]
    v_obs = data.obs[rows, exps, 0, :, 2:4].gather(1, pick)[:, 0]
    v_pre = pre[..., 2:4].gather(1, pick)[:, 0]
    err = torch.linalg.vector_norm(v_pred - v_obs, dim=-1).double()
    rel = err / torch.linalg.vector_norm(v_obs - v_pre, dim=-1).double().clamp(min=1e-6)
    nan = torch.tensor(float("nan"), dtype=torch.float64)
    return {
        "abs": torch.where(ok, err, nan).numpy(),
        "rel": torch.where(ok, rel, nan).numpy(),
        "obj": obj.numpy(),
        "scene": rows.numpy(),
    }


@torch.no_grad()
def logmass_queries(
    model: LatentDynamics,
    data: MultiTensors,
    budget: int,
    targets: tuple[int, ...] = HELD_OUT,
    z: torch.Tensor | None = None,
    mean_offset: bool = True,
) -> dict[str, np.ndarray]:
    """`logmass_terms` for the pushed object of every target experiment of every scene, with
    the first `budget` stored experiments as context (z from `infer_z_budget` unless given),
    flattened over (scene, target); adds `scene` and `obj`. Label-free."""
    model.eval()
    if z is None:
        z = infer_z_budget(model, data, budget)
    n, w = len(data), len(targets)
    rows = torch.arange(n).repeat_interleave(w)
    exps = torch.tensor(targets).repeat(n)
    pre, ok = pre_impulse_frame(data, rows, exps)
    counts = logmass_inputs(
        data.obs[:, :budget, :1],
        data.action[:, :budget],
        data.mask,
        proximity=data.proximity()[:, :budget],
    )
    act = data.action[rows, exps]
    t = logmass_terms(
        model, pre, act, data.obs[rows, exps, 0, :, 2:4], z[rows], counts[rows], ok, mean_offset
    )
    out = {k: v.double().numpy() if v.is_floating_point() else v.numpy() for k, v in t.items()}
    out["scene"] = rows.numpy()
    out["obj"] = torch.round(act[:, 0]).long().clamp(min=0).numpy()
    return out


LM_VAL_BUDGETS: tuple[int, ...] = (0, 1, 2, 3, 5, 10)
"""Context budgets pooled by `validate_logmass` (the acceptance check's budgets)."""


def validate_logmass(
    model: LatentDynamics,
    val: MultiTensors,
    budgets: tuple[int, ...] = LM_VAL_BUDGETS,
    mean_offset: bool = True,
) -> dict[str, float]:
    """Held-out log-mass likelihood on `val`, pooled over context budgets: `lm_nll` (mean over
    usable rows, the stage-4 model-selection number) and, per push-count stratum, mean NLL,
    mean predicted std and residual RMS (calibrated: std ~ RMS); `lm_drop` = unusable rows
    (no pre-impulse reference, or r <= 1e-3)."""
    sums: dict[str, float] = {}
    nll, n, drop = 0.0, 0.0, 0.0
    for b in budgets:
        t = logmass_queries(model, val, b, mean_offset=mean_offset)
        ok = t["ok"]
        nll += float(t["nll"][ok].sum())
        n += float(ok.sum())
        drop += float((~ok).sum())
        for k, v in logmass_strata({k: torch.as_tensor(v) for k, v in t.items()}).items():
            sums[k] = sums.get(k, 0.0) + v
    out = {"lm_nll": nll / n if n else float("nan"), "lm_drop": drop}
    out.update(strata_means(sums))
    return out


LogFn = Callable[[dict[str, Any]], None]


def train_context(
    model: LatentDynamics,
    train_data: MultiTensors,
    val_data: MultiTensors | None,
    cfg: TrainConfig,
    ccfg: ContextConfig,
    out_dir: str | Path | None,
    *,
    name: str = "ctx",
    full_config: Mapping[str, Any] | None = None,
    log_fn: LogFn | None = None,
) -> dict[str, Any]:
    """Train `model` in place (normaliser statistics must already be set, e.g. by the warm
    start); returns {"losses", "best", "steps", "train_seconds"}. Writes `best.pt`, `last.pt`
    and `metrics.jsonl` to `out_dir` if given. Seed globals before constructing the model."""
    if cfg.batch_size % ccfg.windows_per_scene:
        raise ValueError("batch_size must be a multiple of context.windows_per_scene")
    torch.set_num_threads(max(1, cfg.num_threads))
    n_scenes = cfg.batch_size // ccfg.windows_per_scene
    history = int(model.features.history)
    delta_std = model.normalizer.delta_std.detach().clone()
    gen = torch.Generator().manual_seed(cfg.seed)
    var_on = ccfg.var_only or ccfg.var_weight > 0.0
    if var_on and not getattr(model, "logmass_var_head", False):
        raise ValueError("context.var_only / var_weight need model.logmass_var_head: true")
    if ccfg.var_only and ccfg.var_weight <= 0.0:
        raise ValueError("context.var_only needs context.var_weight > 0")
    if var_on and not ccfg.var_mean_offset:
        # The offset output's weights get zero gradient below, so they stay exactly 0 and the
        # saved head's mean is the point head's at inference too.
        with torch.no_grad():
            model.logmass_var_net[2].weight[0].zero_()
            model.logmass_var_net[2].bias[0].zero_()
    if ccfg.var_only:
        # Stage 4: everything but the variance head is frozen, so z, the mass head and the
        # dynamics (and every old strategy's numbers) are bit-identical to the warm start.
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("logmass_var_net."))
        groups = [{"params": list(model.logmass_var_net.parameters()), "lr": ccfg.encoder_lr}]
    else:
        groups = [
            {"params": model.encoder.parameters(), "lr": ccfg.encoder_lr},
            {"params": model.dynamics.parameters(), "lr": cfg.lr},
            # Everything else (the impulse and variance heads) is new, like the encoder.
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if not n.startswith(("encoder.", "dynamics."))
                ],
                "lr": ccfg.encoder_lr,
            },
        ]
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    lr_group = 0 if ccfg.var_only else 1
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, cfg))
    out = Path(out_dir) if out_dir is not None else None
    metrics_file = None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        metrics_file = (out / "metrics.jsonl").open("w", encoding="utf-8")
    provenance = {
        "train": train_data.provenance,
        "val": val_data.provenance if val_data is not None else None,
    }
    config = (
        dict(full_config)
        if full_config is not None
        else {
            "train": asdict(cfg),
            "context": asdict(ccfg),
        }
    )
    val_budget = 0 if ccfg.ablate_context else ccfg.val_budget

    def emit(rec: dict[str, Any]) -> None:
        if metrics_file is not None:
            metrics_file.write(json.dumps(rec) + "\n")
            metrics_file.flush()
        if log_fn is not None:
            log_fn(rec)

    losses: list[float] = []
    imp_losses: list[float] = []
    lm_sums: dict[str, float] = {}
    sel_key = "lm_nll" if ccfg.var_only else "roll_mean"
    best: dict[str, Any] = {sel_key: float("inf"), "step": -1}
    last_val: dict[str, float] = {}
    t0 = time.perf_counter()
    last_log, samples = t0, 0

    def run_val(step: int) -> None:
        if val_data is None:
            return
        if ccfg.var_only:
            v = validate_logmass(model, val_data, mean_offset=ccfg.var_mean_offset)
        else:
            v = validate_context(model, val_data, val_budget, cfg.val_horizon)
            if not ccfg.ablate_context:
                v["prior_roll_mean"] = validate_context(model, val_data, 0, cfg.val_horizon)[
                    "roll_mean"
                ]
            if var_on:
                v.update(validate_logmass(model, val_data, mean_offset=ccfg.var_mean_offset))
        model.train()
        last_val.clear()
        last_val.update(v)
        emit({"kind": "val", "step": step, "elapsed_s": time.perf_counter() - t0, **v})
        if v[sel_key] < best[sel_key]:
            best.update(v, step=step)
            if out is not None:
                save_checkpoint(
                    out / "best.pt",
                    model,
                    name=name,
                    config=config,
                    provenance=provenance,
                    step=step,
                    val=v,
                )

    model.train()
    try:
        if cfg.eval_every > 0:
            run_val(0)
        for step in range(cfg.max_steps):
            k_roll = curriculum_k(step, cfg)
            cb = sample_context_batch(
                train_data,
                gen,
                n_scenes,
                ccfg.k_max,
                ccfg.windows_per_scene,
                history,
                k_roll,
                ccfg.ablate_context,
                with_proximity=var_on,
            )
            wb = cb.windows
            wb.history = add_state_noise(wb.history, wb.mask, cfg.noise_pos, cfg.noise_vel, gen)
            with torch.set_grad_enabled(not ccfg.var_only):
                z = model.infer_z(
                    cb.ctx_obs,
                    cb.ctx_action,
                    cb.statics,
                    cb.mask,
                    cb.static_mask,
                    cb.ctx_mask,
                    cb.ctx_frame_feats,
                )
            z = z.repeat_interleave(ccfg.windows_per_scene, dim=0)
            if ccfg.var_only:
                loss = torch.zeros(())
            else:
                loss = multistep_loss(model.dynamics, wb, delta_std, k_roll, model.latent(z))
            if ccfg.impulse_weight > 0.0 and not ccfg.var_only:
                l_imp = impulse_loss(
                    model, cb.tgt_pre, wb.action, cb.tgt_v0, z, wb.mask, cb.imp_valid
                )
                imp_losses.append(float(l_imp.detach()))
                loss = loss + ccfg.impulse_weight * l_imp
            if var_on:
                # Input features, not labels: how often and how well each object was measured
                # in the context (push counts + measurement quality, `logmass_inputs`).
                counts = logmass_inputs(
                    cb.ctx_obs[:, :, :1], cb.ctx_action, cb.mask, cb.ctx_mask, cb.ctx_proximity
                )
                counts = counts.repeat_interleave(ccfg.windows_per_scene, dim=0)
                l_var, terms = logmass_nll(
                    model,
                    cb.tgt_pre,
                    wb.action,
                    cb.tgt_v0,
                    z,
                    counts,
                    cb.imp_valid,
                    ccfg.var_mean_offset,
                )
                for key, val in logmass_strata(terms).items():
                    lm_sums[key] = lm_sums.get(key, 0.0) + val
                drop = float((cb.imp_valid & ~terms["ok"]).sum())
                lm_sums["drop"] = lm_sums.get("drop", 0.0) + drop
                loss = loss + ccfg.var_weight * l_var
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
            )
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
            samples += cfg.batch_size
            if cfg.log_every > 0 and (step + 1) % cfg.log_every == 0:
                now = time.perf_counter()
                rec: dict[str, Any] = {
                    "kind": "train",
                    "step": step + 1,
                    "loss": float(np.mean(losses[-cfg.log_every :])),
                    "imp_loss": float(np.mean(imp_losses[-cfg.log_every :])) if imp_losses else 0.0,
                    "k": k_roll,
                    "lr": sched.get_last_lr()[lr_group],
                    "grad_norm": float(gnorm),
                    "samples_per_s": samples / (now - last_log),
                    "elapsed_s": now - t0,
                }
                if lm_sums:
                    rec.update(strata_means(lm_sums, prefix="tr_lm_"))
                    rec["tr_lm_drop"] = lm_sums.get("drop", 0.0)
                    lm_sums.clear()
                emit(rec)
                samples, last_log = 0, now
            if cfg.eval_every > 0 and (step + 1) % cfg.eval_every == 0:
                run_val(step + 1)
            if cfg.max_minutes is not None and time.perf_counter() - t0 > 60 * cfg.max_minutes:
                break
        n_steps = len(losses)
        if cfg.eval_every <= 0 or n_steps % cfg.eval_every:
            run_val(n_steps)
        if out is not None:
            save_checkpoint(
                out / "last.pt",
                model,
                name=name,
                config=config,
                provenance=provenance,
                step=n_steps,
                val=last_val,
            )
    finally:
        if metrics_file is not None:
            metrics_file.close()
    return {
        "losses": losses,
        "best": best,
        "steps": len(losses),
        "train_seconds": time.perf_counter() - t0,
    }
