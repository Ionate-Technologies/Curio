"""Model-agnostic training loop for Curio dynamics models.

Any `nn.Module` that honours the contract of `curio.models.base` and exposes the small
`TrainableModel` surface below (feature config, normaliser, hparams) trains here unchanged: the
MLP now, the graph model next. Everything a fair comparison depends on lives here once:
window sampling, normalisation fitted on train, input-noise injection, the multi-step loss,
the optimiser and schedule, validation and the checkpoint format.

Training recipe (all knobs in `TrainConfig`):

1. Data: the train split is preloaded as tensors (`TrajectoryTensors`, label entries dropped
   on load). Each step samples `batch_size` (trajectory, frame t) pairs uniformly with a seeded
   `torch.Generator`, so every frame of every trajectory is a possible window start and the data
   order is a pure function of the seed. Inputs are frames t-H+1..t (frames before 0 repeat
   frame 0, as in eval); targets are the true states at t+1..t+K.
2. Noise (the GNS trick): independent Gaussian noise with std `noise_pos` px on (x, y) and
   `noise_vel` px/s on (vx, vy) is added to every history frame of every REAL object (padded
   slots stay exactly 0). Targets are NOT noised: the loss asks the model to land on the true
   next state from the noisy one, i.e. the one-step delta target is
   `true_next - noisy_last` (`corrected_delta_target`). Position and velocity are corrected in
   the same way, so the model learns to pull a perturbed state back onto the data manifold
   (e.g. out of a floor it sank into) rather than to propagate the perturbation, which is the
   error a rollout feeds back to it. With zero noise this is the plain delta target.
3. Multi-step loss: the model is unrolled K steps on its own predictions through
   `curio.models.base.rollout_states` (angle/w frozen, exactly as in eval) and the loss is the
   mean over the K steps of the masked mean squared STATE error divided by the per-channel
   delta std. For K = 1 that is precisely the normalised-delta MSE with the corrected target
   (the delta mean cancels in a difference). K can ramp linearly from 1 to `rollout_k` over
   `curriculum_steps` steps. Gradients flow through the whole unroll (backprop through time).
4. AdamW, linear warmup then cosine decay to `min_lr_ratio * lr`, gradient-norm clipping.
5. Validation every `eval_every` steps on the first `val_n` val trajectories: one-step
   position/velocity MAE (starts 0, 10, ..., 90, as in the eval protocol) and rollout position
   error from starts 0/25/49 up to `val_horizon` steps. The checkpoint with the lowest mean
   rollout error over steps 1..val_horizon is saved as `best.pt` (rollouts are what the model
   is for; a model can win on one-step error and still blow up).

Checkpoint format (`save_checkpoint` / `load_checkpoint`), a plain dict loadable with
`torch.load(weights_only=True)`:

    format         "curio-checkpoint-v1"
    name           row name in eval tables (e.g. "mlp")
    model_class    dotted path, must live under `curio.models.`
    model_kwargs   `model.hparams()`: rebuilds the module
    state_dict     weights AND normaliser buffers
    normalizer     {"obj"|"static"|"delta": Normalizer.to_dict()} (readable copy of the buffers)
    config         the full YAML config the run used (after CLI overrides)
    provenance     {"train": {...}, "val": {...}}: data dir, split, preset, n, base_seed
    step, val      training step and validation metrics of this checkpoint
"""

from __future__ import annotations

import importlib
import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import nn

from curio.models.base import STATE_DIM, rollout_states
from curio.train.features import (
    FeatureConfig,
    FeatureNormalizer,
    fit_feature_stats,
    history_windows,
)

CHECKPOINT_FORMAT: str = "curio-checkpoint-v1"
INPUT_KEYS: tuple[str, ...] = ("obs", "mask", "statics", "static_mask", "action")
"""The only dataset entries a model is ever trained on. `hidden`, `contacts` and the seed/preset
labels are dropped when a split is turned into tensors."""
VAL_ONE_STEP_STARTS: tuple[int, ...] = tuple(range(0, 100, 10))
VAL_ROLLOUT_STARTS: tuple[int, ...] = (0, 25, 49)
MODEL_REGISTRY: dict[str, str] = {
    "mlp": "curio.models.mlp.MLPDynamics",
    "graph": "curio.models.graph_dynamics.GraphDynamics",
}
"""Short names usable as `model.class` in a config; any `curio.models.*` dotted path also works."""


class TrainableModel(Protocol):
    """What the trainer needs beyond the forward contract.

    `features` says which inputs (history length, angle, action) the model reads; `normalizer`
    receives the statistics fitted on train; `hparams()` returns constructor kwargs so a
    checkpoint can rebuild the module.
    """

    features: FeatureConfig
    normalizer: FeatureNormalizer

    def hparams(self) -> dict[str, Any]: ...


@dataclass
class TrainConfig:
    """Optimisation and data-sampling settings (the `train:` section of a config)."""

    batch_size: int = 256
    lr: float = 1e-3
    min_lr_ratio: float = 0.01
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    max_steps: int = 20_000
    max_minutes: float | None = None
    """Wall-clock cap; stops early (after a final validation) when exceeded."""
    grad_clip: float = 1.0
    noise_pos: float = 0.0
    """Input noise std on x, y in px."""
    noise_vel: float = 0.0
    """Input noise std on vx, vy in px/s."""
    rollout_k: int = 1
    """K: steps unrolled through the model's own predictions in the loss."""
    curriculum_steps: int = 0
    """Steps over which K ramps linearly from 1 to rollout_k (0: K from the start)."""
    eval_every: int = 1000
    log_every: int = 100
    val_n: int = 1000
    val_horizon: int = 50
    seed: int = 0
    num_threads: int = 8
    stats_rows: int = 4000
    """Train trajectories used to fit normalisation statistics."""

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown train config keys {unknown}; known: {sorted(known)}")
        return cls(**dict(d))

    def __post_init__(self) -> None:
        if self.rollout_k < 1 or self.batch_size < 1 or self.max_steps < 0:
            raise ValueError("rollout_k and batch_size must be >= 1, max_steps >= 0")
        if self.val_horizon < 1 or self.val_horizon + max(VAL_ROLLOUT_STARTS) > 99:
            raise ValueError("val_horizon must be in [1, 50] for T = 100 frames")


@dataclass
class TrajectoryTensors:
    """A split preloaded as CPU tensors (inputs only; labels are never copied in)."""

    obs: torch.Tensor  # [N, T, MAX_OBJ, 8] float32
    mask: torch.Tensor  # [N, MAX_OBJ] bool
    statics: torch.Tensor  # [N, MAX_STATIC, 5] float32
    static_mask: torch.Tensor  # [N, MAX_STATIC] bool
    action: torch.Tensor  # [N, 3] float32
    provenance: dict[str, Any]

    @classmethod
    def from_split(cls, data: Mapping[str, Any], max_n: int | None = None) -> TrajectoryTensors:
        """From `curio.data.reader.load_split` output; only `INPUT_KEYS` are read."""
        n = len(data["obs"]) if max_n is None else min(max_n, len(data["obs"]))

        def t(key: str, dtype: Any) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(np.asarray(data[key][:n], dtype=dtype)))

        prov = {k: data[k] for k in ("split", "preset", "base_seed") if k in data}
        prov["n"] = n
        return cls(
            obs=t("obs", np.float32),
            mask=t("mask", np.bool_),
            statics=t("statics", np.float32),
            static_mask=t("static_mask", np.bool_),
            action=t("action", np.float32),
            provenance=prov,
        )

    def __len__(self) -> int:
        return int(self.obs.shape[0])

    @property
    def t_len(self) -> int:
        return int(self.obs.shape[1])


@dataclass
class WindowBatch:
    """One training batch: input history, true future states and the static context."""

    history: torch.Tensor  # [B, H, MAX_OBJ, 8]
    future: torch.Tensor  # [B, K, MAX_OBJ, 4] true states at t+1..t+K
    statics: torch.Tensor
    static_mask: torch.Tensor
    action: torch.Tensor
    mask: torch.Tensor


def sample_windows(
    data: TrajectoryTensors, gen: torch.Generator, batch_size: int, history: int, k: int
) -> WindowBatch:
    """Uniformly random (trajectory, t) windows with t in [0, T-1-k]."""
    rows = torch.randint(len(data), (batch_size,), generator=gen)
    t = torch.randint(data.t_len - k, (batch_size,), generator=gen)
    return windows_at(data, rows, t, history, k)


def windows_at(
    data: TrajectoryTensors, rows: torch.Tensor, t: torch.Tensor, history: int, k: int
) -> WindowBatch:
    """Windows ending at frame t[i] of trajectory rows[i], with k future frames."""
    fut_idx = t[:, None] + torch.arange(1, k + 1)[None, :]
    return WindowBatch(
        history=history_windows(data.obs, rows, t, history),
        future=data.obs[rows[:, None], fut_idx][..., :STATE_DIM],
        statics=data.statics[rows],
        static_mask=data.static_mask[rows],
        action=data.action[rows],
        mask=data.mask[rows],
    )


def add_state_noise(
    history: torch.Tensor,
    mask: torch.Tensor,
    noise_pos: float,
    noise_vel: float,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Copy of `history` with Gaussian noise on x, y (std noise_pos) and vx, vy (noise_vel) of
    real objects in every frame; other columns and padded slots are untouched."""
    if noise_pos == 0.0 and noise_vel == 0.0:
        return history
    std = torch.tensor([noise_pos, noise_pos, noise_vel, noise_vel], dtype=history.dtype)
    eps = torch.randn(history[..., :STATE_DIM].shape, generator=gen, dtype=history.dtype) * std
    eps = eps * mask[:, None, :, None].to(history.dtype)
    out = history.clone()
    out[..., :STATE_DIM] += eps
    return out


def corrected_delta_target(noisy_history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
    """One-step delta target [B, MAX_OBJ, 4] that takes the NOISY last frame to the TRUE next
    state: `true_next - noisy_last`. With zero noise it is the plain delta."""
    return future[:, 0] - noisy_history[:, -1, :, :STATE_DIM]


def multistep_loss(
    model: nn.Module,
    batch: WindowBatch,
    delta_std: torch.Tensor,
    k: int,
    z: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean over k unrolled steps of the masked, delta-std-normalised squared state error.

    Padded slots never contribute (they are excluded from the mean and the model's output is
    zero there anyway). For k = 1 this equals the normalised-delta MSE against
    `corrected_delta_target`. `z` [B, MAX_OBJ, z_dim] is forwarded to every rollout step for
    latent-conditioned models (Milestone 4: a context encoder computes it per batch row, and
    its gradient flows back through this loss).
    """
    pred = rollout_states(
        model, batch.history, batch.statics, batch.action, k, batch.mask, batch.static_mask, z
    )
    err = (pred - batch.future[:, :k]) / delta_std
    m = batch.mask[:, None, :, None].to(err.dtype).expand_as(err)
    return (err.square() * m).sum() / m.sum().clamp(min=1.0)


def curriculum_k(step: int, cfg: TrainConfig) -> int:
    """Unroll length at `step`: linear ramp 1 -> rollout_k over curriculum_steps."""
    if cfg.curriculum_steps <= 0 or cfg.rollout_k == 1:
        return cfg.rollout_k
    frac = min(1.0, step / cfg.curriculum_steps)
    return 1 + int(math.floor((cfg.rollout_k - 1) * frac + 1e-9))


def lr_factor(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to `min_lr_ratio`."""
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return (step + 1) / cfg.warmup_steps
    span = max(1, cfg.max_steps - cfg.warmup_steps)
    prog = min(1.0, (step - cfg.warmup_steps) / span)
    return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def validate(
    model: nn.Module, val: TrajectoryTensors, history: int, horizon: int, batch_size: int = 1024
) -> dict[str, float]:
    """Val metrics in physical units: one-step `pos_mae`/`vel_mae`, `roll@10`, `roll@<horizon>`
    and `roll_mean` (mean position error over steps 1..horizon from starts 0/25/49)."""
    was_training = model.training
    model.eval()
    n = len(val)
    abs_pos = abs_vel = 0.0
    n_one = 0.0
    roll_sum = torch.zeros(horizon, dtype=torch.float64)
    n_roll = 0.0
    for lo in range(0, n, batch_size):
        rows = torch.arange(lo, min(n, lo + batch_size))
        for s in VAL_ONE_STEP_STARTS:
            w = windows_at(val, rows, torch.full_like(rows, s), history, 1)
            pred = rollout_states(model, w.history, w.statics, w.action, 1, w.mask, w.static_mask)
            err = (pred[:, 0] - w.future[:, 0]).abs().double()
            m = w.mask.double()
            abs_pos += float((err[..., :2].sum(-1) * m).sum())
            abs_vel += float((err[..., 2:].sum(-1) * m).sum())
            n_one += 2.0 * float(m.sum())
        for s in VAL_ROLLOUT_STARTS:
            w = windows_at(val, rows, torch.full_like(rows, s), history, horizon)
            pred = rollout_states(
                model, w.history, w.statics, w.action, horizon, w.mask, w.static_mask
            )
            dist = torch.linalg.vector_norm(pred[..., :2] - w.future[..., :2], dim=-1).double()
            m = w.mask[:, None, :].double()
            roll_sum += (dist * m).sum(dim=(0, 2))
            n_roll += float(w.mask.sum())
    model.train(was_training)
    roll = roll_sum / max(n_roll, 1.0)
    return {
        "pos_mae": abs_pos / max(n_one, 1.0),
        "vel_mae": abs_vel / max(n_one, 1.0),
        "roll@1": float(roll[0]),
        "roll@10": float(roll[min(10, horizon) - 1]),
        f"roll@{horizon}": float(roll[-1]),
        "roll_mean": float(roll.mean()),
    }


def resolve_model_class(name: str) -> type[nn.Module]:
    """Model class from a registry short name or a dotted path under `curio.models.` (the
    prefix check keeps a checkpoint from making us import arbitrary code)."""
    path = MODEL_REGISTRY.get(name, name)
    if not path.startswith("curio.models."):
        raise ValueError(
            f"model class {name!r} must be one of {sorted(MODEL_REGISTRY)} or live "
            "under curio.models."
        )
    module, _, cls_name = path.rpartition(".")
    cls = getattr(importlib.import_module(module), cls_name)
    if not (isinstance(cls, type) and issubclass(cls, nn.Module)):
        raise TypeError(f"{path} is not an nn.Module class")
    return cls


def build_model(model_cfg: Mapping[str, Any]) -> nn.Module:
    """Construct a model from the `model:` config section (`class` + constructor kwargs)."""
    cfg = dict(model_cfg)
    cls = resolve_model_class(str(cfg.pop("class", "mlp")))
    return cls(**cfg)


def _class_path(model: nn.Module) -> str:
    return f"{type(model).__module__}.{type(model).__qualname__}"


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    name: str,
    config: Mapping[str, Any],
    provenance: Mapping[str, Any],
    step: int,
    val: Mapping[str, float],
) -> None:
    """Write the checkpoint dict described in the module docstring (temp file + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    norm = getattr(model, "normalizer", None)
    ckpt = {
        "format": CHECKPOINT_FORMAT,
        "name": name,
        "model_class": _class_path(model),
        "model_kwargs": dict(model.hparams()),  # type: ignore[operator]
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "normalizer": (
            {k: v.to_dict() for k, v in norm.stats().items()} if norm is not None else {}
        ),
        "config": json.loads(json.dumps(dict(config))),
        "provenance": json.loads(json.dumps(dict(provenance), default=str)),
        "step": int(step),
        "val": {k: float(v) for k, v in val.items()},
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict[str, Any]]:
    """(model in eval mode, checkpoint dict). Loads with `weights_only=True`: a checkpoint is
    plain data and can never execute code on load."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not a {CHECKPOINT_FORMAT} checkpoint")
    cls = resolve_model_class(ckpt["model_class"])
    model = cls(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


LogFn = Callable[[dict[str, Any]], None]


def train(
    model: nn.Module,
    train_data: TrajectoryTensors,
    val_data: TrajectoryTensors | None,
    cfg: TrainConfig,
    out_dir: str | Path | None,
    *,
    name: str = "model",
    full_config: Mapping[str, Any] | None = None,
    log_fn: LogFn | None = None,
) -> dict[str, Any]:
    """Train `model` in place; returns {"losses": [...], "best": {...}, "steps": n, ...}.

    `model` must satisfy `TrainableModel`. Normalisation statistics are fitted on `train_data`
    and written into `model.normalizer` before the first step. With `out_dir`, `best.pt`
    (lowest val `roll_mean`), `last.pt` and `metrics.jsonl` are written there. Seed the global
    RNGs (`curio.utils.seeding.seed_everything`) BEFORE constructing the model so the initial
    weights are reproducible; the data order and noise come from a generator seeded here.
    """
    feats: FeatureConfig = model.features  # type: ignore[assignment]
    torch.set_num_threads(max(1, cfg.num_threads))
    stats = fit_feature_stats(
        train_data.obs.numpy(),
        train_data.mask.numpy(),
        train_data.statics.numpy(),
        train_data.static_mask.numpy(),
        train_data.action.numpy(),
        feats,
        max_rows=cfg.stats_rows,
        seed=cfg.seed,
    )
    model.normalizer.set_stats(stats)  # type: ignore[union-attr, operator]
    delta_std = model.normalizer.delta_std.detach().clone()  # type: ignore[union-attr]

    gen = torch.Generator().manual_seed(cfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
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
    config = dict(full_config) if full_config is not None else {"train": asdict(cfg)}

    def emit(rec: dict[str, Any]) -> None:
        if metrics_file is not None:
            metrics_file.write(json.dumps(rec) + "\n")
            metrics_file.flush()
        if log_fn is not None:
            log_fn(rec)

    losses: list[float] = []
    best: dict[str, Any] = {"roll_mean": float("inf"), "step": -1}
    t0 = time.perf_counter()
    last_log = t0
    samples = 0
    step = 0
    model.train()

    last_val: dict[str, float] = {}

    def run_val(step: int) -> dict[str, float]:
        if val_data is None:
            return {}
        v = validate(model, val_data, feats.history, cfg.val_horizon)
        last_val.clear()
        last_val.update(v)
        rec = {"kind": "val", "step": step, "elapsed_s": time.perf_counter() - t0, **v}
        emit(rec)
        if out is not None and v["roll_mean"] < best["roll_mean"]:
            best.update(v, step=step)
            save_checkpoint(
                out / "best.pt",
                model,
                name=name,
                config=config,
                provenance=provenance,
                step=step,
                val=v,
            )
        elif v["roll_mean"] < best["roll_mean"]:
            best.update(v, step=step)
        return v

    try:
        for step in range(cfg.max_steps):
            k = curriculum_k(step, cfg)
            batch = sample_windows(train_data, gen, cfg.batch_size, feats.history, k)
            batch.history = add_state_noise(
                batch.history, batch.mask, cfg.noise_pos, cfg.noise_vel, gen
            )
            loss = multistep_loss(model, batch, delta_std, k)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
            samples += cfg.batch_size
            if cfg.log_every > 0 and (step + 1) % cfg.log_every == 0:
                now = time.perf_counter()
                emit(
                    {
                        "kind": "train",
                        "step": step + 1,
                        "loss": float(np.mean(losses[-cfg.log_every :])),
                        "k": k,
                        "lr": sched.get_last_lr()[0],
                        "grad_norm": float(gnorm),
                        "samples_per_s": samples / (now - last_log),
                        "elapsed_s": now - t0,
                    }
                )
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
