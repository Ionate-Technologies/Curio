"""Model inputs built from the raw contract tensors, plus their normalisation statistics.

Every learned dynamics model (the MLP now, the graph model next) turns the same raw contract
inputs (`curio.models.base`) into the same per-object and per-static feature vectors through
this module, and normalises them with statistics fitted on the train split. Sharing it means a
comparison between models measures their architectures, not their feature engineering.

Per-object features (`object_features`, [B, MAX_OBJ, object_feature_dim(cfg)]):

    for each of the H history frames, oldest first:
        x, y, vx, vy                          raw state
        sin(4a), cos(4a), w                   only if cfg.use_angle (a = angle, w = ang. velocity)
    shape_type, size, real                    real = 1 for a real object, 0 for a padded slot
    pushed, Jx, Jy                            only if cfg.use_action

WHY each choice:
- Angle is encoded as sin/cos of 4a because a square box looks the same every quarter turn and
  the raw angle grows without bound as a box keeps rotating. The 4-delta contract does not
  predict angle or angular velocity, so in a rollout they are carried forward FROZEN at the
  last observed frame (exactly what `curio.models.baselines.rollout_deltas` does). The trainer's
  multi-step loss reproduces that staleness, so the model is trained on the inputs it will see.
  Whether frozen angle/w beats leaving them out is decided empirically (`use_angle`).
- The action enters as "was this object pushed" plus the impulse vector J = magnitude *
  (cos angle, sin angle) on the pushed object only. A float object id would impose a
  meaningless order on slots. The impulse acts at t = 0 and frame 0 is already post-impulse,
  so the action does not move anything at later frames; it is still informative at every frame
  because the pushed object's launch velocity is about J / mass (objects start almost at
  rest), i.e. the action is the only input
  that carries direct evidence about a hidden mass. It is therefore fed at every step, as
  context, never as a repeated push.
- `real` lets a model tell a padded slot from an object at the origin. Padded slots have all
  features zeroed AFTER normalisation, so whatever garbage a padded row holds cannot leak in.

Static features (`static_features`, [B, MAX_STATIC, STATIC_FEATURE_DIM]): one-hot kind
(floor, wall, ramp, ceiling), x1, y1, x2, y2, real.

Targets: residuals over a constant-velocity integrator. A model's normalised output z is turned
into physical deltas by `FeatureNormalizer.delta_from_output`:

    delta = (vx * FRAME_DT, vy * FRAME_DT, 0, 0) + z * residual_std + residual_mean

WHY: the constant-velocity prior already gets dx almost exactly right (its one-step position
error is ~0.06 px against delta stds of several px), so a network asked to output the whole dx
must be accurate to ~1% just to tie with it. Predicting only the residual (what gravity and
contacts add) makes the easy part exact by construction and spends the network's capacity on
the physics. The statistics are fitted on the residuals, not on the raw deltas.

Hidden properties are not an argument of any function here: nothing in this module can see
them, by construction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from curio.env.scene import FRAME_DT, MAX_OBJ, OBS_DIM
from curio.models.base import STATE_DIM
from curio.utils.normalize import Normalizer

N_STATIC_KINDS: int = 4
"""floor, wall, ramp, ceiling (`curio.env.scene`)."""
STATIC_FEATURE_DIM: int = N_STATIC_KINDS + 4 + 1
"""one-hot kind, x1, y1, x2, y2, real."""
_SIZE_COL: int = 7
_ANGLE_SYMMETRY: float = 4.0
"""A square repeats every quarter turn; circles ignore the angle features' values anyway."""


@dataclass(frozen=True)
class FeatureConfig:
    """Which inputs a model sees. Stored in every checkpoint (via the model's hparams)."""

    history: int = 1
    """H: frames of history fed to the model (frames before 0 repeat frame 0)."""
    use_angle: bool = True
    """Feed sin(4a), cos(4a), w frozen at the last observed frame during rollouts."""
    use_action: bool = True
    """Feed the pushed-object flag and impulse vector."""

    def __post_init__(self) -> None:
        if self.history < 1:
            raise ValueError(f"history must be >= 1, got {self.history}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def frame_feature_dim(cfg: FeatureConfig) -> int:
    """Features per history frame per object."""
    return STATE_DIM + (3 if cfg.use_angle else 0)


def object_feature_dim(cfg: FeatureConfig) -> int:
    """Total per-object feature width (history frames + per-object constants)."""
    return cfg.history * frame_feature_dim(cfg) + 3 + (3 if cfg.use_action else 0)


def _categorical_object_columns(cfg: FeatureConfig) -> list[int]:
    """Columns left unnormalised: shape_type, real, pushed (0/1 flags keep their meaning)."""
    base = cfg.history * frame_feature_dim(cfg)
    cols = [base, base + 2]
    if cfg.use_action:
        cols.append(base + 3)
    return cols


def object_mask(obs_history: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """[B, MAX_OBJ] bool: the given mask, or `size > 0` in the last frame when none is given
    (size is exactly 0 in padded slots and > 0 for every real object)."""
    if mask is not None:
        return mask.to(dtype=torch.bool)
    return obs_history[:, -1, :, _SIZE_COL] > 0.0


def object_features(
    obs_history: torch.Tensor,
    action: torch.Tensor,
    mask: torch.Tensor,
    cfg: FeatureConfig,
) -> torch.Tensor:
    """Raw (unnormalised) per-object features [B, MAX_OBJ, object_feature_dim(cfg)].

    `obs_history` must have exactly `cfg.history` frames. Padded rows are not zeroed here; that
    happens after normalisation in `FeatureNormalizer.objects`.
    """
    b, h = obs_history.shape[0], obs_history.shape[1]
    if h != cfg.history:
        raise ValueError(f"model expects history {cfg.history}, got {h} frames")
    frames = [obs_history[..., :STATE_DIM]]
    if cfg.use_angle:
        ang = obs_history[..., 4] * _ANGLE_SYMMETRY
        frames += [torch.sin(ang)[..., None], torch.cos(ang)[..., None], obs_history[..., 5:6]]
    per_frame = torch.cat(frames, dim=-1)  # [B, H, MAX_OBJ, F]
    per_frame = per_frame.permute(0, 2, 1, 3).reshape(b, MAX_OBJ, -1)
    last = obs_history[:, -1]
    parts = [per_frame, last[..., 6:7], last[..., 7:8], mask.to(per_frame.dtype)[..., None]]
    if cfg.use_action:
        parts.append(action_features(action, per_frame.dtype))
    return torch.cat(parts, dim=-1)


def action_features(action: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """[B, MAX_OBJ, 3]: (pushed, Jx, Jy) per slot; all zero for object_id < 0 (no action)."""
    obj = torch.round(action[:, 0]).long()
    slots = torch.arange(MAX_OBJ, device=action.device)
    pushed = (slots[None, :] == obj[:, None]).to(dtype)  # obj < 0 matches no slot
    jx = action[:, 2] * torch.cos(action[:, 1])
    jy = action[:, 2] * torch.sin(action[:, 1])
    imp = torch.stack([jx, jy], dim=-1).to(dtype)  # [B, 2]
    return torch.cat([pushed[..., None], pushed[..., None] * imp[:, None, :]], dim=-1)


def static_features(statics: torch.Tensor, static_mask: torch.Tensor | None) -> torch.Tensor:
    """Raw static features [B, MAX_STATIC, STATIC_FEATURE_DIM] (one-hot kind, coords, real)."""
    kind = torch.round(statics[..., 0]).long().clamp(0, N_STATIC_KINDS - 1)
    onehot = nn.functional.one_hot(kind, N_STATIC_KINDS).to(statics.dtype)
    real = static_real(statics, static_mask).to(statics.dtype)[..., None]
    return torch.cat([onehot, statics[..., 1:5], real], dim=-1)


def static_real(statics: torch.Tensor, static_mask: torch.Tensor | None) -> torch.Tensor:
    """[B, MAX_STATIC] bool: the given mask, or "segment has non-zero length" without one."""
    if static_mask is not None:
        return static_mask.to(dtype=torch.bool)
    return (statics[..., 1:5].abs().sum(dim=-1)) > 0.0


class FeatureNormalizer(nn.Module):
    """Normalisation statistics stored as buffers, so they travel inside the model's state dict.

    WHY inside the module: the model's boundary stays in physical units (raw px and px/s in,
    raw deltas out), so every consumer (eval adapter, ensemble, active loop) can call any model
    without knowing how it was normalised, and a checkpoint can never be paired with the wrong
    statistics. Statistics are fitted on the train split over real objects / statics only
    (`fit_feature_stats`) and are identity until then.
    """

    obj_mean: torch.Tensor
    obj_std: torch.Tensor
    static_mean: torch.Tensor
    static_std: torch.Tensor
    delta_mean: torch.Tensor
    delta_std: torch.Tensor

    def __init__(self, cfg: FeatureConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = object_feature_dim(cfg)
        self.register_buffer("obj_mean", torch.zeros(d))
        self.register_buffer("obj_std", torch.ones(d))
        self.register_buffer("static_mean", torch.zeros(STATIC_FEATURE_DIM))
        self.register_buffer("static_std", torch.ones(STATIC_FEATURE_DIM))
        self.register_buffer("delta_mean", torch.zeros(STATE_DIM))
        self.register_buffer("delta_std", torch.ones(STATE_DIM))

    def set_stats(self, stats: dict[str, Normalizer]) -> None:
        """Copy fitted statistics (`fit_feature_stats` output) into the buffers."""
        for key in ("obj", "static", "delta"):
            mean = getattr(self, f"{key}_mean")
            std = getattr(self, f"{key}_std")
            mean.copy_(torch.as_tensor(stats[key].mean, dtype=mean.dtype))
            std.copy_(torch.as_tensor(stats[key].std, dtype=std.dtype))

    def stats(self) -> dict[str, Normalizer]:
        """Current statistics as numpy `Normalizer`s (for checkpoints and inspection)."""
        return {
            key: Normalizer(
                mean=getattr(self, f"{key}_mean").detach().cpu().double().numpy(),
                std=getattr(self, f"{key}_std").detach().cpu().double().numpy(),
            )
            for key in ("obj", "static", "delta")
        }

    def objects(self, raw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Normalised object features, exactly 0 in padded slots."""
        z = (raw - self.obj_mean) / self.obj_std
        return torch.where(mask[..., None], z, torch.zeros_like(z))

    def statics(self, raw: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        """Normalised static features, exactly 0 in padded static slots."""
        z = (raw - self.static_mean) / self.static_std
        return torch.where(real[..., None], z, torch.zeros_like(z))

    def delta_from_output(self, z: torch.Tensor, last_state: torch.Tensor) -> torch.Tensor:
        """Normalised model output z [B, MAX_OBJ, 4] -> physical deltas (dx, dy, dvx, dvy):
        the constant-velocity prior of `last_state` plus the de-normalised residual."""
        return delta_prior(last_state) + z * self.delta_std + self.delta_mean


def delta_prior(last_state: torch.Tensor) -> torch.Tensor:
    """Constant-velocity deltas (vx*FRAME_DT, vy*FRAME_DT, 0, 0) of states [..., >=4]."""
    vel = last_state[..., 2:4]
    return torch.cat([vel * FRAME_DT, torch.zeros_like(vel)], dim=-1)


def fit_feature_stats(
    obs: np.ndarray,
    mask: np.ndarray,
    statics: np.ndarray,
    static_mask: np.ndarray,
    action: np.ndarray,
    cfg: FeatureConfig,
    *,
    max_rows: int = 4000,
    seed: int = 0,
) -> dict[str, Normalizer]:
    """Fit object, static and delta-residual statistics on (a subset of) a TRAIN split.

    Only real objects / real statics enter the statistics, so padding zeros do not drag the
    means toward the origin. Up to `max_rows` trajectories are used (all frames of each), which
    pins every mean/std down to well under 1% while keeping float64 memory small. History
    frames share one per-frame statistic (they are the same physical quantity), and categorical
    columns (shape_type, real, pushed) keep mean 0 / std 1 so they stay 0/1 flags.
    """
    n = obs.shape[0]
    rows = np.random.default_rng(seed).permutation(n)[: min(n, max_rows)]
    rows.sort()
    o = torch.as_tensor(np.asarray(obs[rows], dtype=np.float32))  # [n, T, MAX_OBJ, 8]
    m = torch.as_tensor(np.asarray(mask[rows], dtype=bool))
    a = torch.as_tensor(np.asarray(action[rows], dtype=np.float32))
    t_len = o.shape[1]

    one = FeatureConfig(history=1, use_angle=cfg.use_angle, use_action=cfg.use_action)
    frames = o.reshape(-1, 1, MAX_OBJ, OBS_DIM)  # every frame as a 1-frame window
    feats = object_features(
        frames, a.repeat_interleave(t_len, dim=0), m.repeat_interleave(t_len, dim=0), one
    )
    real = m.repeat_interleave(t_len, dim=0)
    f1 = Normalizer.fit(feats[real].double().numpy(), axis=0)

    fd = frame_feature_dim(cfg)
    mean = np.concatenate([np.tile(f1.mean[:fd], cfg.history), f1.mean[fd:]])
    std = np.concatenate([np.tile(f1.std[:fd], cfg.history), f1.std[fd:]])
    for col in _categorical_object_columns(cfg):
        mean[col], std[col] = 0.0, 1.0

    st = torch.as_tensor(np.asarray(statics[rows], dtype=np.float32))
    sm = torch.as_tensor(np.asarray(static_mask[rows], dtype=bool))
    sf = static_features(st, sm)[sm].double().numpy()
    s_norm = Normalizer.fit(sf, axis=0)
    s_mean, s_std = s_norm.mean.copy(), s_norm.std.copy()
    for col in [*range(N_STATIC_KINDS), STATIC_FEATURE_DIM - 1]:
        s_mean[col], s_std[col] = 0.0, 1.0

    deltas = (o[:, 1:, :, :STATE_DIM] - o[:, :-1, :, :STATE_DIM]).double()
    deltas = deltas - delta_prior(o[:, :-1, :, :STATE_DIM].double())
    d_real = m[:, None, :].expand(-1, t_len - 1, -1)
    d_norm = Normalizer.fit(deltas[d_real].numpy(), axis=0)
    return {
        "obj": Normalizer(mean=mean, std=std),
        "static": Normalizer(mean=s_mean, std=s_std),
        "delta": d_norm,
    }


def history_windows(obs: torch.Tensor, rows: torch.Tensor, t: torch.Tensor, n: int) -> torch.Tensor:
    """Frames t-n+1 .. t of trajectories `rows`: [len(rows), n, MAX_OBJ, OBS_DIM].

    Frames before 0 repeat frame 0. WHY: a rollout from frame 0 has no earlier history, and
    the same padding is used in training and eval, so H > 1 models see that case in training.
    """
    offs = torch.arange(-n + 1, 1, device=obs.device)
    idx = (t[:, None] + offs[None, :]).clamp(min=0)
    return obs[rows[:, None], idx]
