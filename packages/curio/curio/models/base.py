"""The one input/output contract every Curio dynamics model obeys.

WHY a single contract: baselines, the MLP, the graph model, ensembles and the active loop all
have to be swappable in the same eval code and the same rollout. If every model reads the same
tensors and returns the same deltas, a comparison between them measures the models, not
differences in plumbing.

Contract (torch tensors, float32 unless stated)::

    obs_history  [B, H, MAX_OBJ, OBS_DIM]   last H observed frames, oldest first
    statics      [B, MAX_STATIC, STATIC_DIM] kind, x1, y1, x2, y2 (static segments)
    action       [B, ACTION_DIM]            object_id, angle, magnitude (object_id < 0: none)
    mask         [B, MAX_OBJ] bool          optional; True for real objects
    static_mask  [B, MAX_STATIC] bool       optional; True for real statics
    z            [B, MAX_OBJ, z_dim]        only for models conditioned on a latent (M3/M4)
    ->  deltas   [B, MAX_OBJ, STATE_DIM]    (dx, dy, dvx, dvy) taking the last frame to the next

This mirrors the numpy `DeltaModel` protocol in `curio.models.baselines` (same shapes, same
state convention), so a torch model can be wrapped for `rollout_deltas` and scored by the same
metrics. Hidden properties (mass, friction, elasticity) are NOT part of the contract: no model
input ever carries them. Only the context encoder's latent `z` may stand in for them.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch

from curio.env.scene import MAX_OBJ, MAX_STATIC, OBS_DIM

STATE_DIM: int = 4
"""(x, y, vx, vy): the predicted part of an observation (see `curio.models.baselines`)."""
STATIC_DIM: int = 5
"""(kind, x1, y1, x2, y2) per static segment."""
ACTION_DIM: int = 3
"""(object_id, angle, magnitude); object_id is stored as a float and is integral."""

__all__ = [
    "ACTION_DIM",
    "MAX_OBJ",
    "MAX_STATIC",
    "OBS_DIM",
    "STATE_DIM",
    "STATIC_DIM",
    "DynamicsModel",
    "check_delta_shape",
    "check_inputs",
]


@runtime_checkable
class DynamicsModel(Protocol):
    """Anything callable with the contract above. Every `nn.Module` in `curio.models` is one.

    A Protocol (not a base class) so that `nn.Module` subclasses stay plain `nn.Module`s and
    models with extra keyword inputs (e.g. `z`) still conform as long as those are optional.
    """

    def __call__(
        self,
        obs_history: torch.Tensor,
        statics: torch.Tensor,
        action: torch.Tensor,
        mask: torch.Tensor | None = None,
        static_mask: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


def check_inputs(
    obs_history: torch.Tensor, statics: torch.Tensor, action: torch.Tensor
) -> tuple[int, int]:
    """Validate the contract's input shapes; returns (batch size B, history length H).

    Implementations call this at the top of `forward` so a mis-shaped batch fails with a clear
    message instead of a broadcasting error deep inside message passing.
    """
    if obs_history.ndim != 4 or obs_history.shape[2:] != (MAX_OBJ, OBS_DIM):
        raise ValueError(
            f"obs_history must be [B, H, {MAX_OBJ}, {OBS_DIM}], got {tuple(obs_history.shape)}"
        )
    b, h = int(obs_history.shape[0]), int(obs_history.shape[1])
    if h < 1:
        raise ValueError("obs_history needs at least one frame (H >= 1)")
    if tuple(statics.shape) != (b, MAX_STATIC, STATIC_DIM):
        raise ValueError(
            f"statics must be [{b}, {MAX_STATIC}, {STATIC_DIM}], got {tuple(statics.shape)}"
        )
    if tuple(action.shape) != (b, ACTION_DIM):
        raise ValueError(f"action must be [{b}, {ACTION_DIM}], got {tuple(action.shape)}")
    return b, h


def check_delta_shape(delta: torch.Tensor, batch_size: int | None = None) -> torch.Tensor:
    """Assert `delta` is [B, MAX_OBJ, STATE_DIM] (and B == `batch_size` if given); return it.

    Every model returns through this so that a wrong output shape is caught at the model, not
    later as a silent broadcast inside a loss or a metric.
    """
    shape = tuple(delta.shape)
    if len(shape) != 3 or shape[1:] != (MAX_OBJ, STATE_DIM):
        raise ValueError(f"deltas must be [B, {MAX_OBJ}, {STATE_DIM}], got {shape}")
    if batch_size is not None and shape[0] != batch_size:
        raise ValueError(f"deltas have batch size {shape[0]}, expected {batch_size}")
    return delta
