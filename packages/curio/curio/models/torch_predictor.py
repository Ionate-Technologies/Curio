"""Adapter: any torch dynamics model (or a training checkpoint) as a `TrajectoryPredictor`.

WHY: the eval runner scores numpy `TrajectoryPredictor`s; learned models are `nn.Module`s with
the delta contract of `curio.models.base`. This adapter is the one place where the two meet, so
the MLP, the graph model and later models are all evaluated through identical rollout code
(`curio.models.base.rollout_states`, the same function the trainer's multi-step loss uses).

Latent-conditioned models (`curio.models.latent_dynamics.LatentDynamics`, Milestone 4) load
through the same `from_checkpoint`; without a z they roll out with their learned prior, and a
per-row z inferred from context can be set with `set_z` (or passed to `predict_states`).

It is NOT privileged: the runner strips label entries (`hidden`, `contacts`, seeds, preset)
before calling it, and it reads only `obs`, `mask`, `statics`, `static_mask` and `action`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from curio.models.base import rollout_states
from curio.models.baselines import Batch


class TorchPredictor:
    """Batched autoregressive rollouts of a contract-following `nn.Module` under `no_grad`.

    The rollout from `start` is seeded with the TRUE frames up to `start`: the last `history`
    true frames (frames before 0 repeat frame 0, as in training), then the model runs on its
    own predictions for `n_steps` steps.
    """

    privileged: bool = False

    def __init__(self, model: nn.Module, name: str, history: int | None = None) -> None:
        self.model = model.eval()
        self.name = name
        feats = getattr(model, "features", None)
        self.history = int(history if history is not None else getattr(feats, "history", 1))
        self.checkpoint: dict[str, Any] | None = None
        self.z: torch.Tensor | None = None

    def set_z(self, z: np.ndarray | torch.Tensor | None) -> None:
        """Per-row latent [B, MAX_OBJ, z_dim] used by later `predict_states` calls (None: none,
        i.e. the model's prior for a latent model). B must match the batches predicted."""
        self.z = None if z is None else torch.as_tensor(np.asarray(z, dtype=np.float32))

    @classmethod
    def from_checkpoint(cls, path: str | Path, name: str | None = None) -> TorchPredictor:
        """Load a `curio.train.trainer` checkpoint; the row name defaults to the one stored."""
        from curio.train.trainer import load_checkpoint  # lazy: keeps models free of trainer

        model, ckpt = load_checkpoint(path)
        pred = cls(model, name or str(ckpt.get("name", Path(path).parent.name)))
        pred.checkpoint = ckpt
        return pred

    def predict_states(
        self,
        batch: Batch,
        start: int,
        n_steps: int,
        z: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        """Predicted states [B, n_steps, MAX_OBJ, 4] (float64) for frames start+1..start+n_steps;
        padded slots are 0. `z` (default: the one from `set_z`) is passed to every step."""
        z_t = self.z if z is None else torch.as_tensor(np.asarray(z, dtype=np.float32))
        obs = torch.as_tensor(np.asarray(batch["obs"], dtype=np.float32))
        if not 0 <= start < obs.shape[1]:
            raise ValueError(f"start {start} outside [0, {obs.shape[1] - 1}]")
        idx = (torch.arange(start - self.history + 1, start + 1)).clamp(min=0)
        hist = obs[:, idx]
        mask = torch.as_tensor(np.asarray(batch["mask"], dtype=bool))
        statics = torch.as_tensor(np.asarray(batch["statics"], dtype=np.float32))
        static_mask = torch.as_tensor(np.asarray(batch["static_mask"], dtype=bool))
        action = torch.as_tensor(np.asarray(batch["action"], dtype=np.float32))
        with torch.no_grad():
            states = rollout_states(
                self.model, hist, statics, action, n_steps, mask, static_mask, z_t
            )
        return np.where(mask.numpy()[:, None, :, None], states.double().numpy(), 0.0)
