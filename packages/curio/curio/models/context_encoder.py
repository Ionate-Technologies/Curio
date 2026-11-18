"""STUB (Milestone 4): infer a small latent z per object from past experiments in a scene.

WHY: mass, friction and elasticity are hidden, but they leave fingerprints in how an object
moved in earlier experiments (velocity right after a known impulse -> mass; how fast it slows
while sliding -> friction; bounce height -> elasticity). The context encoder reads that history
and compresses each object's evidence into z (4-8 dims), which conditions `GraphDynamics`. The
active loop then updates z after each new experiment by just re-running this encoder: inference
is a forward pass, never a gradient step, so it is fast and the same at train and test time.

Rules:
- It must NEVER receive hidden labels. It is trained end-to-end through the dynamics model's
  next-state loss only; the linear probe (`curio.eval.probes`) checks afterwards whether z
  happens to encode the true properties. Feeding labels in would make that probe meaningless.
- With no experiments (E = 0) it returns the learned prior, so a fresh scene still has a z.
- It is permutation-invariant over experiments (order of past experiments must not matter):
  per-experiment per-object embeddings are pooled with a masked mean (or attention).

Milestone 4 GATE: a linear probe from z to the true properties must give R^2 clearly above zero
for mass (aim >= 0.8), and conditioning on z must improve rollout error. If not, stop and
diagnose before building the active loop on top of it.
"""

from __future__ import annotations

import torch
from torch import nn


class ContextEncoder(nn.Module):
    """Past experiments of one scene -> z [B, MAX_OBJ, z_dim].

    Inputs to `forward`:
        experiments_obs     [B, E, T, MAX_OBJ, OBS_DIM]  every past experiment's observations
        experiments_action  [B, E, 3]                    the action that produced each one
        statics             [B, MAX_STATIC, 5]
        mask                [B, MAX_OBJ] bool            real objects
        static_mask         [B, MAX_STATIC] bool         optional
        experiment_mask     [B, E] bool                  optional; lets a batch mix scenes with
                                                         different numbers of experiments

    TODO(Milestone 4):
    - Per experiment: a small graph or per-object temporal encoder over the T frames (each object
      sees its own track, its neighbours and whether it was the one pushed).
    - Pool over experiments with masks; mix with the prior so few experiments lean on the prior.
    - Train jointly with `GraphDynamics(z_dim=...)`, sampling E in [0, E_max] per batch so the
      E = 0 (prior) case is trained too. Needs a dataset with several experiments per scene
      (the current shards hold ONE experiment per scene).
    """

    def __init__(self, z_dim: int = 8, hidden_dim: int = 128) -> None:
        super().__init__()
        if z_dim < 1 or hidden_dim < 1:
            raise ValueError("z_dim and hidden_dim must be >= 1")
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim

    def prior(self, batch_size: int) -> torch.Tensor:
        """The learned prior z [batch_size, MAX_OBJ, z_dim] used when no experiment exists."""
        raise NotImplementedError("ContextEncoder.prior is Milestone 4")

    def forward(
        self,
        experiments_obs: torch.Tensor,
        experiments_action: torch.Tensor,
        statics: torch.Tensor,
        mask: torch.Tensor,
        static_mask: torch.Tensor | None = None,
        experiment_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """z [B, MAX_OBJ, z_dim]; equals `prior(B)` when E = 0. Padded slots are zero."""
        raise NotImplementedError("ContextEncoder.forward is Milestone 4")

    def posterior(
        self,
        experiments_obs: torch.Tensor,
        experiments_action: torch.Tensor,
        statics: torch.Tensor,
        mask: torch.Tensor,
        static_mask: torch.Tensor | None = None,
        experiment_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(mean, std) of z, each [B, MAX_OBJ, z_dim]; `forward` returns the mean.

        WHY: information-gain experiment selection (`curio.active.strategies.InfoGainStrategy`)
        needs to know how *certain* the z estimate is, not only its value. A point estimate
        cannot say "this object is still unknown".
        TODO(Milestone 4): decide between a per-object Gaussian head (mean, log-std) and the
        spread of z across ensemble members; either way, the prior must have the largest std.
        """
        raise NotImplementedError("ContextEncoder.posterior is Milestone 4")
