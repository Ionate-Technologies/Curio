"""STUB (Milestone 3): graph-network dynamics model, optionally conditioned on per-object z.

WHY a graph: rigid-body physics is local and pairwise. Forces come from contacts between nearby
things, and the same law applies to every pair. A message-passing network shares one learned
interaction function across all pairs, so it generalises to more objects than it was trained on
(`test_ood_objects`) and spends no capacity on absent slots. This is the Interaction Network /
Graph Network Simulator line of work, implemented in plain PyTorch (no PyTorch Geometric: with
at most 6 objects + 6 statics a dense padded adjacency is small and dependency-free).

Graph (built per sample, per step):
- Nodes: the MAX_OBJ object slots and the MAX_STATIC static segments. Object node features are
  the observation history (velocities, angle, angular velocity, shape, size; absolute position
  only enters through edges so the model is translation invariant) plus z. Static node features
  are kind and segment geometry. Padded slots are masked out of every sum.
- Edges: object->object when centre distance < `radius` (plus both sizes, so large bodies
  still see each other before touching); static->object when the object's distance to the
  segment < `radius`. Edge features: relative displacement (to the closest point on a
  segment), its norm, relative velocity.
- `n_message_passing` rounds of: edge MLP on (sender, receiver, edge) -> sum per receiver ->
  node MLP with a residual. 2-3 rounds are enough for contact chains of that length.
- Decoder: per-object MLP -> normalised (dvx, dvy); dx, dy are integrated from the new velocity
  (semi-implicit Euler, as Pymunk does), giving the contract's [B, MAX_OBJ, 4] deltas.

Training (TODO(Milestone 3)):
- Normalise inputs and targets (`curio.utils.normalize.Normalizer`, real objects only).
- Gaussian input noise on the history (GNS trick): the model is trained on slightly wrong inputs
  so that, at rollout time, its own small errors are in-distribution and do not compound.
- Multi-step rollout loss over 5-10 steps (backprop through the rollout), on top of the one-step
  loss: one-step accuracy alone does not imply stable long rollouts.
- With z (Milestone 4): train end-to-end with the context encoder on next-state loss only; z
  never sees hidden labels, so what it encodes is whatever helps prediction.
"""

from __future__ import annotations

import torch
from torch import nn


class GraphDynamics(nn.Module):
    """Message-passing dynamics over objects and statics. Contract: `curio.models.base`.

    `z_dim = 0` gives the Milestone 3 model with no latent; Milestone 4 sets `z_dim` to the
    context encoder's output size and passes `z` to `forward`.

    TODO(Milestone 3): encoders, edge/node MLPs, decoder, radius-graph construction with masks,
    integration of deltas; return through `check_delta_shape`.
    TODO(Milestone 3): predict (d_angle, d_angular_velocity) too (see `curio.models.baselines`),
    since box contacts depend on orientation.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        n_message_passing: int = 3,
        radius: float = 120.0,
        z_dim: int = 0,
        history: int = 1,
    ) -> None:
        super().__init__()
        if hidden_dim < 1 or n_message_passing < 1 or history < 1:
            raise ValueError("hidden_dim, n_message_passing and history must all be >= 1")
        if radius <= 0.0:
            raise ValueError(f"radius must be > 0, got {radius}")
        if z_dim < 0:
            raise ValueError(f"z_dim must be >= 0, got {z_dim}")
        self.hidden_dim = hidden_dim
        self.n_message_passing = n_message_passing
        self.radius = radius
        self.z_dim = z_dim
        self.history = history

    def forward(
        self,
        obs_history: torch.Tensor,
        statics: torch.Tensor,
        action: torch.Tensor,
        mask: torch.Tensor | None = None,
        static_mask: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Deltas [B, MAX_OBJ, 4]. `z` [B, MAX_OBJ, z_dim] is required iff `z_dim > 0`."""
        raise NotImplementedError("GraphDynamics.forward is Milestone 3")
