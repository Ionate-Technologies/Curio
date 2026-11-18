"""STUB (Milestone 2): an MLP on concatenated, padded object states.

WHY it exists: it is the "no structure" learned baseline. It sees exactly what the graph model
sees, but flattened into one vector, so it has no notion of objects, pairs or distances. If the
graph model (Milestone 3) does not clearly beat it, especially on `test_ood_objects` (5-6
objects, where a fixed-size input layout breaks down), the relational inductive bias is not
paying for itself.

Like every model it follows the contract in `curio.models.base`. Hidden properties are not given:
the MLP has to infer whatever it can about mass/friction/elasticity from the history window
alone, which is exactly the gap the context encoder (Milestone 4) is meant to close.
"""

from __future__ import annotations

import torch
from torch import nn

from curio.models.base import (
    ACTION_DIM,
    MAX_OBJ,
    MAX_STATIC,
    OBS_DIM,
    STATE_DIM,
    STATIC_DIM,
)


class MLPDynamics(nn.Module):
    """Predict next-state deltas from one flat vector of everything observed.

    Planned input vector per sample (size `input_dim`): the last `history` frames of all
    MAX_OBJ slots (padded slots are zeros, plus the object mask so zeros are not mistaken for an
    object at the origin), all MAX_STATIC static rows plus their mask, and the action with the
    object id one-hot encoded (a float id would impose a meaningless order on slots).
    Output: MAX_OBJ * STATE_DIM numbers reshaped to [B, MAX_OBJ, STATE_DIM].

    TODO(Milestone 2):
    - Build `n_layers` Linear+ReLU blocks of width `hidden_dim` and a linear head.
    - Normalise inputs and delta targets with `curio.utils.normalize.Normalizer` fitted on the
      train split (real objects only) and store the statistics with the weights.
    - Train on one-step deltas; add Gaussian input noise and a multi-step rollout loss with the
      same settings as the graph model so the comparison is fair.
    - Zero the output on padded slots and return through `check_delta_shape`.
    """

    def __init__(self, hidden_dim: int = 256, n_layers: int = 3, history: int = 1) -> None:
        super().__init__()
        if hidden_dim < 1 or n_layers < 1 or history < 1:
            raise ValueError("hidden_dim, n_layers and history must all be >= 1")
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.history = history
        self.input_dim = (
            history * MAX_OBJ * OBS_DIM
            + MAX_OBJ  # object mask
            + MAX_STATIC * STATIC_DIM
            + MAX_STATIC  # static mask
            + MAX_OBJ  # one-hot action object
            + (ACTION_DIM - 1)  # angle, magnitude
        )
        self.output_dim = MAX_OBJ * STATE_DIM

    def forward(
        self,
        obs_history: torch.Tensor,
        statics: torch.Tensor,
        action: torch.Tensor,
        mask: torch.Tensor | None = None,
        static_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Contract of `curio.models.base`: deltas [B, MAX_OBJ, 4]."""
        raise NotImplementedError("MLPDynamics.forward is Milestone 2")
