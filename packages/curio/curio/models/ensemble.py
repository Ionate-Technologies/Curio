"""K dynamics models run side by side; their disagreement is Curio's uncertainty signal.

WHY: each member is trained from a different initialisation (and data order). Where the training
data pinned the dynamics down, they agree; where it did not (an untested object, an unusual
contact), they diverge. That spread is a cheap, well-tested estimate of epistemic uncertainty
(deep ensembles), and it is what the disagreement and information-gain strategies score
candidate experiments with.

The wrapper is model-agnostic plumbing: it calls every member with the same inputs, stacks the
outputs and reduces over members. It contains nothing learned itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from curio.models.base import check_delta_shape


class Ensemble(nn.Module):
    """Wraps K models that follow the contract in `curio.models.base`.

    `std` is the population standard deviation over members (divide by K, not K - 1): it
    describes the spread of these K predictions, and K = 1 gives exactly 0 rather than NaN.

    TODO(Milestone 5): training. Train each member independently (different seed, own data
    shuffle; bootstrapping is optional) with the same recipe as a single model. Calibrate the
    std scale on `val` before using it for 90% intervals (`curio.eval.calibration`).
    """

    def __init__(self, members: Sequence[nn.Module]) -> None:
        super().__init__()
        if len(members) < 1:
            raise ValueError("an ensemble needs at least one member")
        self.members = nn.ModuleList(members)

    @property
    def k(self) -> int:
        """Number of members."""
        return len(self.members)

    def forward_members(
        self,
        obs_history: torch.Tensor,
        statics: torch.Tensor,
        action: torch.Tensor,
        mask: torch.Tensor | None = None,
        static_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Every member's deltas stacked: [K, B, MAX_OBJ, 4].

        Exposed separately because information gain needs each member's own imagined outcome,
        not only the mean. Extra keyword inputs (e.g. `z`) are passed to every member.
        """
        b = int(obs_history.shape[0])
        outs = [
            check_delta_shape(m(obs_history, statics, action, mask, static_mask, **kwargs), b)
            for m in self.members
        ]
        return torch.stack(outs, dim=0)

    def forward(
        self,
        obs_history: torch.Tensor,
        statics: torch.Tensor,
        action: torch.Tensor,
        mask: torch.Tensor | None = None,
        static_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(mean, std) over members, each [B, MAX_OBJ, 4]; padded slots (mask False) are 0."""
        stacked = self.forward_members(obs_history, statics, action, mask, static_mask, **kwargs)
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0, unbiased=False)
        if mask is not None:
            keep = mask.to(dtype=torch.bool)[..., None]
            mean = torch.where(keep, mean, torch.zeros_like(mean))
            std = torch.where(keep, std, torch.zeros_like(std))
        return mean, std
