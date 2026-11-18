"""The MLP baseline: one flat vector of everything observed -> deltas for every slot.

WHY it exists: it is the "no structure" learned baseline. It sees exactly the features the
graph model sees (`curio.train.features`), but flattened into one vector, so it has no notion
of objects, pairs or distances. If the graph model (Milestone 3) does not clearly beat it, the
relational inductive bias is not paying for itself.

Known weaknesses, by design (they are what the graph model must fix):
- Not permutation-equivariant: slot i has its own input and output weights, so the same
  physics has to be learned separately for every slot, and swapping two objects' slots changes
  the prediction.
- The object count is baked into the layout: slots that are always padded in training (slots
  4-5; train scenes have 2-4 objects) have never-trained weights, so on `test_ood_objects`
  (5-6 objects) those objects are predicted by weights that saw only zeros. Expect it to fail
  there, which is the point of that split.
- Interactions are only implicit (a pair's distance must be computed by the hidden layers from
  absolute coordinates), which is data-hungry for contacts.

Hidden properties are not an input: the MLP can only infer mass/friction/elasticity from what
the history window and the action reveal, which is the gap the context encoder (Milestone 4)
is meant to close.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from curio.models.base import MAX_OBJ, MAX_STATIC, STATE_DIM, check_delta_shape, check_inputs
from curio.train.features import (
    STATIC_FEATURE_DIM,
    FeatureConfig,
    FeatureNormalizer,
    object_feature_dim,
    object_features,
    object_mask,
    static_features,
    static_real,
)


class MLPDynamics(nn.Module):
    """Predict next-state deltas from one flat vector of all object and static features.

    Input: per-object features of all MAX_OBJ slots (padded slots exactly 0, with a `real`
    flag) and all MAX_STATIC static rows, normalised by the `FeatureNormalizer` stored in the
    module. Body: `n_layers` Linear + SiLU blocks of width `hidden_dim` (LayerNorm after each,
    which keeps a deep MLP stable under the multi-step loss). Head: MAX_OBJ * 4 normalised
    residuals, de-normalised and added to the constant-velocity prior
    (`FeatureNormalizer.delta_from_output`), then zeroed on padded slots.

    The boundary is in physical units (raw px, px/s) on both sides; see `FeatureNormalizer`.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        n_layers: int = 3,
        history: int = 1,
        use_angle: bool = True,
        use_action: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim < 1 or n_layers < 1 or history < 1:
            raise ValueError("hidden_dim, n_layers and history must all be >= 1")
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.history = history
        self.features = FeatureConfig(history=history, use_angle=use_angle, use_action=use_action)
        self.normalizer = FeatureNormalizer(self.features)
        self.input_dim = MAX_OBJ * object_feature_dim(self.features) + (
            MAX_STATIC * STATIC_FEATURE_DIM
        )
        self.output_dim = MAX_OBJ * STATE_DIM
        layers: list[nn.Module] = []
        width = self.input_dim
        for _ in range(n_layers):
            layers += [nn.Linear(width, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()]
            width = hidden_dim
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, self.output_dim)

    def hparams(self) -> dict[str, Any]:
        """Constructor kwargs: enough to rebuild the module from a checkpoint."""
        return {
            "hidden_dim": self.hidden_dim,
            "n_layers": self.n_layers,
            "history": self.history,
            "use_angle": self.features.use_angle,
            "use_action": self.features.use_action,
        }

    def forward(
        self,
        obs_history: torch.Tensor,
        statics: torch.Tensor,
        action: torch.Tensor,
        mask: torch.Tensor | None = None,
        static_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Contract of `curio.models.base`: physical deltas [B, MAX_OBJ, 4], 0 on padded slots.

        A longer history than the model's `history` is cut to its last frames, so a caller can
        pass "everything observed so far".
        """
        b, h = check_inputs(obs_history, statics, action)
        if h < self.history:
            raise ValueError(f"model needs {self.history} history frames, got {h}")
        obs_history = obs_history[:, h - self.history :]
        keep = object_mask(obs_history, mask)
        obj = self.normalizer.objects(
            object_features(obs_history, action, keep, self.features), keep
        )
        real_st = static_real(statics, static_mask)
        st = self.normalizer.statics(static_features(statics, real_st), real_st)
        x = torch.cat([obj.reshape(b, -1), st.reshape(b, -1)], dim=-1)
        z = self.head(self.body(x)).reshape(b, MAX_OBJ, STATE_DIM)
        delta = self.normalizer.delta_from_output(z, obs_history[:, -1, :, :STATE_DIM])
        delta = torch.where(keep[..., None], delta, torch.zeros_like(delta))
        return check_delta_shape(delta, b)
