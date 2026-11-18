"""Graph-network dynamics model (Milestone 3), optionally conditioned on a per-object latent z.

WHY a graph: rigid-body physics is local and pairwise. Forces come from contacts between nearby
things, and the same law applies to every pair. A message-passing network shares one learned
interaction function across all pairs, so it generalises to more objects than it was trained on
(`test_ood_objects`) and spends no capacity on absent slots. This is the Interaction Network /
Graph Network Simulator line of work, in plain PyTorch with DENSE padded tensors: with at most
6 objects and 6 statics, a [B, 6, 6] object-object and a [B, 6, 6] object-static edge tensor are
tiny, so no sparse-graph library is needed.

Graph (rebuilt from the current state at every step of a rollout):

- Object nodes: the shared per-object features of `curio.train.features` (velocity history,
  optional frozen angle/w, shape, size, real flag, pushed flag + impulse) WITHOUT absolute
  position. Translation invariance: the same collision looks the same anywhere in the room, so
  it is learned once; the walls, floor, ramps and ceiling still reach an object, as relative
  geometry on object-static edges. Gravity is a constant, so nothing else needs (x, y).
  Optional `z` [B, MAX_OBJ, z_dim] is concatenated to the node input (Milestone 4 hook).
- Statics are NOT nodes: they never move and carry no state to update, so each one only enters
  as the sender of an object-static edge whose features hold everything about it (kind, the
  closest point, the normal). That is cheaper than static nodes and just as expressive here.
- Object-object edge j -> i: relative position x_j - x_i, centre distance, surface gap
  (distance minus both sizes: "about to touch" is gap near 0, readable without arithmetic),
  relative velocity v_j - v_i and its components along / across the centre line (closing speed).
- Object-static edge s -> i: vector from the closest point of segment s to the object centre,
  its length, the gap (length - size - segment thickness), the unit normal, the object's
  velocity along / across that normal, and the static's one-hot kind.
- Edges exist only where the surface gap is below `radius` (hard mask). Default 60 px, chosen
  from the train data: the fastest pair closes at ~25 px per frame and two box corners stick out
  up to 2 * 16.6 px beyond the inscribed size used in the gap, so 60 px sees every contact at
  least one frame before it happens. Nothing acts at a distance in this world, so a pair beyond
  the radius has exactly zero influence, which is also what lets 6-object scenes look like the
  2-4 object scenes the model trained on.
- `n_message_passing` rounds (separate weights per round, shared across all edges / nodes): edge
  latents are updated from (receiver, sender, edge) with a residual; messages are SUMMED per
  receiver (collisions are additive impulses: a mean would halve the push of two neighbours);
  node latents get a residual update from (node, sum of object messages, sum of static
  messages). 2-3 rounds cover contact chains (A pushes B pushes C) within a frame.
- Decoder: per-object MLP -> normalised residual over the constant-velocity prior, exactly the
  MLP's output convention (`FeatureNormalizer.delta_from_output`), so the trainer, loss and
  normalisation are shared and the comparison measures the architecture only.

Padded slots are zeroed at the input, send and receive no messages and get zero deltas, so
garbage in a padded slot cannot reach a real object. Hidden properties are not an input; only
`z` may stand in for them later.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from curio.env.scene import MAX_OBJ, OBS_DIM, STATIC_RADIUS
from curio.models.base import STATE_DIM, check_delta_shape, check_inputs
from curio.train.features import (
    N_STATIC_KINDS,
    FeatureConfig,
    FeatureNormalizer,
    frame_feature_dim,
    object_feature_dim,
    object_features,
    object_mask,
    static_real,
)

POS_SCALE: float = 50.0
"""px: edge geometry is divided by this so typical contact-range values are O(1)."""
VEL_SCALE: float = 300.0
"""px/s: relative velocities are divided by this (typical speeds are a few hundred px/s)."""
OO_EDGE_DIM: int = 10
OS_EDGE_DIM: int = 10 + N_STATIC_KINDS
_EPS: float = 1e-6


def _mlp(d_in: int, hidden: int, d_out: int, layer_norm: bool = True) -> nn.Sequential:
    """Two-layer SiLU MLP, LayerNorm on the output (keeps latents bounded over message rounds
    and over a backprop-through-rollout loss, as in GNS)."""
    layers: list[nn.Module] = [nn.Linear(d_in, hidden), nn.SiLU(), nn.Linear(hidden, d_out)]
    if layer_norm:
        layers.append(nn.LayerNorm(d_out))
    return nn.Sequential(*layers)


def object_edge_features(state: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """Object-object edge features [B, N, N, OO_EDGE_DIM]; entry [i, j] describes sender j as
    seen from receiver i (translation and permutation equivariant by construction).

    `state` [B, N, 4] is (x, y, vx, vy) of the last frame, `size` [B, N].
    """
    rel = state[:, None, :, :] - state[:, :, None, :]  # [B, i, j, 4]: sender minus receiver
    dp, dv = rel[..., :2], rel[..., 2:]
    dist = torch.sqrt(dp.square().sum(-1) + _EPS)
    n = dp / dist[..., None]  # unit vector receiver -> sender
    gap = dist - size[:, :, None] - size[:, None, :]
    v_n = (dv * n).sum(-1)  # < 0: closing
    v_t = dv[..., 0] * (-n[..., 1]) + dv[..., 1] * n[..., 0]
    return torch.cat(
        [
            dp / POS_SCALE,
            dist[..., None] / POS_SCALE,
            gap[..., None] / POS_SCALE,
            n,
            dv / VEL_SCALE,
            v_n[..., None] / VEL_SCALE,
            v_t[..., None] / VEL_SCALE,
        ],
        dim=-1,
    )


def static_edge_features(
    state: torch.Tensor, size: torch.Tensor, statics: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(object-static edge features [B, N, S, OS_EDGE_DIM], surface gap [B, N, S]).

    The closest point on each segment to each object centre gives the contact geometry: the
    offset from that point to the centre (its direction is the contact normal) and the gap
    between the object's surface and the segment's (thick) surface.
    """
    p = state[..., :2]  # [B, N, 2]
    a, b = statics[..., 1:3], statics[..., 3:5]  # [B, S, 2]
    ab = b - a
    ab2 = ab.square().sum(-1).clamp(min=_EPS)  # padded statics are zero rows
    ap = p[:, :, None, :] - a[:, None, :, :]  # [B, N, S, 2]
    t = ((ap * ab[:, None]).sum(-1) / ab2[:, None]).clamp(0.0, 1.0)
    closest = a[:, None] + t[..., None] * ab[:, None]
    d = p[:, :, None, :] - closest  # closest point -> centre
    dist = torch.sqrt(d.square().sum(-1) + _EPS)
    n = d / dist[..., None]
    gap = dist - size[..., None] - STATIC_RADIUS
    v = state[:, :, None, 2:4]
    v_n = (v * n).sum(-1)  # < 0: moving into the segment
    v_t = v[..., 0] * (-n[..., 1]) + v[..., 1] * n[..., 0]
    kind = torch.round(statics[..., 0]).long().clamp(0, N_STATIC_KINDS - 1)
    onehot = nn.functional.one_hot(kind, N_STATIC_KINDS).to(state.dtype)
    onehot = onehot[:, None].expand(-1, p.shape[1], -1, -1)
    feats = torch.cat(
        [
            d / POS_SCALE,
            dist[..., None] / POS_SCALE,
            gap[..., None] / POS_SCALE,
            n,
            v_n[..., None] / VEL_SCALE,
            v_t[..., None] / VEL_SCALE,
            t[..., None],
            (dist[..., None] < size[..., None, None] + STATIC_RADIUS).to(state.dtype),
            onehot,
        ],
        dim=-1,
    )
    return feats, gap


class GraphDynamics(nn.Module):
    """Message-passing dynamics over objects (nodes) and statics (edge senders).

    Contract: `curio.models.base`, plus optional `z`. `z_dim = 0` is the Milestone 3 model with
    no latent; Milestone 4 sets `z_dim` to the context encoder's output size and passes `z`.
    Trainable by `curio.train.trainer` (exposes `features`, `normalizer`, `hparams()`).
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        n_message_passing: int = 3,
        radius: float = 60.0,
        z_dim: int = 0,
        history: int = 1,
        use_angle: bool = False,
        use_action: bool = True,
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
        self.features = FeatureConfig(history=history, use_angle=use_angle, use_action=use_action)
        self.normalizer = FeatureNormalizer(self.features)
        # Node input = shared object features minus the absolute (x, y) of every history frame.
        fd = frame_feature_dim(self.features)
        full = object_feature_dim(self.features)
        keep = [c for c in range(full) if not (c < history * fd and c % fd < 2)]
        self.register_buffer("_node_cols", torch.tensor(keep, dtype=torch.long), persistent=False)
        h = hidden_dim
        self.node_enc = _mlp(len(keep) + z_dim, h, h)
        self.oo_enc = _mlp(OO_EDGE_DIM, h, h)
        self.os_enc = _mlp(OS_EDGE_DIM, h, h)
        self.oo_update = nn.ModuleList(_mlp(3 * h, h, h) for _ in range(n_message_passing))
        self.os_update = nn.ModuleList(_mlp(2 * h, h, h) for _ in range(n_message_passing))
        self.node_update = nn.ModuleList(_mlp(3 * h, h, h) for _ in range(n_message_passing))
        self.decoder = _mlp(h, h, STATE_DIM, layer_norm=False)

    def hparams(self) -> dict[str, Any]:
        """Constructor kwargs: enough to rebuild the module from a checkpoint."""
        return {
            "hidden_dim": self.hidden_dim,
            "n_message_passing": self.n_message_passing,
            "radius": self.radius,
            "z_dim": self.z_dim,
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
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Physical deltas [B, MAX_OBJ, 4], 0 on padded slots.

        `z` [B, MAX_OBJ, z_dim] is required iff `z_dim > 0` (a z with last dim 0 equals None).
        A longer history than `history` is cut to its last frames.
        """
        b, h = check_inputs(obs_history, statics, action)
        if h < self.history:
            raise ValueError(f"model needs {self.history} history frames, got {h}")
        if z is not None and z.shape[-1] == 0:
            z = None
        if (z is None) != (self.z_dim == 0):
            raise ValueError(f"z_dim={self.z_dim} but z is {'missing' if z is None else 'given'}")
        if z is not None and tuple(z.shape) != (b, MAX_OBJ, self.z_dim):
            raise ValueError(f"z must be [{b}, {MAX_OBJ}, {self.z_dim}], got {tuple(z.shape)}")
        obs_history = obs_history[:, h - self.history :]
        keep = object_mask(obs_history, mask)
        # Zero padded rows first: garbage there can then never reach an edge feature.
        obs_history = torch.where(keep[:, None, :, None], obs_history, 0.0)
        real_st = static_real(statics, static_mask)
        statics = torch.where(real_st[..., None], statics, 0.0)

        feats = self.normalizer.objects(
            object_features(obs_history, action, keep, self.features), keep
        )
        node_in = feats.index_select(-1, self._node_cols)
        if z is not None:
            node_in = torch.cat([node_in, torch.where(keep[..., None], z, 0.0)], dim=-1)

        last = obs_history[:, -1]
        state, size = last[..., :STATE_DIM], last[..., OBS_DIM - 1]
        e_oo = object_edge_features(state, size)
        gap_oo = e_oo[..., 3] * POS_SCALE
        eye = torch.eye(MAX_OBJ, dtype=torch.bool, device=keep.device)
        m_oo = keep[:, :, None] & keep[:, None, :] & ~eye & (gap_oo < self.radius)
        e_os, gap_os = static_edge_features(state, size, statics)
        m_os = keep[:, :, None] & real_st[:, None, :] & (gap_os < self.radius)

        # Masks and geometry are dense; the MLPs run only on the ACTIVE edges (gathered with
        # nonzero, scattered back with index_add_). WHY: in 2-4 object scenes most of the 36
        # object pairs are padded or out of radius, and the edge MLPs dominate the cost, so
        # this is several times faster than dense edges with identical results.
        oo = m_oo.nonzero()  # [E, 3] (b, i receiver, j sender)
        os_ = m_os.nonzero()  # [Es, 3] (b, i receiver, s static)
        recv_o = oo[:, 0] * MAX_OBJ + oo[:, 1]
        send_o = oo[:, 0] * MAX_OBJ + oo[:, 2]
        recv_s = os_[:, 0] * MAX_OBJ + os_[:, 1]
        x = self.node_enc(node_in).reshape(b * MAX_OBJ, -1)
        eo = self.oo_enc(e_oo[m_oo])
        es = self.os_enc(e_os[m_os])
        for r in range(self.n_message_passing):
            eo = eo + self.oo_update[r](torch.cat([x[recv_o], x[send_o], eo], dim=-1))
            es = es + self.os_update[r](torch.cat([x[recv_s], es], dim=-1))
            # Sum, not mean: contact impulses from several neighbours add up.
            agg_o = torch.zeros_like(x).index_add_(0, recv_o, eo)
            agg_s = torch.zeros_like(x).index_add_(0, recv_s, es)
            x = x + self.node_update[r](torch.cat([x, agg_o, agg_s], dim=-1))

        out = self.decoder(x).reshape(b, MAX_OBJ, STATE_DIM)
        delta = self.normalizer.delta_from_output(out, state)
        delta = torch.where(keep[..., None], delta, torch.zeros_like(delta))
        return check_delta_shape(delta, b)
