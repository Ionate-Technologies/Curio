"""Context encoder (Milestone 4): past experiments of one scene -> a latent z per object.

WHY: mass, friction and elasticity are hidden, but they leave fingerprints in how an object
moved in earlier experiments of the same scene. The encoder reads that history and compresses
each object's evidence into z (4-8 dims), which conditions `GraphDynamics`. The active loop
updates z after each new experiment by re-running this encoder: inference is a forward pass,
never a gradient step, so it is fast and identical at train and test time.

Where the evidence is, and how the inputs make it easy to read:

- Mass leaves a clean trace only in the impulse response: the pushed object's frame-0 velocity
  jumps by J / m (frame 0 is recorded after the impulse). Every experiment of a scene starts
  from the SAME pre-impulse state, so an object's frame-0 velocity in an experiment where it was
  NOT pushed is its pre-impulse velocity. The encoder estimates that reference velocity per
  object as a masked mean over the unpushed context experiments (0 when there is none: objects
  start slow) and feeds the explicit "inverse-mass evidence" `(v0 - v_ref) . J / |J|^2` (= 1/m
  exactly with a correct reference) for the pushed object. Collisions carry weak, entangled
  mass evidence; the per-frame relative velocity to the nearest object lets the network try.
- Elasticity shows at the first bounce: the per-frame features include the velocity change over
  each sampled interval and the gap / normal / tangential velocity to the nearest static and
  the nearest object, so "approached a wall at speed u, left at speed e*u" is local in time.
- Friction shows in sliding deceleration and late frames, so all 100 frames are seen (stride 4)
  and the temporal pooling has both mean and max.
- An object that was never pushed and never hit anything shows nothing, and its embedding is a
  near-constant "nothing happened" code; the count features (how many experiments, in how many
  it was pushed) let the head fall back toward the prior in that case.

Architecture (small and CPU-fast; everything is masked):

1. Per experiment, per object: per-frame features on 25 sampled frames -> 1-D temporal conv ->
   mean + max over time, concatenated with per-experiment constants (pushed flag, impulse,
   shape, size, frame-0 velocity, inverse-mass evidence) -> MLP -> embedding.
2. One DeepSets interaction round inside each experiment (an object sees the SUM of the other
   real objects' embeddings), so e.g. "I barely moved when the heavy-looking one hit me" can be
   expressed. Permutation-equivariant over objects; padded slots never send or receive.
3. Pool over experiments: masked means taken separately over experiments where the object was
   pushed and where it was not (they carry different evidence), plus log-counts of each. Means
   and counts are permutation-invariant over experiments and count-aware.
4. Head MLP -> z. With no context experiment the output is exactly the learned prior vector
   (`prior`), for every real object, whatever else the inputs hold. Padded slots are 0.

Rules: the encoder NEVER receives hidden labels (there is no argument that could carry them).
It is trained end-to-end through the dynamics model's next-state loss only
(`curio.train.context_trainer`); the linear probe (`curio.eval.probes`) checks afterwards
whether z happens to encode the true properties.

Milestone 4 GATE: a linear probe from z to the true properties must give R^2 clearly above zero
for mass (aim >= 0.8), and conditioning on z must improve rollout error.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from curio.env.scene import MAX_OBJ, OBS_DIM
from curio.models.graph_dynamics import (
    POS_SCALE,
    VEL_SCALE,
    object_edge_features,
    static_edge_features,
)
from curio.train.features import action_features, static_real

FRAME_STRIDE: int = 4
"""Every 4th frame is encoded (25 of 100). Velocity changes are taken over the whole stride, so
an impact between two sampled frames is still visible as a jump."""
IMPULSE_SCALE: float = 500.0
"""N*s: impulses are 100-800, so J / 500 is O(1)."""
DV_SCALE: float = 60.0
"""px/s: gravity alone changes vy by 60 px/s over 4 frames; impacts change it by hundreds."""
GAP_CLIP: float = 2.0
"""Gaps are clipped at 2 * POS_SCALE = 100 px: anything farther cannot be in contact soon."""
W_SCALE: float = 10.0
"""rad/s scale for the angular velocity (rolling vs sliding is friction evidence)."""
FRAME_FEATURES: int = 14
"""12 geometric/velocity features from `_per_frame` + the 2-d velocity change over the stride."""
CONST_FEATURES: int = 13
_NO_GAP: float = 1e6


def _per_frame(
    obs: torch.Tensor, statics: torch.Tensor, real_st: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Per-frame per-object features [N, F, MAX_OBJ, FRAME_FEATURES - 2] for obs [N, T, MAX_OBJ, 8]
    (already sampled, padded rows zeroed); `statics`/`real_st` [N, S, 5]/[N, S], `mask` [N, O].
    """
    n, f = obs.shape[0], obs.shape[1]
    flat = obs.reshape(n * f, MAX_OBJ, OBS_DIM)
    state, size = flat[..., :4], flat[..., OBS_DIM - 1]
    st = statics[:, None].expand(-1, f, -1, -1).reshape(n * f, *statics.shape[1:])
    rs = real_st[:, None].expand(-1, f, -1).reshape(n * f, -1)
    e_os, gap_os = static_edge_features(state, size, st)
    gap_os = torch.where(rs[:, None, :], gap_os, _NO_GAP)
    near_s = gap_os.argmin(-1)  # [n*f, O]
    pick_s = e_os.gather(2, near_s[..., None, None].expand(-1, -1, 1, e_os.shape[-1]))[:, :, 0]
    m = mask[:, None].expand(-1, f, -1).reshape(n * f, MAX_OBJ)
    e_oo = object_edge_features(state, size)
    gap_oo = e_oo[..., 3] * POS_SCALE
    eye = torch.eye(MAX_OBJ, dtype=torch.bool, device=obs.device)
    valid = m[:, :, None] & m[:, None, :] & ~eye
    gap_oo = torch.where(valid, gap_oo, _NO_GAP)
    near_o = gap_oo.argmin(-1)
    pick_o = e_oo.gather(2, near_o[..., None, None].expand(-1, -1, 1, e_oo.shape[-1]))[:, :, 0]
    has_o = valid.any(-1)
    pick_o = torch.where(has_o[..., None], pick_o, 0.0)
    obs_gap_o = torch.where(has_o, pick_o[..., 3], GAP_CLIP)
    feats = torch.stack(
        [
            state[..., 2] / VEL_SCALE,
            state[..., 3] / VEL_SCALE,
            flat[..., 5] / W_SCALE,
            pick_s[..., 3].clamp(-1.0, GAP_CLIP),  # gap to nearest static / POS_SCALE
            pick_s[..., 4],  # its unit normal
            pick_s[..., 5],
            pick_s[..., 6],  # velocity along / across that normal / VEL_SCALE
            pick_s[..., 7],
            obs_gap_o.clamp(-1.0, GAP_CLIP),  # gap to nearest object / POS_SCALE
            pick_o[..., 8],  # closing / tangential relative velocity / VEL_SCALE
            pick_o[..., 9],
            has_o.to(obs.dtype),
        ],
        dim=-1,
    ).reshape(n, f, MAX_OBJ, FRAME_FEATURES - 2)
    return feats


def push_counts(
    experiments_action: torch.Tensor,
    mask: torch.Tensor,
    experiment_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """[B, MAX_OBJ, 3] log1p of (n_pushed, n_unpushed, n_all) per object: the count features
    the encoder's head sees, recomputed without parameters from `experiments_action` [B, E, 3].

    WHY separate: a learned log-mass variance head needs the same counts (how many times an
    object was pushed, and whether an unpushed reference experiment exists, decide how well its
    mass is identified), and `ContextEncoder.forward` does not return them. Same arithmetic as
    the `pushed`, `unpushed` and `counts` lines in `forward`; E = 0 gives zeros.
    """
    b, e = experiments_action.shape[:2]
    dtype = experiments_action.dtype if experiments_action.is_floating_point() else torch.float32
    if e == 0:
        return torch.zeros(b, MAX_OBJ, 3, dtype=dtype, device=experiments_action.device)
    if experiment_mask is None:
        experiment_mask = torch.ones(b, e, dtype=torch.bool, device=experiments_action.device)
    em = experiment_mask.to(torch.bool)
    mask = mask.to(torch.bool)
    act = torch.where(em[..., None], experiments_action, 0.0)
    af = action_features(act.reshape(b * e, 3), dtype).reshape(b, e, MAX_OBJ, 3)
    pushed = af[..., 0] * em[..., None].to(dtype) * mask[:, None, :].to(dtype)
    unpushed = em[..., None].to(dtype) * (1.0 - pushed) * mask[:, None, :].to(dtype)
    n_p = pushed.sum(1)[..., None]
    n_u = unpushed.sum(1)[..., None]
    n_all = em.to(dtype).sum(1)[:, None, None].expand(-1, MAX_OBJ, 1)
    return torch.cat([torch.log1p(n_p), torch.log1p(n_u), torch.log1p(n_all)], dim=-1)


class ContextEncoder(nn.Module):
    """Past experiments of one scene -> z [B, MAX_OBJ, z_dim] (see module docstring).

    Inputs to `forward`:
        experiments_obs     [B, E, T, MAX_OBJ, OBS_DIM]  every past experiment's observations
        experiments_action  [B, E, 3]                    the action that produced each one
        statics             [B, MAX_STATIC, 5]
        mask                [B, MAX_OBJ] bool            real objects
        static_mask         [B, MAX_STATIC] bool         optional
        experiment_mask     [B, E] bool                  optional; lets a batch mix scenes with
                                                         different numbers of experiments
    """

    def __init__(self, z_dim: int = 8, hidden_dim: int = 64, frame_stride: int = FRAME_STRIDE):
        super().__init__()
        if z_dim < 1 or hidden_dim < 1 or frame_stride < 1:
            raise ValueError("z_dim, hidden_dim and frame_stride must be >= 1")
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim
        self.frame_stride = frame_stride
        h = hidden_dim
        self.temporal = nn.Sequential(
            nn.Conv1d(FRAME_FEATURES, h, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(h, h, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.embed = nn.Sequential(
            nn.Linear(2 * h + CONST_FEATURES, h), nn.SiLU(), nn.Linear(h, h), nn.LayerNorm(h)
        )
        self.interact = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, h))
        self.head = nn.Sequential(
            nn.Linear(2 * h + 3, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, z_dim)
        )
        self.prior_z = nn.Parameter(torch.zeros(z_dim))

    def hparams(self) -> dict[str, Any]:
        """Constructor kwargs: enough to rebuild the module from a checkpoint."""
        return {
            "z_dim": self.z_dim,
            "hidden_dim": self.hidden_dim,
            "frame_stride": self.frame_stride,
        }

    def prior(self, batch_size: int) -> torch.Tensor:
        """The learned prior z [batch_size, MAX_OBJ, z_dim] used when no experiment exists
        (same vector in every slot; callers zero padded slots, as `forward` does)."""
        return self.prior_z[None, None, :].expand(batch_size, MAX_OBJ, -1)

    def forward(
        self,
        experiments_obs: torch.Tensor,
        experiments_action: torch.Tensor,
        statics: torch.Tensor,
        mask: torch.Tensor,
        static_mask: torch.Tensor | None = None,
        experiment_mask: torch.Tensor | None = None,
        frame_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """z [B, MAX_OBJ, z_dim]; equals `prior(B)` on real objects when no experiment is
        present (E = 0 or all masked). Padded slots are 0.

        `frame_feats` [B, E, F, MAX_OBJ, FRAME_FEATURES] may hold `frame_features(...)` computed
        in advance (they have no parameters, so a trainer can cache them for a whole split); then
        only frame 0 of `experiments_obs` is read and it may be passed as [B, E, 1, MAX_OBJ, 8].
        """
        if experiments_obs.ndim != 5 or experiments_obs.shape[3:] != (MAX_OBJ, OBS_DIM):
            raise ValueError(
                f"experiments_obs must be [B, E, T, {MAX_OBJ}, {OBS_DIM}], "
                f"got {tuple(experiments_obs.shape)}"
            )
        b, e, t_len = experiments_obs.shape[:3]
        mask = mask.to(torch.bool)
        prior = torch.where(mask[..., None], self.prior(b), 0.0)
        if e == 0 or t_len == 0:
            return prior
        if experiment_mask is None:
            experiment_mask = torch.ones(b, e, dtype=torch.bool, device=experiments_obs.device)
        em = experiment_mask.to(torch.bool)
        if not bool(em.any()):
            return prior

        # Zero everything that must not count BEFORE any arithmetic: masked experiments and
        # padded objects can then hold any garbage (even NaN) without reaching z.
        keep = em[:, :, None, None, None] & mask[:, None, None, :, None]
        obs = torch.where(keep, experiments_obs, 0.0)
        act = torch.where(em[..., None], experiments_action, 0.0)
        real_st = static_real(statics, static_mask)
        statics = torch.where(real_st[..., None], statics, 0.0)

        # Per-experiment constants: pushed flag, impulse, frame-0 velocity, inverse-mass evidence.
        af = action_features(act.reshape(b * e, 3)).reshape(b, e, MAX_OBJ, 3)
        pushed = af[..., 0] * em[..., None].to(obs.dtype) * mask[:, None, :].to(obs.dtype)
        jvec = af[..., 1:3]  # [B, E, O, 2], 0 where not pushed
        v0 = obs[:, :, 0, :, 2:4]
        unpushed = em[..., None].to(obs.dtype) * (1.0 - pushed) * mask[:, None, :].to(obs.dtype)
        n_ref = unpushed.sum(1)  # [B, O]
        v_ref = (v0 * unpushed[..., None]).sum(1) / n_ref.clamp(min=1.0)[..., None]
        dv0 = v0 - v_ref[:, None]
        j2 = jvec.square().sum(-1).clamp(min=1e-6)
        inv_m = (dv0 * jvec).sum(-1) / j2 * pushed  # = 1/m with a correct reference
        perp = (dv0[..., 0] * jvec[..., 1] - dv0[..., 1] * jvec[..., 0]) / j2 * pushed
        has_ref = (n_ref > 0).to(obs.dtype)[:, None].expand(-1, e, -1)
        first = obs[:, :, 0]
        consts = torch.cat(
            [
                pushed[..., None],
                jvec / IMPULSE_SCALE,
                (j2.sqrt() * pushed / IMPULSE_SCALE)[..., None],
                first[..., 6:7],
                first[..., 7:8] / 30.0,
                v0 / VEL_SCALE,
                dv0 / VEL_SCALE,
                inv_m[..., None],
                perp[..., None],
                has_ref[..., None],
            ],
            dim=-1,
        )  # [B, E, O, CONST_FEATURES]

        if frame_feats is None:
            pf = self.frame_features(obs, statics, mask, static_mask)
        else:
            pf = torch.where(keep[:, :, :1], frame_feats, 0.0)
        n_f = pf.shape[2]
        seq = pf.permute(0, 1, 3, 4, 2).reshape(b * e * MAX_OBJ, FRAME_FEATURES, n_f)
        hseq = self.temporal(seq)
        pooled = torch.cat([hseq.mean(-1), hseq.amax(-1)], dim=-1).reshape(b, e, MAX_OBJ, -1)
        emb = self.embed(torch.cat([pooled, consts], dim=-1))  # [B, E, O, H]

        # One DeepSets round within each experiment over the OTHER real objects.
        valid = (em[:, :, None] & mask[:, None, :]).to(emb.dtype)[..., None]
        emb = emb * valid
        others = emb.sum(2, keepdim=True) - emb
        emb = (emb + self.interact(torch.cat([emb, others], dim=-1))) * valid

        # Count-aware, order-invariant pooling over experiments, pushed vs not pushed.
        w_p = pushed[..., None]
        w_u = unpushed[..., None]
        n_p = w_p.sum(1)
        n_u = w_u.sum(1)
        mean_p = (emb * w_p).sum(1) / n_p.clamp(min=1.0)
        mean_u = (emb * w_u).sum(1) / n_u.clamp(min=1.0)
        n_all = em.to(emb.dtype).sum(1)[:, None, None].expand(-1, MAX_OBJ, 1)
        counts = torch.cat([torch.log1p(n_p), torch.log1p(n_u), torch.log1p(n_all)], dim=-1)
        z = self.prior(b) + self.head(torch.cat([mean_p, mean_u, counts], dim=-1))
        has_ctx = em.any(1)[:, None, None] & mask[..., None]
        return torch.where(has_ctx, z, prior)

    def frame_features(
        self,
        experiments_obs: torch.Tensor,
        statics: torch.Tensor,
        mask: torch.Tensor,
        static_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Parameter-free per-frame features [B, E, F, MAX_OBJ, FRAME_FEATURES] on every
        `frame_stride`-th frame: `_per_frame` plus the velocity change over the stride."""
        b, e, t_len = experiments_obs.shape[:3]
        mask = mask.to(torch.bool)
        obs = torch.where(mask[:, None, None, :, None], experiments_obs, 0.0)
        real_st = static_real(statics, static_mask)
        statics = torch.where(real_st[..., None], statics, 0.0)
        idx = torch.arange(0, t_len, self.frame_stride, device=obs.device)
        nxt = (idx + self.frame_stride).clamp(max=t_len - 1)
        samp = obs[:, :, idx].reshape(b * e, len(idx), MAX_OBJ, OBS_DIM)
        st_e = statics[:, None].expand(-1, e, -1, -1).reshape(b * e, *statics.shape[1:])
        rs_e = real_st[:, None].expand(-1, e, -1).reshape(b * e, -1)
        m_e = mask[:, None].expand(-1, e, -1).reshape(b * e, MAX_OBJ)
        pf = _per_frame(samp, st_e, rs_e, m_e)
        dv = (obs[:, :, nxt, :, 2:4] - obs[:, :, idx, :, 2:4]).reshape(b * e, len(idx), MAX_OBJ, 2)
        pf = torch.cat([pf, dv / DV_SCALE], dim=-1)
        return pf.reshape(b, e, len(idx), MAX_OBJ, FRAME_FEATURES)

    def posterior(
        self,
        experiments_obs: torch.Tensor,
        experiments_action: torch.Tensor,
        statics: torch.Tensor,
        mask: torch.Tensor,
        static_mask: torch.Tensor | None = None,
        experiment_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(mean, std) of z. Not implemented: the encoder is a point estimate trained only on
        next-state loss, which gives no calibrated per-object std. Milestone 5 takes the
        uncertainty from the spread of an ensemble of encoders instead."""
        raise NotImplementedError(
            "ContextEncoder.posterior is Milestone 5 (uncertainty from an ensemble's spread)"
        )
