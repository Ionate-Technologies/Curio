"""Context encoder + z-conditioned graph dynamics as ONE module (Milestone 4).

WHY one module: the encoder and the dynamics model are trained jointly and are meaningless
apart (z has no units; only the dynamics model that was trained with it can read it). Bundling
them makes one checkpoint (`curio.train.trainer.save_checkpoint` stores both state dicts under
`encoder.` / `dynamics.` and the kwargs of both), and keeps the plain dynamics contract: called
without `z`, the model uses the encoder's learned prior, so `TorchPredictor`, the eval runner
and the trainer's `validate` work on it unchanged ("no context" = prior z).

Public API for the active loop:

    model, _ = load_checkpoint("runs/ctx/best.pt")            # LatentDynamics, eval mode
    z = model.infer_z_from_experiments(experiment_view(...))   # [1, MAX_OBJ, z_dim]
    z0 = model.prior_z(mask)                                   # no experiment yet
    states = model.rollout(obs_history, statics, action, n_steps, mask, static_mask, z=z)
    # from the PRE-impulse scene state (needs a checkpoint with impulse_head=True):
    post, states = model.predict_experiment(pre_obs, statics, action, n_steps, mask, static_mask, z)
    mass = model.mass_estimate(z, obs)                         # [B, MAX_OBJ] believed mass
    # with logmass_var_head=True: each member's own predictive distribution of log-mass
    mean_logm, var_logm = model.logmass_dist(z, obs, push_counts(actions, mask))  # [B, O] each

Impulse-response head (`impulse_head=True`). Frame 0 of every experiment is recorded AFTER the
impulse, so the plain dynamics model never has to know a mass: the pushed object's launch
velocity is handed to it. The active loop, however, must predict a CANDIDATE action's outcome
from the scene's pre-impulse state, which needs the believed mass: an impulse J at the centre
of mass changes the velocity by exactly J / m and leaves position and angular velocity alone.
The head predicts `inv_mass = exp(w . [z, shape, size/30] + b)`: positive by construction, and
log-mass is exactly linear in z (the linear-probe gate reads z linearly). `apply_impulse` turns
a pre-impulse frame into the post-impulse frame 0 with it; `predict_experiment` then rolls out.
It is trained label-free by `curio.train.context_trainer` on the observed launch velocity of
target experiments. Ensembles: M models trained with different seeds give M mass estimates
(and M predicted trajectories) per object; their spread is the uncertainty signal Milestone 5
needs, at M times the cost, with no change to this module.

Learned log-mass variance head (`logmass_var_head=True`, needs the impulse head). The point
head above is a regressor: on an object that was never pushed every member reads the same
population-average mass, so the across-member spread is ~0 exactly where the error is largest.
This head gives each member its OWN predictive distribution of log-mass, N(-ell, s^2), from
[z, shape, size, log1p(times pushed), has-reference] (`logmass_count_features`). It
is trained label-free (`context_trainer.logmass_nll`) by the Gaussian likelihood of the
observed launch-velocity change of held-out target experiments,
y = log((dv_obs . J) / |J|^2) = -log m. Both its inputs z and the point head's mean are
DETACHED, and it is trained on frozen members (`context.var_only`), so it never changes z,
`inv_mass`, `mass_estimate` or any prediction: old strategies give identical numbers on a
checkpoint with the head. `ell` = the point head's log inverse mass plus a learned offset (the
relative-error loss biases the point head's mean on unidentified objects); the log-variance is
squashed into [LV_MIN, LV_MAX] so it can neither collapse nor explode.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from curio.env.scene import MAX_OBJ, OBS_DIM
from curio.models.base import rollout_states
from curio.models.context_encoder import ContextEncoder
from curio.models.graph_dynamics import GraphDynamics
from curio.train.features import action_features

LV_MIN: float = math.log(1e-4)
"""Smallest log-variance of log-mass (std 0.01, the old engine's `noise_floor`): the
measurement itself is ~1e-7 relative, so this floor is only for numerical safety."""
LV_MAX: float = math.log(4.0)
"""Largest log-variance of log-mass (std 2.0, mass off by a factor e^2 at one std): far wider
than any mass range seen, so the bound never decides what an unpushed object gets."""
LOGMASS_COUNT_FEATURES: int = 2
"""(log1p n_pushed, 1[n_unpushed > 0]) per object, from `context_encoder.push_counts`.

WHY not all three counts: how well a mass is identified depends on how often the object was
pushed and on whether an unpushed reference experiment exists (pre-impulse velocities agree to
~1e-5, so only its presence matters). The total experiment count carries nothing more, and with
it the head's never-pushed width drifted with the context size (std 0.36 at b=2, 0.47 at b=10)
while the real error stayed flat at ~0.40."""


def logmass_count_features(counts: torch.Tensor) -> torch.Tensor:
    """[..., 2] head inputs (log1p n_pushed, has-reference) from `push_counts` [..., 3]."""
    return torch.cat([counts[..., 0:1], (counts[..., 1:2] > 0).to(counts.dtype)], dim=-1)


class LatentDynamics(nn.Module):
    """`ContextEncoder` + `GraphDynamics(z_dim=encoder.z_dim)`.

    Exposes `features`, `normalizer` and `hparams()` of the dynamics model, so the generic
    trainer utilities (windows, validation, checkpoints) accept it.
    """

    def __init__(
        self,
        dynamics: Mapping[str, Any] | None = None,
        encoder: Mapping[str, Any] | None = None,
        impulse_head: bool = False,
        logmass_var_head: bool = False,
    ) -> None:
        super().__init__()
        enc_kw = dict(encoder or {})
        dyn_kw = dict(dynamics or {})
        self.encoder = ContextEncoder(**enc_kw)
        dyn_kw["z_dim"] = self.encoder.z_dim
        self.dynamics = GraphDynamics(**dyn_kw)
        self.features = self.dynamics.features
        self.normalizer = self.dynamics.normalizer
        self.impulse_head = bool(impulse_head)
        if self.impulse_head:
            # Zero init: every object starts at inv_mass = 1 (mass 1, the geometric middle of
            # the train range 0.5-2), and z can only move it by learning to.
            self.inv_mass_head = nn.Linear(self.encoder.z_dim + 2, 1)
            nn.init.zeros_(self.inv_mass_head.weight)
            nn.init.zeros_(self.inv_mass_head.bias)
        self.logmass_var_head = bool(logmass_var_head)
        if self.logmass_var_head:
            if not self.impulse_head:
                raise ValueError("logmass_var_head=True needs impulse_head=True")
            # Zero-init last layer: offset 0 (mean = the point head) and log-variance at the
            # midpoint of [LV_MIN, LV_MAX] (std ~0.14), neither the prior nor small, so any
            # move toward wide (unpushed) or narrow (pushed) is learned.
            self.logmass_var_net = nn.Sequential(
                nn.Linear(self.encoder.z_dim + 2 + LOGMASS_COUNT_FEATURES, 32),
                nn.SiLU(),
                nn.Linear(32, 2),
            )
            nn.init.zeros_(self.logmass_var_net[2].weight)
            nn.init.zeros_(self.logmass_var_net[2].bias)

    @property
    def z_dim(self) -> int:
        return self.encoder.z_dim

    def hparams(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "dynamics": self.dynamics.hparams(),
            "encoder": self.encoder.hparams(),
        }
        if self.impulse_head:  # omitted when False so old checkpoints' kwargs stay identical
            out["impulse_head"] = True
        if self.logmass_var_head:  # same: omitted when False
            out["logmass_var_head"] = True
        return out

    def log_inv_mass(self, z: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Log inverse mass [B, MAX_OBJ] (clamped to [-6, 6]) from z [B, MAX_OBJ, z_dim] and the
        observable shape and size in `obs` [B, MAX_OBJ, 8] (any frame: they never change)."""
        if not self.impulse_head:
            raise RuntimeError("this checkpoint has no impulse-response head (impulse_head=False)")
        x = torch.cat([z, obs[..., 6:7], obs[..., 7:8] / 30.0], dim=-1)
        return self.inv_mass_head(x).squeeze(-1).clamp(-6.0, 6.0)

    def inv_mass(self, z: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Positive inverse mass [B, MAX_OBJ] = exp(`log_inv_mass`)."""
        return torch.exp(self.log_inv_mass(z, obs))

    def logmass_head(
        self,
        z: torch.Tensor,
        obs: torch.Tensor,
        counts: torch.Tensor,
        mean_offset: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(ell [B, O], log_var [B, O]): mean of log INVERSE mass and log-variance of log-mass.

        `counts` [B, O, 3] = `push_counts(...)` of the experiments z was inferred from. z and the
        point head's output are detached: the NLL trains this head only. `mean_offset=False`
        drops the learned offset (mean = the point head; the variance then absorbs its bias).
        """
        if not self.logmass_var_head:
            raise RuntimeError(
                "this checkpoint has no learned log-mass variance head (logmass_var_head=False)"
            )
        feats = logmass_count_features(counts.to(z.dtype))
        x = torch.cat([z.detach(), obs[..., 6:7], obs[..., 7:8] / 30.0, feats], dim=-1)
        raw = self.logmass_var_net(x)
        offset = raw[..., 0] if mean_offset else raw[..., 0] * 0.0
        ell = (self.log_inv_mass(z, obs).detach() + offset).clamp(-6.0, 6.0)
        log_var = LV_MIN + (LV_MAX - LV_MIN) * torch.sigmoid(raw[..., 1])
        return ell, log_var

    def logmass_dist(
        self, z: torch.Tensor, obs: torch.Tensor, counts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(mean, variance) of log-mass [B, O] under this member's learned predictive Gaussian.
        log m = -log(1/m), so the variance of log inverse mass is the variance of log-mass."""
        ell, log_var = self.logmass_head(z, obs, counts)
        return -ell, torch.exp(log_var)

    def mass_estimate(self, z: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Believed mass [B, MAX_OBJ] = 1 / inv_mass (meaningless on padded slots)."""
        return 1.0 / self.inv_mass(z, obs)

    def apply_impulse(
        self, pre_obs: torch.Tensor, action: torch.Tensor, z: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Post-impulse frame [B, MAX_OBJ, 8] from the pre-impulse frame: the pushed object's
        velocity becomes v_pre + J * inv_mass; everything else (positions, angles, angular
        velocity, other objects, padded slots) is unchanged."""
        af = action_features(action, pre_obs.dtype)  # (pushed, Jx, Jy) per slot
        pushed = af[..., 0] * mask.to(pre_obs.dtype)
        dv = af[..., 1:3] * (self.inv_mass(z, pre_obs) * pushed)[..., None]
        return torch.cat([pre_obs[..., :2], pre_obs[..., 2:4] + dv, pre_obs[..., 4:]], dim=-1)

    def predict_experiment(
        self,
        pre_obs: torch.Tensor,
        statics: torch.Tensor,
        action: torch.Tensor,
        n_steps: int,
        mask: torch.Tensor,
        static_mask: torch.Tensor | None,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(predicted post-impulse frame 0 [B, MAX_OBJ, 8], states [B, n_steps, MAX_OBJ, 4] for
        frames 1..n_steps) of a candidate `action` applied to the pre-impulse frame `pre_obs`.
        History before frame 0 repeats frame 0, as in training and eval."""
        post = self.apply_impulse(pre_obs, action, z, mask)
        hist = post[:, None].expand(-1, self.features.history, -1, -1)
        return post, self.rollout(hist, statics, action, n_steps, mask, static_mask, z)

    def prior_z(self, mask: torch.Tensor) -> torch.Tensor:
        """Prior z [B, MAX_OBJ, z_dim] for a batch with object mask [B, MAX_OBJ] (0 on padding)."""
        return torch.where(mask.to(torch.bool)[..., None], self.encoder.prior(mask.shape[0]), 0.0)

    def infer_z(
        self,
        experiments_obs: torch.Tensor,
        experiments_action: torch.Tensor,
        statics: torch.Tensor,
        mask: torch.Tensor,
        static_mask: torch.Tensor | None = None,
        experiment_mask: torch.Tensor | None = None,
        frame_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """z [B, MAX_OBJ, z_dim] from past experiments (see `ContextEncoder.forward`)."""
        return self.encoder(
            experiments_obs,
            experiments_action,
            statics,
            mask,
            static_mask,
            experiment_mask,
            frame_feats,
        )

    @torch.no_grad()
    def infer_z_from_experiments(
        self, experiments: Sequence[Mapping[str, np.ndarray]]
    ) -> torch.Tensor:
        """z [1, MAX_OBJ, z_dim] for ONE scene from a list of experiment dicts in the format of
        `curio.data.multi.experiment_view` (`obs [T,6,8]`, `action [3]`, `mask`, `statics`,
        `static_mask`). An empty list raises: the scene's mask lives in the experiment dicts, so
        a scene with no experiment yet takes `prior_z(mask)` instead."""
        if len(experiments) == 0:
            raise ValueError("no experiments: use prior_z(mask) for a scene without context")
        obs = torch.as_tensor(np.stack([np.asarray(x["obs"], np.float32) for x in experiments]))
        act = torch.as_tensor(np.stack([np.asarray(x["action"], np.float32) for x in experiments]))
        first = experiments[0]
        mask = torch.as_tensor(np.asarray(first["mask"], bool))[None]
        statics = torch.as_tensor(np.asarray(first["statics"], np.float32))[None]
        static_mask = torch.as_tensor(np.asarray(first["static_mask"], bool))[None]
        if obs.ndim != 4 or obs.shape[2:] != (MAX_OBJ, OBS_DIM):
            raise ValueError(f"experiment obs must be [T, {MAX_OBJ}, {OBS_DIM}]")
        return self.encoder(obs[None], act[None], statics, mask, static_mask)

    def forward(
        self,
        obs_history: torch.Tensor,
        statics: torch.Tensor,
        action: torch.Tensor,
        mask: torch.Tensor | None = None,
        static_mask: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Deltas [B, MAX_OBJ, 4] (the `curio.models.base` contract); `z=None` uses the prior."""
        if z is None:
            keep = mask if mask is not None else obs_history[:, -1, :, OBS_DIM - 1] > 0.0
            z = self.prior_z(keep)
        return self.dynamics(obs_history, statics, action, mask, static_mask, z=z)

    def rollout(
        self,
        obs_history: torch.Tensor,
        statics: torch.Tensor,
        action: torch.Tensor,
        n_steps: int,
        mask: torch.Tensor | None = None,
        static_mask: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predicted states [B, n_steps, MAX_OBJ, 4] for a (candidate) action given z
        (`curio.models.base.rollout_states`; wrap in `torch.no_grad()` for inference)."""
        if z is None:
            keep = mask if mask is not None else obs_history[:, -1, :, OBS_DIM - 1] > 0.0
            z = self.prior_z(keep)
        return rollout_states(
            self.dynamics, obs_history, statics, action, n_steps, mask, static_mask, z
        )


def warm_start_dynamics(model: LatentDynamics, state_dict: Mapping[str, torch.Tensor]) -> list[str]:
    """Copy a no-z `GraphDynamics` state dict into `model.dynamics`; returns the copied keys.

    The node encoder's first layer gains `z_dim` input columns: the old columns are copied and
    the new ones ZEROED, so at step 0 the model computes exactly the old model's function and z
    can only change it by learning to. Normaliser buffers come along with the weights.
    """
    own = model.dynamics.state_dict()
    copied: list[str] = []
    for key, val in state_dict.items():
        if key not in own:
            continue
        tgt = own[key]
        if tgt.shape == val.shape:
            tgt.copy_(val)
        elif key == "node_enc.0.weight" and tgt.shape[0] == val.shape[0]:
            n_old = val.shape[1]
            tgt.zero_()
            tgt[:, :n_old].copy_(val)
        else:
            raise ValueError(f"cannot warm-start {key}: {tuple(val.shape)} -> {tuple(tgt.shape)}")
        copied.append(key)
    model.dynamics.load_state_dict(own)
    return copied
