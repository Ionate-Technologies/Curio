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
    inputs = logmass_inputs(experiments_obs, actions, mask)   # counts + measurement quality
    mean_logm, var_logm = model.logmass_dist(z, obs, inputs)  # [B, O] each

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
[z, shape, size, log1p(times pushed), has-reference] (`logmass_count_features`) and, with
`logmass_features="quality"`, how well each object was measured (`LOGMASS_QUALITY_FEATURES`).
WHY the second set: with counts only, the head knew how often an object was pushed but could
not tell apart two objects pushed equally often (scripts/check_logmass_var.py). On the five
members it improves every member's validation NLL and puts each one ahead of its own
push-count lookup table, and so does the ensemble when both go through the same total-variance
rule (results/active_learned/logmass_check.json). A lookup fitted directly on the mixture mean's
residuals still scores better, because that rule double counts member disagreement for a
noise-free target (see `ensemble_mean_error_var` in that script). Checkpoints without
the `logmass_features` kwarg are "counts" heads and load unchanged. It is trained label-free
(`context_trainer.logmass_nll`) by the Gaussian likelihood of the observed launch-velocity
change of held-out target experiments,
y = log((dv_obs . J) / |J|^2) = -log m. Both its inputs z and the point head's mean are
DETACHED, and it is trained on frozen members (`context.var_only`), so it never changes z,
`inv_mass`, `mass_estimate` or any prediction: old strategies give identical numbers on a
checkpoint with the head. `ell` = the point head's log inverse mass plus a learned offset (the
relative-error loss biases the point head's mean on unidentified objects); the log-variance is
squashed into [LV_MIN, LV_MAX] so it can neither collapse nor explode.

Mass-evidence path (`mass_evidence=True`, needs the impulse head). The encoder is handed the
exact per-push evidence for inverse mass, (v0 - v_ref) . J / |J|^2, but it reaches the linear
head only through MLPs and a LayerNorm, whose output is bounded. In range that is harmless; out
of range it saturates: on masses 3-5 (train 0.5-2) every object read 2.0-2.65, log-slope 0.16
against 1.01 in range, ~40% error, while the dynamics given the right launch mass were fine
(scripts/diagnose_ood_mass.py, results/active_learned/ood_mass_diagnosis.json). So the same
evidence, pooled per object WITHOUT parameters (`mass_evidence`), is appended to z as
`MASS_EVIDENCE_FEATURES` extra columns and `log_inv_mass` adds a learned linear map of them
(`evidence_head`, no bias) to the head's output. Beyond the trained range the readout then
continues linearly in log space with the slope it learned; an object never pushed has all-zero
columns and reads exactly what the head says (the prior behaviour). The weights are learned
from the launch loss like the head; nothing replaces the readout by the formula, so a member
can still be wrong (e.g. a push without a reference velocity is biased, which the has-reference
column lets it learn). The dynamics read only `latent(z)` (the encoder's columns); the
variance head reads the whole augmented z, so it sees the evidence too. Old checkpoints have
no `mass_evidence` kwarg and load unchanged (`belief_dim == z_dim`).

The gain on log r_bar is initialised by `evidence_gain_init`. At 0 the model computes exactly
the old readout at step 0, but then the head on z, which fits the train range just as well,
takes most of the job: in a pilot (seed 11, stage 3, 2000 steps) the gain ended at 0.27, and
the out-of-range slope would be about that. Started at 1 (the unit slope the evidence has by
definition, r = 1/m) it stayed at 0.995 and in-range validation was better too (median launch
error 0.014 against 0.034, rollout error 7.28 against 7.33 px; old member 0.035, 7.34). So the
runs/ens_skip members start at 1 (`scripts/train_ensemble_member.py --mass-evidence`); the
choice used in-range validation only. Note what that means: at step 0 (gain 1, zero head) the
readout IS the formula, and its median launch error was 8e-8; training moved it to 0.014-0.018
in the five members (on pushed objects the head-on-z term adds ~0.015-0.02 of log-mass spread
uncorrelated with the true mass). So the unit slope was given, not discovered, and the trained
readout is the formula plus a small learned error.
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
from curio.models.context_encoder import ContextEncoder, push_counts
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


LOGMASS_FEATURE_SETS: tuple[str, ...] = ("counts", "quality")
"""Input sets of the log-mass variance head. "counts" (the first stage-4 heads): z, shape, size
and `logmass_count_features`. "quality": the same plus `LOGMASS_QUALITY_FEATURES` measurement
quality features from `logmass_inputs`."""
LOGMASS_QUALITY_FEATURES: int = 6
"""Per object, from its context experiments (all observable; none is a measured mass):

0. mean log(|J| / IMPULSE_SCALE) over its pushes. WHY: without an unpushed reference the
   encoder takes the pre-impulse velocity as 0, so its inverse-mass evidence is off by
   v_pre . J / |J|^2; a harder push makes that relative error smaller.
1. mean log1p(|dv_perp| / |dv_par|) over its pushes, dv = v0 - v_ref split along and across J.
   WHY: an impulse at the centre of mass changes velocity only along J, so any velocity change
   across J is a reference error made visible (exactly 0 with a correct reference).
2. std over its pushes of the per-push log evidence log((dv . J) / |J|^2). WHY: every push of
   one object measures the same mass, so a spread is direct evidence of a bad reference.
3. fraction of its pushed experiments in which it came within `PROXIMITY_GAP` of another
   object, and
4. the same over its unpushed experiments. Both come from observed positions and sizes
   (`experiment_proximity`), never from the engine's `contacts` flags, which are labels.
   WHY: the encoder also reads the whole trajectory, and a collision mixes the other object's
   mass into what it sees (feature 3: a pushed object that hit something; feature 4: an
   unpushed one that was hit carries some momentum evidence of its own).
5. log of the number of real objects in the scene. WHY: the encoder pools over the other
   objects (one DeepSets round), so crowded scenes give it more to confuse.

Features 0-2 are differences or scale-free ratios of the launch, and |J| alone carries no mass,
so the head is told how WELL each object was measured, never the value it measured: it can only
widen or narrow its member's belief, not replace the mean the member's predictions use."""
PROXIMITY_GAP: float = 2.0
"""px: surface gap below which two objects count as touching (`experiment_proximity`)."""
_IMPULSE_SCALE: float = 500.0  # same as context_encoder.IMPULSE_SCALE (impulses are 100-800)


def experiment_proximity(experiments_obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """[B, E, MAX_OBJ] bool: the object came within `PROXIMITY_GAP` of another real object in any
    frame of the experiment (`experiments_obs` [B, E, T, MAX_OBJ, 8], `mask` [B, MAX_OBJ]).
    Parameter-free and per experiment, so a trainer can compute it once for a whole split. The
    gap treats every object as a disc of its observed size, which is exact for circles and
    errs toward "touching" for boxes."""
    b, e, t = experiments_obs.shape[:3]
    mask = mask.to(torch.bool)
    pos = experiments_obs[..., 0:2]
    size = experiments_obs[..., 7]
    dist = torch.linalg.vector_norm(pos[..., :, None, :] - pos[..., None, :, :], dim=-1)
    gap = dist - size[..., :, None] - size[..., None, :]  # [B, E, T, O, O]
    pair = mask[:, :, None] & mask[:, None, :] & ~torch.eye(MAX_OBJ, dtype=torch.bool)
    touch = (gap < PROXIMITY_GAP) & pair[:, None, None]
    return touch.any(-1).any(2) & mask[:, None, :]


def logmass_inputs(
    experiments_obs: torch.Tensor,
    experiments_action: torch.Tensor,
    mask: torch.Tensor,
    experiment_mask: torch.Tensor | None = None,
    proximity: torch.Tensor | None = None,
) -> torch.Tensor:
    """[B, MAX_OBJ, 3 + LOGMASS_QUALITY_FEATURES]: `push_counts` followed by the quality features
    (see `LOGMASS_QUALITY_FEATURES`) of the context experiments `experiments_obs`
    [B, E, T, MAX_OBJ, 8] (only frame 0 is read when `proximity` [B, E, MAX_OBJ] is given) and
    `experiments_action` [B, E, 3]. Every head accepts it ("counts" heads read the first 3).

    The reference velocity is the encoder's: the mean frame-0 velocity over the object's
    unpushed context experiments, 0 when there is none. E = 0 gives counts 0 and features 0.
    """
    b, e = experiments_action.shape[:2]
    counts = push_counts(experiments_action, mask, experiment_mask)
    dtype = counts.dtype
    mask = mask.to(torch.bool)
    n_obj = mask.to(dtype).sum(1, keepdim=True).clamp(min=1.0)
    log_n = torch.log(n_obj).expand(-1, MAX_OBJ) * mask.to(dtype)
    if e == 0:
        q = torch.zeros(b, MAX_OBJ, LOGMASS_QUALITY_FEATURES, dtype=dtype)
        q[..., 5] = log_n
        return torch.cat([counts, q], dim=-1)
    if experiment_mask is None:
        experiment_mask = torch.ones(b, e, dtype=torch.bool)
    em = experiment_mask.to(torch.bool)
    keep = em[..., None] & mask[:, None, :]  # [B, E, O]
    act = torch.where(em[..., None], experiments_action, 0.0)
    af = action_features(act.reshape(b * e, 3), dtype).reshape(b, e, MAX_OBJ, 3)
    pushed = af[..., 0] * keep.to(dtype)
    unpushed = keep.to(dtype) * (1.0 - pushed)
    jvec = af[..., 1:3]
    v0 = torch.where(keep[..., None], experiments_obs[:, :, 0, :, 2:4].to(dtype), 0.0)
    n_u = unpushed.sum(1)
    v_ref = (v0 * unpushed[..., None]).sum(1) / n_u.clamp(min=1.0)[..., None]
    dv = v0 - v_ref[:, None]
    j2 = jvec.square().sum(-1).clamp(min=1e-6)
    par = (dv * jvec).sum(-1) / j2.sqrt()  # px/s along J
    perp = (dv[..., 0] * jvec[..., 1] - dv[..., 1] * jvec[..., 0]) / j2.sqrt()
    n_p = pushed.sum(1)
    inv_np = 1.0 / n_p.clamp(min=1.0)
    log_j = (torch.log(j2.sqrt() / _IMPULSE_SCALE) * pushed).sum(1) * inv_np
    mis = (torch.log1p(perp.abs() / par.abs().clamp(min=1e-3)) * pushed).sum(1) * inv_np
    ev = torch.log((par / j2.sqrt()).clamp(min=1e-3))  # per-push log inverse-mass evidence
    ev_mean = (ev * pushed).sum(1) * inv_np
    ev_var = ((ev - ev_mean[:, None]).square() * pushed).sum(1) * inv_np
    spread = torch.sqrt(ev_var + 1e-12) * (n_p > 1.5).to(dtype)
    if proximity is None:
        proximity = experiment_proximity(experiments_obs, mask)
    touch = proximity.to(dtype) * keep.to(dtype)
    hit_p = (touch * pushed).sum(1) * inv_np
    hit_u = (touch * unpushed).sum(1) / n_u.clamp(min=1.0)
    q = torch.stack([log_j, mis, spread, hit_p, hit_u, log_n], dim=-1) * mask[..., None].to(dtype)
    return torch.cat([counts, q], dim=-1)


MASS_EVIDENCE_FEATURES: int = 4
"""Columns `mass_evidence` appends to z when `LatentDynamics(mass_evidence=True)`:

0. log r_bar where r_bar is the mean over the object's context pushes of the encoder's own
   inverse-mass evidence (v0 - v_ref) . J / |J|^2 (= 1/m exactly with a correct reference);
   0 for an object never pushed.
1. has_ev: 1 if the object was pushed at least once in the context.
2. has_ev * has_ref: an unpushed context experiment supplied its reference velocity (without
   one the reference is taken as 0 and r_bar is off by v_pre . J / |J|^2).
3. log1p(number of pushes).

All four come from frame-0 velocities and the actions, the same observables the encoder reads;
none is a hidden property or a simulator label."""
MIN_INV_MASS_EVIDENCE: float = 1e-2
"""Floor on r_bar before the log (mass 100, 20x the heaviest mass ever generated): a bad
reference can make r_bar <= 0, and the log must stay finite."""


def mass_evidence(
    experiments_obs: torch.Tensor,
    experiments_action: torch.Tensor,
    mask: torch.Tensor,
    experiment_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """[B, MAX_OBJ, MASS_EVIDENCE_FEATURES] pooled log inverse-mass evidence per object (see
    `MASS_EVIDENCE_FEATURES`) from the context experiments `experiments_obs` [B, E, T, O, 8]
    (only frame 0 is read) and `experiments_action` [B, E, 3]. Padded slots and E = 0 give 0.

    WHY outside the encoder's network: the encoder already receives this per-push evidence, but
    only through MLPs and a LayerNorm whose output is bounded, so its linear mass readout can only
    reproduce masses it was trained on (0.5-2): every mass of 3-5 came out as 2.0-2.65
    (scripts/diagnose_ood_mass.py). Pooled here without parameters, the evidence reaches the
    readout as a number that keeps growing with 1/m. The pooled value is the mean of r (not of
    log r) because the measurement noise (a wrong reference velocity) is additive in r.
    """
    b, e = experiments_action.shape[:2]
    dtype = experiments_obs.dtype if experiments_obs.is_floating_point() else torch.float32
    if e == 0 or experiments_obs.shape[2] == 0:
        return torch.zeros(b, MAX_OBJ, MASS_EVIDENCE_FEATURES, dtype=dtype)
    if experiment_mask is None:
        experiment_mask = torch.ones(b, e, dtype=torch.bool)
    em = experiment_mask.to(torch.bool)
    mask = mask.to(torch.bool)
    keep = em[..., None] & mask[:, None, :]  # [B, E, O]
    act = torch.where(em[..., None], experiments_action, 0.0)
    af = action_features(act.reshape(b * e, 3), dtype).reshape(b, e, MAX_OBJ, 3)
    pushed = af[..., 0] * keep.to(dtype)
    unpushed = keep.to(dtype) * (1.0 - pushed)
    jvec = af[..., 1:3]
    v0 = torch.where(keep[..., None], experiments_obs[:, :, 0, :, 2:4].to(dtype), 0.0)
    n_u = unpushed.sum(1)
    v_ref = (v0 * unpushed[..., None]).sum(1) / n_u.clamp(min=1.0)[..., None]
    j2 = jvec.square().sum(-1).clamp(min=1e-6)
    r = ((v0 - v_ref[:, None]) * jvec).sum(-1) / j2  # per-push inverse-mass evidence
    n_p = pushed.sum(1)
    has = (n_p > 0).to(dtype)
    r_bar = (r * pushed).sum(1) / n_p.clamp(min=1.0)
    log_r = torch.log(r_bar.clamp(min=MIN_INV_MASS_EVIDENCE)) * has
    has_ref = (n_u > 0).to(dtype)
    return torch.stack([log_r, has, has * has_ref, torch.log1p(n_p)], dim=-1)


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
        logmass_features: str = "counts",
        mass_evidence: bool = False,
        evidence_gain_init: float = 0.0,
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
        self.mass_evidence = bool(mass_evidence)
        if self.mass_evidence:
            if not self.impulse_head:
                raise ValueError("mass_evidence=True needs impulse_head=True")
            # A learned LINEAR map of the pooled log evidence (`mass_evidence`), added to the
            # head's log inverse mass. Linear on purpose: it is the only path from the
            # measurement to the readout that does not saturate, so beyond the trained range the
            # readout continues along the slope it learned. No bias: every column is 0 on an
            # object never pushed, so that object reads exactly what the head alone says (the
            # has_ev weight is the offset for pushed objects). The flag weights start at 0; the
            # gain on log r_bar starts at `evidence_gain_init` (0 = exactly the head's old
            # function at step 0; the module docstring says why members start at 1).
            self.evidence_head = nn.Linear(MASS_EVIDENCE_FEATURES, 1, bias=False)
            nn.init.zeros_(self.evidence_head.weight)
            with torch.no_grad():
                self.evidence_head.weight[0, 0] = float(evidence_gain_init)
        self.logmass_var_head = bool(logmass_var_head)
        if logmass_features not in LOGMASS_FEATURE_SETS:
            raise ValueError(
                f"logmass_features must be one of {LOGMASS_FEATURE_SETS}, got {logmass_features!r}"
            )
        self.logmass_features = logmass_features
        if self.logmass_var_head:
            if not self.impulse_head:
                raise ValueError("logmass_var_head=True needs impulse_head=True")
            n_feat = LOGMASS_COUNT_FEATURES
            if logmass_features == "quality":
                n_feat += LOGMASS_QUALITY_FEATURES
            # Zero-init last layer: offset 0 (mean = the point head) and log-variance at the
            # midpoint of [LV_MIN, LV_MAX] (std ~0.14), neither the prior nor small, so any
            # move toward wide (unpushed) or narrow (pushed) is learned.
            # With mass_evidence the head reads the whole augmented z, evidence columns
            # included, so it can see when a measured mass lies outside what it was trained on.
            self.logmass_var_net = nn.Sequential(
                nn.Linear(self.belief_dim + 2 + n_feat, 32),
                nn.SiLU(),
                nn.Linear(32, 2),
            )
            nn.init.zeros_(self.logmass_var_net[2].weight)
            nn.init.zeros_(self.logmass_var_net[2].bias)

    @property
    def z_dim(self) -> int:
        """Width of the encoder's learned z (what the dynamics model reads)."""
        return self.encoder.z_dim

    @property
    def belief_dim(self) -> int:
        """Width of the z this model's methods take and `infer_z` / `prior_z` return: `z_dim`,
        plus `MASS_EVIDENCE_FEATURES` evidence columns with `mass_evidence=True`."""
        return self.encoder.z_dim + (MASS_EVIDENCE_FEATURES if self.mass_evidence else 0)

    def latent(self, z: torch.Tensor) -> torch.Tensor:
        """The encoder's part of a (possibly augmented) z: what the dynamics and the head read."""
        return z[..., : self.encoder.z_dim]

    def evidence(self, z: torch.Tensor) -> torch.Tensor:
        """The `mass_evidence` columns of an augmented z [..., MASS_EVIDENCE_FEATURES]."""
        if not self.mass_evidence:
            raise RuntimeError("this checkpoint has no mass-evidence path (mass_evidence=False)")
        return z[..., self.encoder.z_dim :]

    def hparams(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "dynamics": self.dynamics.hparams(),
            "encoder": self.encoder.hparams(),
        }
        if self.impulse_head:  # omitted when False so old checkpoints' kwargs stay identical
            out["impulse_head"] = True
        if self.logmass_var_head:  # same: omitted when False
            out["logmass_var_head"] = True
        if self.logmass_features != "counts":  # same: the first heads' kwargs stay identical
            out["logmass_features"] = self.logmass_features
        if self.mass_evidence:  # same: omitted when False
            out["mass_evidence"] = True
        return out

    def log_inv_mass_raw(self, z: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """`log_inv_mass` before its [-6, 6] clamp (diagnostics: is the clamp ever reached?)."""
        if not self.impulse_head:
            raise RuntimeError("this checkpoint has no impulse-response head (impulse_head=False)")
        if z.shape[-1] != self.belief_dim:
            raise ValueError(f"z must have {self.belief_dim} columns, got {z.shape[-1]}")
        x = torch.cat([self.latent(z), obs[..., 6:7], obs[..., 7:8] / 30.0], dim=-1)
        out = self.inv_mass_head(x).squeeze(-1)
        if self.mass_evidence:
            out = out + self.evidence_head(self.evidence(z)).squeeze(-1)
        return out

    def log_inv_mass(self, z: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Log inverse mass [B, MAX_OBJ] (clamped to [-6, 6]) from z [B, MAX_OBJ, belief_dim] and
        the observable shape and size in `obs` [B, MAX_OBJ, 8] (any frame: they never change).
        With `mass_evidence` it is the head's output plus the bias-free `evidence_head` of the
        evidence columns; on an object never pushed those columns are all 0, so it is the
        head's output alone (the prior behaviour)."""
        return self.log_inv_mass_raw(z, obs).clamp(-6.0, 6.0)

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

        `counts` [B, O, 3 + LOGMASS_QUALITY_FEATURES] = `logmass_inputs(...)` of the experiments
        z was inferred from; a "counts" head also accepts plain `push_counts` [B, O, 3]. z and
        the point head's output are detached: the NLL trains this head only. `mean_offset=False`
        drops the learned offset (mean = the point head; the variance then absorbs its bias).
        """
        if not self.logmass_var_head:
            raise RuntimeError(
                "this checkpoint has no learned log-mass variance head (logmass_var_head=False)"
            )
        feats = logmass_count_features(counts.to(z.dtype))
        if self.logmass_features == "quality":
            if counts.shape[-1] != 3 + LOGMASS_QUALITY_FEATURES:
                raise ValueError(
                    "this head reads measurement-quality features: pass logmass_inputs(...) "
                    f"[..., {3 + LOGMASS_QUALITY_FEATURES}], not push_counts(...)"
                )
            feats = torch.cat([feats, counts[..., 3:].to(z.dtype)], dim=-1)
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

    def _augment(
        self,
        z: torch.Tensor,
        experiments_obs: torch.Tensor,
        experiments_action: torch.Tensor,
        mask: torch.Tensor,
        experiment_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """z with the `mass_evidence` columns appended (unchanged when the flag is off)."""
        if not self.mass_evidence:
            return z
        ev = mass_evidence(experiments_obs, experiments_action, mask, experiment_mask)
        return torch.cat([z, ev.to(z.dtype)], dim=-1)

    def prior_z(self, mask: torch.Tensor) -> torch.Tensor:
        """Prior z [B, MAX_OBJ, belief_dim] for a batch with object mask [B, MAX_OBJ] (0 on
        padding; evidence columns, if any, are 0: nothing was measured)."""
        z = torch.where(mask.to(torch.bool)[..., None], self.encoder.prior(mask.shape[0]), 0.0)
        if self.mass_evidence:
            z = torch.cat([z, z.new_zeros(*z.shape[:-1], MASS_EVIDENCE_FEATURES)], dim=-1)
        return z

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
        """z [B, MAX_OBJ, belief_dim] from past experiments (see `ContextEncoder.forward`;
        with `mass_evidence`, the `mass_evidence` columns follow the encoder's z)."""
        z = self.encoder(
            experiments_obs,
            experiments_action,
            statics,
            mask,
            static_mask,
            experiment_mask,
            frame_feats,
        )
        return self._augment(z, experiments_obs, experiments_action, mask, experiment_mask)

    @torch.no_grad()
    def infer_z_from_experiments(
        self, experiments: Sequence[Mapping[str, np.ndarray]]
    ) -> torch.Tensor:
        """z [1, MAX_OBJ, belief_dim] for ONE scene from a list of experiment dicts in the format of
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
        z = self.encoder(obs[None], act[None], statics, mask, static_mask)
        return self._augment(z, obs[None], act[None], mask, None)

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
        return self.dynamics(obs_history, statics, action, mask, static_mask, z=self.latent(z))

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
            self.dynamics, obs_history, statics, action, n_steps, mask, static_mask, self.latent(z)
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
