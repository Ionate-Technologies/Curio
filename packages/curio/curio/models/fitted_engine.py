"""Fitted engine: the true simulator (Pymunk) with hidden properties fitted to experiments.

WHY it matters: this is the strong baseline every learned world model must justify itself
against. If system identification with the real engine already predicts held-out experiments
well, a learned model has to be better, cheaper or more general to be worth it. It also measures
which hidden properties are identifiable from which experiments (mass from the impulse response
and collisions, friction only from sliding/rolling contact, elasticity only from impacts), which
is exactly what an active learner should choose experiments to reveal.

How a scene is fitted (`fit_scene`)
-----------------------------------
Input: K experiments of ONE scene (dicts with `obs [T,6,8]`, `action [3]`, `mask`, `statics`,
`static_mask`); never `hidden`, never the scene seed. All experiments start from the same
pre-impulse state and frame 0 is recorded right after the impulse J at the centre of mass, so
for object j in experiment k: v_k(0) = v0_j + J_k / m_j (J_k = 0 when j was not pushed).

1. Closed-form mass (`impulse_mass_estimate`). Least squares in (v0x, v0y, w = 1/m) over all K
   experiments. With two different impulses on j (or one push plus one experiment where j was
   not pushed) the system has full rank and m_j is exact up to float32 storage rounding. With a
   single push the component of v0 along J is unknown; the generator draws each component of v0
   in [-START_SPEED, START_SPEED] and the perpendicular component is observed, so the feasible
   v0 is a segment: that gives a hard interval for m_j and a midpoint estimate. Never-pushed
   objects get no closed-form information (their mass shows only through collisions).
2. Simulator search for everything else. A candidate `hidden [6,3]` is scored by replaying
   every observed experiment from its frame 0 (no action: frame 0 is post-impulse) and comparing
   positions. Free parameters: friction and elasticity of every object, plus the mass of every
   object whose closed-form mass is not exact (log space, inside its interval). Optimiser (numpy
   only, deterministic): coordinate line searches (full-range grid, then bisection), plus
   product-preserving pair moves for objects that touched each other (Pymunk multiplies the two
   coefficients at an object-object contact), repeated until a pass stops improving or the
   budget `max_sims` runs out.
3. Identifiability. A final pass scans each parameter over its whole range; the loss range is
   its `sensitivity` (px). A flat loss means the experiments say nothing about the property: its
   estimate falls back to the prior mean (or the closed-form mass) and it is flagged
   `identified = False`.

Loss (`FitConfig`): mean clipped Euclidean position error over all recorded frames. Measured on
train scenes with every other property at its true value, the friction minimum is 2-10x deeper
over 100 frames than over 60 (sliding plays out late), so the full horizon is used; clipping
keeps one diverged chaotic tail from dominating a candidate that is right everywhere else.

Exact replays
-------------
`scene_from_observation` replays can drift after the first contact because Pymunk's
bounding-box tree stores velocity-expanded bounds computed at insertion time, and the recorded
body was inserted slow and then kicked. `rollout_hidden` builds the space itself and inserts
every body with its hypothesised PRE-impulse velocity (v(0) - J/m for the pushed body, v(0) for
the others), then sets the observed post-impulse velocity. With the true mass this reproduces
the original float64 simulation bit-exactly (30/30 train scenes; the old path drifted up to
4.6 px on one chaotic scene), so the loss at the true properties is ~0 and every remaining
error of the fit is search or identifiability, not replay noise.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pymunk

from curio.env.actions import Action
from curio.env.generator import RANGES, START_SPEED
from curio.env.scene import BOX, CIRCLE, DT, GRAVITY, MAX_OBJ, OBS_DIM, RECORD_EVERY, T
from curio.env.simulate import (
    _STATIC_COLLISION_TYPE,
    SOLVER_ITERATIONS,
    STATIC_ELASTICITY,
    STATIC_FRICTION,
    STATIC_RADIUS,
)
from curio.models.baselines import STATE_DIM, Batch

__all__ = [
    "BOUNDS",
    "PRIOR_MEAN",
    "FitConfig",
    "FitResult",
    "FittedEngine",
    "MassEstimate",
    "experiments_from_batch",
    "fit_scene",
    "impulse_mass_estimate",
    "predict_experiment",
    "rollout_hidden",
]

Experiment = Mapping[str, np.ndarray]
"""One observed experiment: `obs [T,6,8]`, `action [3]`, `mask [6]`, `statics [6,5]`,
`static_mask [6]`. Any other key (e.g. `hidden`) is ignored by every function here."""

MASS, FRICTION, ELASTICITY = 0, 1, 2
BOUNDS: np.ndarray = np.array([[0.3, 6.0], [0.05, 1.0], [0.05, 1.0]])
"""Search bounds per property (mass, friction, elasticity). They span the train AND every OOD
range with margin, so an OOD scene is never unfittable by construction."""
_TRAIN = RANGES["train"]
PRIOR_MEAN: np.ndarray = np.array(
    [sum(_TRAIN.mass) / 2, sum(_TRAIN.friction) / 2, sum(_TRAIN.elasticity) / 2]
)
"""Mean of the train prior (1.25, 0.35, 0.4): the fallback for properties the experiments do not
identify, and the "prior-mean engine" reference."""


@dataclass(frozen=True)
class FitConfig:
    """Knobs of `fit_scene`."""

    max_sims: int = 3000
    """Budget in single-experiment replays of `horizon` frames (~3.5 ms each at 100 frames)."""
    horizon: int = T
    """Frames of each observed experiment used by the loss (all of them by default)."""
    clip_px: float = 50.0
    """Per-frame, per-object position errors are clipped here (see module docstring)."""
    grid: int = 9
    """Full-range grid points per parameter in the global passes."""
    global_passes: int = 1
    """Passes that start each line search with a full-range grid (later ones search locally)."""
    zoom: int = 7
    """Bisection levels around the best point (final step 1/1024 of the range). WHY: with exact
    replays the loss at the true properties is ~0 and its minimum is narrow (friction ~0.05
    wide); 3 levels (1/64) left the fitted loss 5-20x higher on 10 train scenes at B = 10."""
    subset: int = 3
    """Experiments per line-search step (rotating between passes)."""
    max_passes: int = 10
    pair_grid: int = 7
    pair_zoom: int = 5
    pair_range: float = 1.386
    """Pair moves scale one coefficient by e^t and the other by e^-t, t in +-ln 4."""
    final_grid: int = 7
    """Full-range grid of the final sensitivity pass."""
    final_exps: int = 6
    """Experiments (where the object touched something) used by the sensitivity pass."""
    sensitivity_tol: float = 0.05
    """Loss range (px) over a parameter's range below which it counts as not identified."""


@dataclass(frozen=True)
class MassEstimate:
    """Closed-form mass from frame-0 velocities (see `impulse_mass_estimate`)."""

    mass: np.ndarray
    """[6] estimate (prior mean where nothing is known; 0 in padded slots)."""
    lo: np.ndarray
    hi: np.ndarray
    """[6] hard bounds on the mass implied by the frame-0 data (BOUNDS where unconstrained)."""
    exact: np.ndarray
    """[6] bool: full-rank least squares, mass exact up to storage rounding."""
    pre_velocity: np.ndarray
    """[6, 2] estimated pre-impulse velocity v0."""


@dataclass
class FitResult:
    """Output of `fit_scene`.

    `hidden` [6, 3] is the fitted (mass, friction, elasticity), zero in padded slots.
    `identified` [6, 3] is False where the experiments did not constrain the property (the value
    is then the prior mean, or the closed-form mass estimate). `sensitivity` [6, 3] is the loss
    range in px across the property's search range (inf for exact closed-form masses, NaN if the
    budget ran out before it was measured).
    """

    hidden: np.ndarray
    loss: float
    n_sims: int
    identified: np.ndarray
    sensitivity: np.ndarray
    mass_estimate: MassEstimate
    mask: np.ndarray
    config: FitConfig = field(default_factory=FitConfig)


# --- Simulation ------------------------------------------------------------------------------


def _impulse(action: np.ndarray) -> tuple[int, np.ndarray]:
    """(object_id, impulse vector) of a stored action row; object_id -1 means no action."""
    row = np.asarray(action, dtype=np.float64).reshape(3)
    if row[0] < 0:
        return -1, np.zeros(2)
    a = Action.from_array(row)
    return a.object_id, np.asarray(a.impulse, dtype=np.float64)


def rollout_hidden(
    obs0: np.ndarray,
    mask: np.ndarray,
    statics: np.ndarray,
    static_mask: np.ndarray,
    hidden: np.ndarray,
    n_frames: int,
    pre_velocity: np.ndarray | None = None,
    gravity: tuple[float, float] = GRAVITY,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate from observed frame `obs0` [6, 8] with candidate `hidden` [6, 3].

    Returns (obs [n_frames, 6, 8] with frame 0 = `obs0`, contacts [6, 7] bool: contacts[i, j]
    is True if object i began a collision with object j, or with any static for j = 6). Same
    space layout as `curio.env.simulate.build_space` (statics then bodies in slot order, same
    solver settings), but each body is inserted with `pre_velocity` [6, 2] (default: its frame-0
    velocity) and only then given its observed velocity, matching how the recorded run was built
    (insert, then kick), so Pymunk's bounding-box tree and contact order are the same.
    """
    obs0 = np.asarray(obs0, dtype=np.float64)
    hidden = np.asarray(hidden, dtype=np.float64)
    space = pymunk.Space()
    space.gravity = gravity
    space.iterations = SOLVER_ITERATIONS
    st = np.asarray(statics, dtype=np.float64)
    for j in range(st.shape[0]):
        if not static_mask[j]:
            continue
        seg = pymunk.Segment(
            space.static_body, (st[j, 1], st[j, 2]), (st[j, 3], st[j, 4]), STATIC_RADIUS
        )
        seg.friction = STATIC_FRICTION
        seg.elasticity = STATIC_ELASTICITY
        seg.collision_type = _STATIC_COLLISION_TYPE
        space.add(seg)

    slots = [i for i in range(MAX_OBJ) if mask[i]]
    bodies: list[pymunk.Body] = []
    for i in slots:
        m, size = float(hidden[i, MASS]), float(obs0[i, 7])
        shape: pymunk.Shape
        if int(round(obs0[i, 6])) == CIRCLE:
            body = pymunk.Body(m, pymunk.moment_for_circle(m, 0.0, size))
            shape = pymunk.Circle(body, size)
        elif int(round(obs0[i, 6])) == BOX:
            body = pymunk.Body(m, pymunk.moment_for_box(m, (2.0 * size, 2.0 * size)))
            shape = pymunk.Poly.create_box(body, (2.0 * size, 2.0 * size))
        else:
            raise ValueError(f"unknown shape_type {obs0[i, 6]}")
        body.position = (float(obs0[i, 0]), float(obs0[i, 1]))
        body.angle = float(obs0[i, 4])
        v_ins = obs0[i, 2:4] if pre_velocity is None else pre_velocity[i]
        body.velocity = (float(v_ins[0]), float(v_ins[1]))
        body.angular_velocity = float(obs0[i, 5])
        shape.friction = float(hidden[i, FRICTION])
        shape.elasticity = float(hidden[i, ELASTICITY])
        shape.collision_type = i + 1
        space.add(body, shape)
        bodies.append(body)
    for i, body in zip(slots, bodies, strict=True):
        body.velocity = (float(obs0[i, 2]), float(obs0[i, 3]))

    contacts = np.zeros((MAX_OBJ, MAX_OBJ + 1), dtype=bool)

    def on_begin(arbiter: pymunk.Arbiter, _space: pymunk.Space, _data: object) -> None:
        a, b = (s.collision_type - 1 for s in arbiter.shapes)  # -1 = static
        if a >= 0:
            contacts[a, b] = True  # b = -1 indexes the static column
        if b >= 0:
            contacts[b, a] = True

    space.on_collision(begin=on_begin)

    obs = np.zeros((n_frames, MAX_OBJ, OBS_DIM), dtype=np.float64)
    obs[:] = obs0[None]
    obs[:, ~np.asarray(mask, dtype=bool)] = 0.0
    for t in range(1, n_frames):
        for _ in range(RECORD_EVERY):
            space.step(DT)
        for i, b in zip(slots, bodies, strict=True):
            p, v = b.position, b.velocity
            obs[t, i, :6] = (p.x, p.y, v.x, v.y, b.angle, b.angular_velocity)
    return obs, contacts


def _pre_velocity(obs0: np.ndarray, action: np.ndarray | None, mass: np.ndarray) -> np.ndarray:
    """Hypothesised pre-impulse velocities [6, 2]: v(0) - J/m for the pushed object."""
    pre = np.array(np.asarray(obs0, dtype=np.float64)[:, 2:4])
    if action is not None:
        obj, imp = _impulse(action)
        if obj >= 0 and mass[obj] > 0:
            pre[obj] -= imp / mass[obj]
    return pre


def predict_experiment(
    fit: FitResult | np.ndarray,
    obs0: np.ndarray,
    mask: np.ndarray,
    statics: np.ndarray,
    static_mask: np.ndarray,
    n_frames: int = T,
    action: np.ndarray | None = None,
) -> np.ndarray:
    """Predicted observations [n_frames, 6, 8] of a held-out experiment of the fitted scene.

    `obs0` is the held-out experiment's observed (post-impulse) frame 0, so the impulse itself
    is never replayed. `action` is optional and only used to insert the pushed body with its
    pre-impulse velocity (exact-replay detail above); without it results differ by rounding-level
    amounts after contacts. `fit` may be a `FitResult` or any `hidden [6, 3]` array (e.g. the
    true or prior-mean properties).
    """
    hidden = fit.hidden if isinstance(fit, FitResult) else np.asarray(fit, dtype=np.float64)
    pre = _pre_velocity(obs0, action, hidden[:, MASS])
    obs, _ = rollout_hidden(obs0, mask, statics, static_mask, hidden, n_frames, pre)
    return obs


# --- Closed-form mass ---------------------------------------------------------------------------


def _v0_interval_along(v_perp: np.ndarray, u: np.ndarray, vmax: float) -> tuple[float, float]:
    """Range of s with v_perp + s*u inside the box [-vmax, vmax]^2 (empty -> widest segment)."""
    lo, hi = -math.inf, math.inf
    for c in range(2):
        if abs(u[c]) < 1e-12:
            continue
        a, b = (-vmax - v_perp[c]) / u[c], (vmax - v_perp[c]) / u[c]
        lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
    if lo > hi:  # inconsistent with the generator's prior: fall back to |v0| <= vmax * sqrt(2)
        lo, hi = -vmax * math.sqrt(2.0), vmax * math.sqrt(2.0)
    return lo, hi


def impulse_mass_estimate(
    experiments: Sequence[Experiment], v0_max: float = START_SPEED
) -> MassEstimate:
    """Mass from frame-0 velocities: v_k(0) = v0 + J_k / m for every experiment k.

    WHY closed form: the impulse is known exactly and frame 0 shows its full effect before any
    contact, so mass is a linear unknown (w = 1/m) and needs no simulation at all.
    - >= 2 distinct impulses on the object (a push counts as distinct from "not pushed"):
      least squares in (v0x, v0y, w); exact up to storage rounding.
    - Every experiment pushes it with the same impulse (typically K = 1): v0's component
      perpendicular to J is observed; its component along J is only known to keep v0 inside the
      generator's box [-v0_max, v0_max]^2 (`START_SPEED`, a documented property of the scene
      distribution, not a label). That bounds w to an interval; the estimate is its midpoint.
    - Never pushed: v0 = observed v(0); mass unconstrained (prior mean, searched by simulation).
    """
    mask = np.asarray(experiments[0]["mask"], dtype=bool)
    k = len(experiments)
    vel = np.stack([np.asarray(e["obs"][0, :, 2:4], dtype=np.float64) for e in experiments])
    imp = np.zeros((k, MAX_OBJ, 2))
    for n, e in enumerate(experiments):
        obj, j = _impulse(e["action"])
        if obj >= 0:
            imp[n, obj] = j
    m_lo, m_hi = BOUNDS[MASS]
    out_m = np.zeros(MAX_OBJ)
    out_lo = np.full(MAX_OBJ, m_lo)
    out_hi = np.full(MAX_OBJ, m_hi)
    exact = np.zeros(MAX_OBJ, dtype=bool)
    pre = vel.mean(axis=0)
    for i in range(MAX_OBJ):
        if not mask[i]:
            continue
        ji, vi = imp[:, i], vel[:, i]
        if not np.any(np.linalg.norm(ji, axis=1) > 0):
            out_m[i] = PRIOR_MEAN[MASS]
            continue
        spread = np.max(np.linalg.norm(ji - ji[0], axis=1))
        if spread > 1e-6 * np.max(np.linalg.norm(ji, axis=1)):
            # Rows: [1, 0, Jx] [v0x, v0y, w]^T = vx ;  [0, 1, Jy] ... = vy
            a = np.zeros((2 * k, 3))
            a[0::2, 0], a[1::2, 1] = 1.0, 1.0
            a[0::2, 2], a[1::2, 2] = ji[:, 0], ji[:, 1]
            sol, *_ = np.linalg.lstsq(a, vi.reshape(-1), rcond=None)
            w = float(sol[2])
            m = float(np.clip(1.0 / w, m_lo, m_hi)) if w > 0 else m_hi
            out_m[i] = out_lo[i] = out_hi[i] = m
            exact[i] = True
            pre[i] = sol[:2]
            continue
        jv = ji[0]
        jn = float(np.linalg.norm(jv))
        u = jv / jn
        vbar = vi.mean(axis=0)
        along = float(vbar @ u)
        v_perp = vbar - along * u
        s_lo, s_hi = _v0_interval_along(v_perp, u, v0_max)
        w_lo, w_hi = (along - s_hi) / jn, (along - s_lo) / jn
        lo = 1.0 / w_hi if w_hi > 0 else m_hi
        hi = 1.0 / w_lo if w_lo > 0 else m_hi
        lo, hi = float(np.clip(lo, m_lo, m_hi)), float(np.clip(hi, m_lo, m_hi))
        w_mid = 0.5 * (w_lo + w_hi)
        m_mid = 1.0 / w_mid if w_mid > 0 else hi
        out_m[i] = float(np.clip(m_mid, lo, hi))
        out_lo[i], out_hi[i] = lo, hi
        pre[i] = vbar - jv / out_m[i]
    return MassEstimate(mass=out_m, lo=out_lo, hi=out_hi, exact=exact, pre_velocity=pre)


# --- Search -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Param:
    """One free scalar: property `prop` of object `obj`, searched in [lo, hi] (log for mass)."""

    obj: int
    prop: int
    lo: float
    hi: float

    def value(self, u: float) -> float:
        """Map a normalised u in [0, 1] to the property value."""
        if self.prop == MASS:
            return float(math.exp(math.log(self.lo) + u * (math.log(self.hi) - math.log(self.lo))))
        return self.lo + u * (self.hi - self.lo)

    def unit(self, v: float) -> float:
        if self.hi <= self.lo:
            return 0.5
        if self.prop == MASS:
            u = (math.log(v) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        else:
            u = (v - self.lo) / (self.hi - self.lo)
        return min(1.0, max(0.0, u))


class _Objective:
    """Loss of a candidate on one experiment, with a simulation counter."""

    def __init__(self, experiments: Sequence[Experiment], cfg: FitConfig) -> None:
        self.cfg = cfg
        self.exps = experiments
        self.mask = np.asarray(experiments[0]["mask"], dtype=bool)
        self.statics = np.asarray(experiments[0]["statics"], dtype=np.float64)
        self.static_mask = np.asarray(experiments[0]["static_mask"], dtype=bool)
        self.h = min(cfg.horizon, min(int(e["obs"].shape[0]) for e in experiments))
        self.target = [np.asarray(e["obs"][: self.h, :, :2], dtype=np.float64) for e in experiments]
        self.n_sims = 0

    def run(self, hidden: np.ndarray, k: int) -> tuple[float, np.ndarray]:
        """(loss of experiment k in px, contacts [6, 7]) for candidate `hidden`."""
        e = self.exps[k]
        obs0 = np.asarray(e["obs"][0], dtype=np.float64)
        pre = _pre_velocity(obs0, e["action"], hidden[:, MASS])
        pred, contacts = rollout_hidden(
            obs0, self.mask, self.statics, self.static_mask, hidden, self.h, pre
        )
        self.n_sims += 1
        err = np.linalg.norm(pred[1:, :, :2] - self.target[k][1:], axis=-1)[:, self.mask]
        return float(np.minimum(err, self.cfg.clip_px).mean()), contacts


Candidate = Callable[[float], np.ndarray]
"""A line through candidate space: scalar t -> hidden [6, 3]."""


class _Search:
    """Best candidate so far, with its per-experiment losses and contacts.

    Only experiments in which a changed object touched something are re-simulated: in the others
    it flies freely, and a free body's path (and everyone else's until they would first touch
    it) does not depend on its mass, friction or elasticity, so their losses cannot change.
    """

    def __init__(self, obj: _Objective, start: np.ndarray) -> None:
        self.obj = obj
        self.best = start.copy()
        n = len(obj.exps)
        self.losses = np.zeros(n)
        self.contacts = np.zeros((n, MAX_OBJ, MAX_OBJ + 1), dtype=bool)
        for k in range(n):
            self.losses[k], self.contacts[k] = obj.run(self.best, k)

    @property
    def loss(self) -> float:
        return float(self.losses.mean())

    @property
    def n_exp(self) -> int:
        return len(self.losses)

    def touched(self, i: int) -> np.ndarray:
        """Experiments in which object i touched anything."""
        return np.flatnonzero(self.contacts[:, i].any(axis=-1))

    def affordable(self, cost: int) -> bool:
        return self.obj.n_sims + cost <= self.obj.cfg.max_sims

    @staticmethod
    def rotate(exps: np.ndarray, n_pass: int, size: int) -> np.ndarray:
        """Up to `size` of `exps`, rotating with the pass so successive passes see different
        evidence. WHY: a step on a few experiments costs a fraction of one on all of them, and
        every acceptance is checked on all affected experiments anyway (`_accept`)."""
        if exps.size <= size:
            return exps
        return np.roll(exps, -(n_pass * size) % exps.size)[:size]

    def scan(
        self, make: Candidate, ts: Sequence[float], exps: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """Mean loss over `exps` of each candidate make(t); adopts the best one if it improves
        the full loss. Returns (totals, index adopted or -1)."""
        totals = np.zeros(len(ts))
        results = []
        for n, t in enumerate(ts):
            cand = make(float(t))
            sims = [self.obj.run(cand, int(k)) for k in exps]
            totals[n] = np.mean([loss for loss, _ in sims])
            results.append((cand, sims))
        j = int(np.argmin(totals))
        if totals[j] < self.losses[exps].mean() and self._accept(*results[j], exps):
            return totals, j
        return totals, -1

    def _accept(
        self, cand: np.ndarray, sims: list[tuple[float, np.ndarray]], exps: np.ndarray
    ) -> bool:
        """Adopt `cand` if the loss over ALL experiments improves (a subset win can be a
        full-data loss); the affected experiments outside the subset are re-simulated."""
        losses, contacts = self.losses.copy(), self.contacts.copy()
        for k, (loss, c) in zip(exps, sims, strict=True):
            losses[k], contacts[k] = loss, c
        changed = np.flatnonzero(np.any(cand != self.best, axis=1))
        affected = np.flatnonzero(self.contacts[:, changed].any(axis=(1, 2)))
        for k in np.setdiff1d(affected, exps):
            losses[k], contacts[k] = self.obj.run(cand, int(k))
        if losses.mean() < self.losses.mean():
            self.best, self.losses, self.contacts = cand, losses, contacts
            return True
        return False

    def line(
        self,
        make: Candidate,
        t: float,
        lo: float,
        hi: float,
        coarse: int,
        zoom: int,
        exps: np.ndarray,
    ) -> None:
        """Line search along `make` from t: a grid of `coarse` points over [lo, hi] if coarse > 0
        (to find the right basin), else a first local step of a quarter of the range; then
        `zoom` bisection levels around the best point."""
        if coarse > 0:
            ts = np.linspace(lo, hi, coarse)
            _, j = self.scan(make, ts, exps)
            t = float(ts[j]) if j >= 0 else t
            h = (hi - lo) / (coarse - 1)
        else:
            h = (hi - lo) / 4.0
            ts = np.clip([t - h, t + h], lo, hi)
            _, j = self.scan(make, ts, exps)
            t = float(ts[j]) if j >= 0 else t
        for _ in range(zoom):
            h /= 2.0
            ts = np.clip([t - h, t + h], lo, hi)
            _, j = self.scan(make, ts, exps)
            t = float(ts[j]) if j >= 0 else t


def _pair_line(base: np.ndarray, i: int, j: int, prop: int) -> Candidate:
    """Move along prop_i * prop_j = const (t in log units). WHY: Pymunk multiplies the two
    shapes' coefficients at an object-object contact, so that contact pins only the product and
    a coordinate search cannot slide along this ridge (seen on a train scene: true friction
    0.58 / 0.19 fitted as 0.33 / 0.33, nearly the same product)."""
    lo, hi = BOUNDS[prop]

    def make(t: float) -> np.ndarray:
        cand = base.copy()
        cand[i, prop] = float(np.clip(base[i, prop] * math.exp(t), lo, hi))
        cand[j, prop] = float(np.clip(base[j, prop] * math.exp(-t), lo, hi))
        return cand

    return make


def _coord_line(base: np.ndarray, p: _Param) -> Candidate:
    def make(u: float) -> np.ndarray:
        cand = base.copy()
        cand[p.obj, p.prop] = p.value(u)
        return cand

    return make


def fit_scene(
    experiments: Sequence[Experiment],
    *,
    rng: np.random.Generator | int | None = None,
    config: FitConfig | None = None,
) -> FitResult:
    """Fit hidden properties of one scene to its observed experiments (see module docstring).

    The search is fully deterministic (grids and bisection, no random draws), so the same
    experiments always give the same fit. `rng` is accepted for interface stability and is
    currently unused. Only obs/action/mask/statics/static_mask are read from each experiment.
    """
    del rng
    if not experiments:
        raise ValueError("fit_scene needs at least one experiment")
    cfg = config or FitConfig()
    pos0 = np.asarray(experiments[0]["obs"][0, :, :2], dtype=np.float64)
    for e in experiments[1:]:
        if np.max(np.abs(np.asarray(e["obs"][0, :, :2], dtype=np.float64) - pos0)) > 1e-3:
            raise ValueError("experiments do not share a pre-impulse state (different scenes?)")

    est = impulse_mass_estimate(experiments)
    obj = _Objective(experiments, cfg)
    mask = obj.mask
    start = np.zeros((MAX_OBJ, 3))
    start[mask] = PRIOR_MEAN
    start[:, MASS] = est.mass
    params: list[_Param] = []
    for i in np.flatnonzero(mask):
        if not est.exact[i] and est.hi[i] > est.lo[i] * (1 + 1e-6):
            params.append(_Param(int(i), MASS, float(est.lo[i]), float(est.hi[i])))
        # Elasticity before friction: impacts happen before the sliding they lead into.
        params.append(_Param(int(i), ELASTICITY, *BOUNDS[ELASTICITY]))
        params.append(_Param(int(i), FRICTION, *BOUNDS[FRICTION]))

    search = _Search(obj, start)
    n_exp = search.n_exp

    def final_cost() -> int:
        n = sum(min(cfg.final_exps, search.touched(p.obj).size) for p in params)
        return cfg.final_grid * n + n_exp

    def step_ok(n_evals: int, n_sub: int, n_scans: int) -> bool:
        """Can a line search run and still leave the final sensitivity pass its budget? Each
        adopted scan may also re-simulate up to every experiment (`_accept`)."""
        return search.affordable(n_evals * n_sub + n_scans * n_exp + final_cost())

    for n_pass in range(cfg.max_passes):
        before = search.loss
        is_global = n_pass < cfg.global_passes
        for p in params:
            exps = search.rotate(search.touched(p.obj), n_pass, cfg.subset)
            n_evals = (cfg.grid if is_global else 2) + 2 * cfg.zoom
            if exps.size == 0 or not step_ok(n_evals, exps.size, cfg.zoom + 1):
                continue
            base = search.best
            search.line(
                _coord_line(base, p),
                p.unit(base[p.obj, p.prop]),
                0.0,
                1.0,
                cfg.grid if is_global else 0,
                cfg.zoom,
                exps,
            )
        pairs = [
            (int(i), int(j))
            for i in np.flatnonzero(mask)
            for j in np.flatnonzero(mask)
            if i < j and search.contacts[:, i, j].any()
        ]
        for i, j in pairs:
            for prop in (ELASTICITY, FRICTION):
                exps = search.rotate(np.flatnonzero(search.contacts[:, i, j]), n_pass, cfg.subset)
                n_evals = (cfg.pair_grid if is_global else 2) + 2 * cfg.pair_zoom
                if exps.size == 0 or not step_ok(n_evals, exps.size, cfg.pair_zoom + 1):
                    continue
                search.line(
                    _pair_line(search.best, i, j, prop),
                    0.0,
                    -cfg.pair_range,
                    cfg.pair_range,
                    cfg.pair_grid if is_global else 0,
                    cfg.pair_zoom,
                    exps,
                )
        if not is_global and search.loss > before - 1e-4 * max(before, 1e-9):
            break

    # Final pass over each parameter's whole range on (up to `final_exps` of) the experiments
    # where its object touched something: the loss range is its sensitivity. NaN = not measured
    # (budget exhausted), which counts as not identified but keeps the fitted value.
    sensitivity = np.zeros((MAX_OBJ, 3))
    sensitivity[est.exact, MASS] = np.inf
    final = np.linspace(0.0, 1.0, cfg.final_grid)
    for p in params:
        exps = search.touched(p.obj)[: cfg.final_exps]
        if exps.size == 0:
            continue
        if not search.affordable(len(final) * exps.size + n_exp):
            sensitivity[p.obj, p.prop] = np.nan
            continue
        totals, _ = search.scan(_coord_line(search.best, p), final, exps)
        sensitivity[p.obj, p.prop] = float(totals.max() - totals.min())
    best = search.best

    identified = np.zeros((MAX_OBJ, 3), dtype=bool)
    hidden = best.copy()
    for i in np.flatnonzero(mask):
        for prop in (FRICTION, ELASTICITY):
            sens = sensitivity[i, prop]
            identified[i, prop] = bool(sens >= cfg.sensitivity_tol)  # NaN -> False
            if sens < cfg.sensitivity_tol:  # measured flat: the data says nothing
                hidden[i, prop] = PRIOR_MEAN[prop]
        narrow = est.hi[i] <= 1.35 * est.lo[i]
        identified[i, MASS] = bool(
            est.exact[i] or narrow or sensitivity[i, MASS] >= cfg.sensitivity_tol
        )
        if not est.exact[i] and sensitivity[i, MASS] < cfg.sensitivity_tol:
            hidden[i, MASS] = est.mass[i]
    loss = search.loss
    if not np.array_equal(hidden, best):
        loss = float(np.mean([obj.run(hidden, k)[0] for k in range(n_exp)]))
    hidden[~mask] = 0.0
    return FitResult(
        hidden=hidden,
        loss=loss,
        n_sims=obj.n_sims,
        identified=identified & mask[:, None],
        sensitivity=np.where(mask[:, None], sensitivity, 0.0),
        mass_estimate=est,
        mask=mask,
        config=cfg,
    )


# --- Predictor --------------------------------------------------------------------------------


class FittedEngine:
    """`TrajectoryPredictor` for held-out experiments of ONE scene whose experiments were fitted.

    Not privileged: it never receives labels. The eval runner's single-experiment datasets hold
    one experiment per scene and strip the seed, so there is nothing to fit from there; fitting
    needs the scene's experiments passed explicitly:
    `FittedEngine.for_scene(experiments).predict_states(batch, 0, n)`. Without them
    `predict_states` raises `NotImplementedError`, so the runner shows the row as pending instead
    of scoring a prior-only engine under the fitted engine's name.
    """

    name: str = "fitted_engine"

    def __init__(self, config: FitConfig | None = None) -> None:
        self.config = config or FitConfig()
        self.result: FitResult | None = None

    @classmethod
    def for_scene(
        cls,
        experiments: Sequence[Experiment],
        *,
        rng: np.random.Generator | int | None = None,
        config: FitConfig | None = None,
    ) -> FittedEngine:
        engine = cls(config)
        engine.fit(experiments, rng=rng)
        return engine

    def fit(
        self, experiments: Sequence[Experiment], *, rng: np.random.Generator | int | None = None
    ) -> FitResult:
        """Fit and remember the scene's properties; `.hidden` is the [6, 3] array."""
        self.result = fit_scene(experiments, rng=rng, config=self.config)
        return self.result

    def predict_states(self, batch: Batch, start: int, n_steps: int) -> np.ndarray:
        """States [B, n_steps, 6, 4] for frames start+1 .. start+n_steps of each batch row.

        Every row must be an experiment of the fitted scene. start == 0 replays from the
        observed frame 0 (exact insertion, see module docstring). start > 0 restarts the engine
        from observed frame `start`: approximate, because Pymunk's cached contact state (warm-
        started impulses) is lost, so resting/stacked contacts can differ by small amounts at
        the restart; it never sees frames beyond `start`.
        """
        if self.result is None:
            raise NotImplementedError(
                "FittedEngine needs a scene's experiments: use FittedEngine.for_scene(experiments)"
            )
        obs = np.asarray(batch["obs"], dtype=np.float64)
        masks = np.asarray(batch["mask"], dtype=bool)
        out = np.zeros((obs.shape[0], n_steps, MAX_OBJ, STATE_DIM))
        for b in range(obs.shape[0]):
            action = np.asarray(batch["action"][b]) if start == 0 else None
            pred = predict_experiment(
                self.result,
                obs[b, start],
                masks[b],
                batch["statics"][b],
                batch["static_mask"][b],
                n_steps + 1,
                action=action,
            )
            out[b] = pred[1:, :, :STATE_DIM]
        return np.where(masks[:, None, :, None], out, 0.0)


def experiments_from_batch(batch: Mapping[str, Any]) -> list[dict[str, np.ndarray]]:
    """Split a stacked batch (`obs [N,T,6,8]`, ...) into per-experiment dicts, dropping labels."""
    keys = ("obs", "action", "mask", "statics", "static_mask")
    n = int(np.asarray(batch["obs"]).shape[0])
    return [{k: np.asarray(batch[k][i]) for k in keys} for i in range(n)]
