"""Reference predictors that bracket every learned model: a floor and a ceiling.

Without baselines a world-model number means nothing. `ConstantVelocity` is the floor: it knows
no physics at all, so any model that cannot beat it has learned nothing. `Oracle` is the
ceiling: the true engine with the true hidden properties, so its error is the irreducible
(storage-rounding) error of the dataset itself. `FittedEngine` (Milestone 2) sits in between:
the true engine with hidden properties *inferred* from experiments.

State convention
----------------
A "state" is `[..., 4]` = (x, y, vx, vy). Every model predicts next-state DELTAS
`[B, MAX_OBJ, 4]` = (dx, dy, dvx, dvy) over one recorded frame (`FRAME_DT`) from
`(obs_history [B, H, MAX_OBJ, 8], statics [B, MAX_STATIC, 5], action [B, 3])`. Predicting deltas
rather than absolute states keeps targets small and centred, which is what learned models need.

TODO(Milestone 3): angle and angular velocity are observed but not predicted in v1; they are
carried forward unchanged during rollouts. Rotation matters for box contacts, so a later model
should predict (d_angle, d_angular_velocity) too.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np

from curio.env.actions import Action
from curio.env.generator import RANGES, generate_scene
from curio.env.scene import FRAME_DT, GRAVITY, MAX_OBJ, ObjectSpec, Scene, StaticSpec, T
from curio.env.simulate import simulate

Batch = Mapping[str, Any]
"""Dataset batch: `obs` [N,T,6,8], `mask` [N,6], `contacts`, `action` [N,3], `hidden` [N,6,3],
`scene_seed` [N], `statics` [N,6,5], `static_mask` [N,6] (numpy arrays) and `preset` (str)."""

STATE_DIM: int = 4
"""(x, y, vx, vy): the part of an observation that models predict."""
_SIZE_COL: int = 7
"""Observation column holding the object size; it is > 0 for every real object and exactly 0
in padded slots, which lets a rollout recover the object mask from observations alone."""


class DeltaModel(Protocol):
    """Anything that predicts one-frame state deltas. All learned models implement this."""

    def predict_delta(
        self, obs_history: np.ndarray, statics: np.ndarray, action: np.ndarray
    ) -> np.ndarray:
        """`obs_history` [B,H,MAX_OBJ,8], `statics` [B,MAX_STATIC,5], `action` [B,3] ->
        deltas [B,MAX_OBJ,4] taking the last history frame to the next frame."""
        ...


class TrajectoryPredictor(Protocol):
    """Common evaluation interface: every baseline and model is scored through this."""

    name: str

    def predict_states(self, batch: Batch, start: int, n_steps: int) -> np.ndarray:
        """Predicted states [B, n_steps, MAX_OBJ, 4] for frames start+1 .. start+n_steps,
        given the true frames 0 .. start."""
        ...


def states_from_deltas(last_state: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    """Integrate deltas [B,S,MAX_OBJ,4] from `last_state` [B,MAX_OBJ,4] into states [B,S,...]."""
    return last_state[:, None] + np.cumsum(deltas, axis=1)


def rollout_deltas(
    model: DeltaModel,
    obs_history: np.ndarray,
    statics: np.ndarray,
    action: np.ndarray,
    n_steps: int,
) -> np.ndarray:
    """Autoregressive rollout: deltas [B, n_steps, MAX_OBJ, 4].

    Each predicted frame is appended to the history (oldest frame dropped, so the model always
    sees the window length it was trained on) and fed back in; this is how errors compound in
    a real rollout, which is exactly what multi-step metrics must measure. Columns 4..7 (angle,
    angular velocity, shape, size) are carried forward from the last observed frame unchanged.
    Padded slots (size == 0) are forced to zero delta so a model can never move a ghost object.
    The `action` is passed on every step: it was applied at frame 0 and is context, not a
    repeated push.
    """
    if obs_history.ndim != 4 or obs_history.shape[2] != MAX_OBJ:
        raise ValueError(f"obs_history must be [B,H,{MAX_OBJ},8], got {obs_history.shape}")
    hist = np.array(obs_history, dtype=np.float64)
    valid = hist[:, -1, :, _SIZE_COL] > 0.0
    out = np.zeros((hist.shape[0], n_steps, MAX_OBJ, STATE_DIM), dtype=np.float64)
    for k in range(n_steps):
        delta = np.asarray(model.predict_delta(hist, statics, action), dtype=np.float64)
        delta = np.where(valid[..., None], delta, 0.0)
        out[:, k] = delta
        nxt = hist[:, -1].copy()
        nxt[..., :STATE_DIM] += delta
        hist = np.concatenate([hist[:, 1:], nxt[:, None]], axis=1)
    return out


class ConstantVelocity:
    """The floor: every object keeps its last observed velocity forever.

    dpos = v * FRAME_DT, dv = 0. It deliberately ignores gravity and contacts, so its error
    measures how much of the motion is "just inertia". For a free object in zero gravity it is
    exact, because Pymunk's semi-implicit Euler then reduces to x += v * DT with v constant.
    """

    name: str = "constant_velocity"

    def predict_delta(
        self, obs_history: np.ndarray, statics: np.ndarray, action: np.ndarray
    ) -> np.ndarray:
        vel = np.asarray(obs_history[:, -1, :, 2:4], dtype=np.float64)
        return np.concatenate([vel * FRAME_DT, np.zeros_like(vel)], axis=-1)

    def predict_states(self, batch: Batch, start: int, n_steps: int) -> np.ndarray:
        hist = np.asarray(batch["obs"][:, : start + 1], dtype=np.float64)
        deltas = rollout_deltas(self, hist, batch["statics"], batch["action"], n_steps)
        states = states_from_deltas(hist[:, -1, :, :STATE_DIM], deltas)
        return np.where(np.asarray(batch["mask"])[:, None, :, None], states, 0.0)


def _resolve_action(action: np.ndarray) -> Action | None:
    """Turn a stored action row back into the `Action` that produced the data.

    The dataset writer rounds every action to float32 *before* simulating, so the float32 row
    on disk is exactly the impulse that was run and can be replayed as-is. Replaying a float64
    action that the writer never used would not be harmless: contacts amplify a last-bit
    difference in the impulse into visible position error. object_id < 0 means "no action".
    """
    row = np.asarray(action, dtype=np.float64).reshape(3)
    if row[0] < 0:
        return None
    return Action.from_array(row)


class Oracle:
    """The ceiling: re-simulate in Pymunk with the true scene and true hidden properties.

    It always replays from t=0 rather than restarting from a mid-trajectory state: restarting
    Pymunk mid-way loses its cached contact/solver state (warm-started impulses, arbiters), so it
    is not bit-exact, whereas replaying the whole experiment is. Its error against stored data
    should be ~0 (float32 storage rounding only): that is the check that the dataset and the
    engine agree. A non-trivial Oracle error means the dataset is stale or mislabelled.
    """

    name: str = "oracle"
    privileged: bool = True
    """Opts in to the label entries (seed, preset) that the eval runner hides from models."""

    def predict_trajectory(
        self, scene_seed: int, preset: str, action: np.ndarray, n_frames: int = T
    ) -> np.ndarray:
        """Full re-simulated observations [n_frames, MAX_OBJ, 8] in float64."""
        scene = generate_scene(int(scene_seed), RANGES[preset])
        act = _resolve_action(action)
        return simulate(scene, act, n_frames=n_frames).obs

    def predict_states(self, batch: Batch, start: int, n_steps: int) -> np.ndarray:
        preset = str(batch["preset"])
        seeds = np.asarray(batch["scene_seed"])
        actions = np.asarray(batch["action"])
        out = np.zeros((len(seeds), n_steps, MAX_OBJ, STATE_DIM), dtype=np.float64)
        for b in range(len(seeds)):
            obs = self.predict_trajectory(int(seeds[b]), preset, actions[b], start + 1 + n_steps)
            out[b] = obs[start + 1 :, :, :STATE_DIM]
        return out


def scene_from_observation(
    obs0: np.ndarray,
    mask: np.ndarray,
    statics: np.ndarray,
    static_mask: np.ndarray,
    hidden: np.ndarray,
    seed: int = -1,
    gravity: tuple[float, float] = GRAVITY,
) -> Scene:
    """A `Scene` whose initial state is the observed frame `obs0` [MAX_OBJ, 8] and whose hidden
    properties are the candidate `hidden` [MAX_OBJ, 3]. Simulate it with `action=None`.

    This is how an engine-based model (FittedEngine) tests a hypothesis about mass/friction/
    elasticity: it does not need the scene seed, only what was observed. Frame 0 is already
    post-impulse, so no action is replayed.

    Fidelity (measured, 50 train scenes, default actions, true hidden values, 100 frames):
    - float64 frame 0: bit-identical until the first contact, then rounding-level drift
      (max position error ~1e-3 px; worst single value seen ~5e-3 px). It is NOT bit-exact
      because Pymunk's bounding-box tree stores velocity-expanded bounds computed when a shape
      is inserted: the original body is inserted slow and then kicked, this one is inserted
      already fast, so the tree (and the order contact pairs are solved in) differs. Setting
      the velocity after insertion reproduces the original exactly, which confirms the cause.
    - float32-stored frame 0: median max error ~1e-4 px, worst ~7e-3 px.
    Both are far below any model error we care about, so this is a faithful hypothesis tester.
    """
    obs0 = np.asarray(obs0, dtype=np.float64)
    hidden = np.asarray(hidden, dtype=np.float64)
    objects = tuple(
        ObjectSpec(
            shape_type=int(round(obs0[i, 6])),
            size=float(obs0[i, 7]),
            x=float(obs0[i, 0]),
            y=float(obs0[i, 1]),
            vx=float(obs0[i, 2]),
            vy=float(obs0[i, 3]),
            angle=float(obs0[i, 4]),
            angular_velocity=float(obs0[i, 5]),
            mass=float(hidden[i, 0]),
            friction=float(hidden[i, 1]),
            elasticity=float(hidden[i, 2]),
        )
        for i in range(MAX_OBJ)
        if mask[i]
    )
    st = np.asarray(statics, dtype=np.float64)
    static_specs = tuple(
        StaticSpec(int(round(st[j, 0])), *(float(v) for v in st[j, 1:5]))
        for j in range(st.shape[0])
        if static_mask[j]
    )
    return Scene(seed=seed, objects=objects, statics=static_specs, gravity=gravity)


class FittedEngine:
    """STUB (Milestone 2): the true engine with hidden properties fitted from experiments.

    WHY it matters: this is the strong baseline a learned world model must justify itself
    against. If system identification with the real simulator already predicts well, a learned
    model needs to be better, cheaper or more general to be worth it. It also tells us which
    properties are identifiable from which experiments (e.g. elasticity is unobservable from an
    experiment with no bounce; friction from one with no sliding), which is what an active
    learner should be choosing experiments to reveal.

    TODO(Milestone 2):
    - `fit(experiments)`: all experiments come from ONE scene (same objects/statics, different
      actions). For each object search mass/friction/elasticity (grid search first, CMA-ES if
      the grid is too coarse), minimising the trajectory error of
      `simulate(scene_from_observation(obs[0], ..., hidden=candidate), None)` against each
      observed experiment. Objects interact, so either fit jointly or coordinate-descend over
      objects. Search bounds must span train AND OOD ranges (mass 0.5..5, friction 0.1..1,
      elasticity 0.1..0.95), otherwise OOD scenes are unfittable by construction rather than by
      lack of evidence. Mass is only identifiable relative to other objects (or via the known
      impulse magnitude), so the error should include the action's object.
    - `predict_states(batch, start, n_steps)`: fit per scene, then replay from frame 0 with the
      fitted properties (same reason as `Oracle`: replays from t=0 are the faithful ones).
    """

    name: str = "fitted_engine"
    # Not privileged: it must fit hidden properties from observations, never read them.

    def fit(self, experiments: list[dict[str, np.ndarray]]) -> np.ndarray:
        """Fitted hidden properties [MAX_OBJ, 3] (mass, friction, elasticity), zero-padded."""
        raise NotImplementedError("FittedEngine.fit is Milestone 2")

    def predict_states(self, batch: Batch, start: int, n_steps: int) -> np.ndarray:
        raise NotImplementedError("FittedEngine.predict_states is Milestone 2")
