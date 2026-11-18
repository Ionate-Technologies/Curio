"""Baselines: constant velocity is exact in free flight (the floor); the oracle is the ceiling."""

from __future__ import annotations

import numpy as np
import pytest

from curio.data.writer import default_action
from curio.env import (
    FRAME_DT,
    MAX_OBJ,
    RANGES,
    ObjectSpec,
    Scene,
    Trajectory,
    generate_scene,
    simulate,
)
from curio.env.generator import boundary_statics
from curio.env.scene import CIRCLE
from curio.models.baselines import (
    ConstantVelocity,
    FittedEngine,
    Oracle,
    rollout_deltas,
    scene_from_observation,
)

SEEDS = (3, 7, 11)


def _batch(trs: list[Trajectory], preset: str, dtype: type = np.float32) -> dict:
    """Mimic the dataset batch format (float32 storage by default)."""
    return {
        "obs": np.stack([t.obs for t in trs]).astype(dtype),
        "mask": np.stack([t.mask for t in trs]),
        "contacts": np.stack([t.contacts for t in trs]),
        "action": np.stack([t.action for t in trs]).astype(dtype),
        "hidden": np.stack([t.hidden for t in trs]).astype(dtype),
        "scene_seed": np.array([t.scene_seed for t in trs], dtype=np.int64),
        "statics": np.stack([t.statics for t in trs]).astype(dtype),
        "static_mask": np.stack([t.static_mask for t in trs]),
        "preset": preset,
    }


def _default_trajs(preset: str = "train", n_frames: int = 100) -> list[Trajectory]:
    out = []
    for seed in SEEDS:
        # The writer's default action is float32-exact, exactly as stored in shards.
        scene = generate_scene(seed, RANGES[preset])
        out.append(simulate(scene, default_action(seed, scene.n_objects), n_frames))
    return out


def _free_scene(gravity: tuple[float, float]) -> Scene:
    # Centre of an 800x600 box, radius 20, moving (120, -80) px/s for 99 frames (1.65 s):
    # it ends near (598, 168), far from every wall, so it never touches anything.
    obj = ObjectSpec(CIRCLE, 20.0, 400.0, 300.0, 120.0, -80.0, 0.3, 2.0, 1.0, 0.3, 0.5)
    return Scene(seed=-1, objects=(obj,), statics=boundary_statics(), gravity=gravity)


def test_constant_velocity_exact_for_free_object_without_gravity() -> None:
    tr = simulate(_free_scene((0.0, 0.0)), None, n_frames=100)
    assert not tr.contacts.any()
    assert tr.obs[0, 0, 5] == 2.0  # it really spins, which CV must not be confused by
    batch = _batch([tr], "train", dtype=np.float64)
    pred = ConstantVelocity().predict_states(batch, start=0, n_steps=99)
    # Residual: Pymunk adds v*DT twice per frame while CV adds v*FRAME_DT once and integrates
    # with a cumsum, so only the summation order differs (observed: x and both velocities
    # bit-exact, y off by at most 1.2e-12 px).
    np.testing.assert_allclose(pred[0, :, 0], tr.obs[1:, 0, :4], rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(pred[0, :, 1:], 0.0)


def test_constant_velocity_ignores_gravity() -> None:
    tr = simulate(_free_scene((0.0, -900.0)), None, n_frames=20)
    batch = _batch([tr], "train", dtype=np.float64)
    pred = ConstantVelocity().predict_states(batch, start=0, n_steps=19)
    np.testing.assert_allclose(pred[0, :, 0, 3], tr.obs[0, 0, 3])  # vy never changes
    # The true one-frame velocity change in free fall is exactly g * FRAME_DT.
    assert pred[0, 0, 0, 3] - tr.obs[1, 0, 3] == pytest.approx(900.0 * FRAME_DT)
    assert np.abs(pred[0, :, 0, :2] - tr.obs[1:, 0, :2]).max() > 1.0


def test_constant_velocity_delta_shapes_and_padding() -> None:
    batch = _batch(_default_trajs(), "train")
    cv = ConstantVelocity()
    delta = cv.predict_delta(batch["obs"][:, :3], batch["statics"], batch["action"])
    assert delta.shape == (len(SEEDS), MAX_OBJ, 4)
    assert (delta[~batch["mask"]] == 0.0).all()
    expected = batch["obs"][:, 2, :, 2:4].astype(np.float64) * FRAME_DT
    np.testing.assert_allclose(delta[..., :2], expected, rtol=1e-12)
    np.testing.assert_array_equal(delta[..., 2:], 0.0)
    states = cv.predict_states(batch, start=10, n_steps=50)
    assert states.shape == (len(SEEDS), 50, MAX_OBJ, 4)
    assert (states[np.broadcast_to(~batch["mask"][:, None], states.shape[:3])] == 0.0).all()


class _OnesModel:
    """A deliberately bad model that moves every slot, including padded ones."""

    def predict_delta(
        self, obs_history: np.ndarray, statics: np.ndarray, action: np.ndarray
    ) -> np.ndarray:
        return np.ones((obs_history.shape[0], MAX_OBJ, 4))


def test_rollout_deltas_shapes_window_and_padding() -> None:
    batch = _batch(_default_trajs(), "train")
    hist = batch["obs"][:, :4]
    out = rollout_deltas(_OnesModel(), hist, batch["statics"], batch["action"], n_steps=7)
    assert out.shape == (len(SEEDS), 7, MAX_OBJ, 4)
    pad = np.broadcast_to(~batch["mask"][:, None], out.shape[:3])
    assert (out[pad] == 0.0).all()  # ghost slots never move
    assert (out[np.broadcast_to(batch["mask"][:, None], out.shape[:3])] == 1.0).all()
    with pytest.raises(ValueError):
        rollout_deltas(_OnesModel(), hist[:, 0], batch["statics"], batch["action"], 1)


def test_oracle_reproduces_simulate_exactly() -> None:
    trs = _default_trajs()
    oracle = Oracle()
    for tr in trs:
        obs = oracle.predict_trajectory(tr.scene_seed, "train", tr.action)
        np.testing.assert_array_equal(obs, tr.obs)


def test_oracle_error_vs_float32_data_is_storage_rounding_only() -> None:
    trs = _default_trajs()
    batch = _batch(trs, "train")  # float32 obs AND float32 action, as on disk
    pred = Oracle().predict_states(batch, start=5, n_steps=40)
    assert pred.shape == (len(SEEDS), 40, MAX_OBJ, 4)
    # The stored float32 action is exactly the impulse the writer ran, so the replay is
    # bit-exact against the float64 source...
    truth64 = np.stack([t.obs[6:46, :, :4] for t in trs])
    np.testing.assert_array_equal(pred, truth64)
    # ...and its error against the stored float32 copy is pure rounding.
    err = np.abs(pred - batch["obs"][:, 6:46, :, :4])
    assert err.max() < 1e-3


def test_oracle_ood_preset_and_no_action() -> None:
    scene = generate_scene(5, RANGES["ood_objects"])
    tr = simulate(scene, None, n_frames=30)
    obs = Oracle().predict_trajectory(5, "ood_objects", tr.action, n_frames=30)
    np.testing.assert_array_equal(obs, tr.obs)


def test_scene_from_observation_tracks_original() -> None:
    for tr in _default_trajs():
        scene = scene_from_observation(
            tr.obs[0], tr.mask, tr.statics, tr.static_mask, tr.hidden, seed=tr.scene_seed
        )
        assert scene.n_objects == int(tr.mask.sum())
        assert scene.statics == generate_scene(tr.scene_seed, RANGES["train"]).statics
        replay = simulate(scene, None)
        np.testing.assert_array_equal(replay.obs[0], tr.obs[0])
        np.testing.assert_array_equal(replay.hidden, tr.hidden)
        # Not bit-exact after the first contact (Pymunk's BB tree depends on the velocity at
        # insertion time, see the docstring), but the drift is rounding-level.
        assert np.abs(replay.obs[..., :2] - tr.obs[..., :2]).max() < 0.05


def test_scene_from_observation_is_exact_without_contacts() -> None:
    tr = simulate(_free_scene((0.0, -900.0)), None, n_frames=20)
    scene = scene_from_observation(tr.obs[0], tr.mask, tr.statics, tr.static_mask, tr.hidden)
    np.testing.assert_array_equal(simulate(scene, None, n_frames=20).obs, tr.obs)


def test_fitted_engine_needs_a_scene_to_fit() -> None:
    """Re-exported from `curio.models.fitted_engine`; without fitted experiments it raises
    NotImplementedError so the eval runner shows it as pending (see test_fitted_engine.py)."""
    batch = _batch(_default_trajs(n_frames=10), "train")
    engine = FittedEngine()
    assert engine.name == "fitted_engine"
    assert not getattr(engine, "privileged", False)
    with pytest.raises(NotImplementedError):
        engine.predict_states(batch, 0, 5)
