"""Observations expose state only; hidden properties are never leaked into `obs`."""

from __future__ import annotations

import math

import numpy as np

from curio.env import (
    HIDDEN_FEATURES,
    OBS_DIM,
    OBS_FEATURES,
    RANGES,
    Action,
    ObjectSpec,
    Scene,
    generate_scene,
    sample_action,
    simulate,
)
from curio.env.generator import boundary_statics
from curio.env.scene import BOX, CIRCLE
from curio.utils.seeding import action_rng


def _hand_scene(friction: float, elasticity: float, gravity: tuple[float, float]) -> Scene:
    objs = (
        ObjectSpec(CIRCLE, 20.0, 200.0, 300.0, 10.0, -5.0, 0.3, 0.5, 1.5, friction, elasticity),
        ObjectSpec(BOX, 25.0, 500.0, 200.0, -20.0, 0.0, 1.1, -0.2, 0.8, 0.3, 0.4),
    )
    return Scene(seed=-1, objects=objs, statics=boundary_statics(), gravity=gravity)


def test_feature_layout() -> None:
    assert OBS_DIM == 8 == len(OBS_FEATURES)
    assert not set(OBS_FEATURES) & set(HIDDEN_FEATURES)


def test_frame0_is_spec_state_plus_impulse() -> None:
    scene = _hand_scene(0.3, 0.5, (0.0, -900.0))
    action = Action(object_id=0, angle=math.pi / 3, magnitude=450.0)
    tr = simulate(scene, action)
    jx, jy = action.impulse
    for i, o in enumerate(scene.objects):
        dvx, dvy = (jx / o.mass, jy / o.mass) if i == action.object_id else (0.0, 0.0)
        expected = [
            o.x,
            o.y,
            o.vx + dvx,
            o.vy + dvy,
            o.angle,
            o.angular_velocity,
            o.shape_type,
            o.size,
        ]
        np.testing.assert_allclose(tr.obs[0, i], expected, rtol=1e-12, atol=1e-9)
    assert not tr.contacts[0].any()
    np.testing.assert_array_equal(tr.action, action.to_array())


def test_no_action_array() -> None:
    tr = simulate(_hand_scene(0.3, 0.5, (0.0, -900.0)), None)
    np.testing.assert_array_equal(tr.action, [-1.0, 0.0, 0.0])


def test_zero_gravity_free_object_moves_ballistically() -> None:
    scene = _hand_scene(0.3, 0.5, (0.0, 0.0))
    scene = Scene(seed=-1, objects=scene.objects[:1], statics=scene.statics, gravity=(0.0, 0.0))
    tr = simulate(scene, None, n_frames=10)
    o = scene.objects[0]
    t = np.arange(10) * 2 / 120
    np.testing.assert_allclose(tr.obs[:10, 0, 0], o.x + o.vx * t, atol=1e-6)
    np.testing.assert_allclose(tr.obs[:10, 0, 1], o.y + o.vy * t, atol=1e-6)


def test_hidden_only_props_do_not_change_frame0() -> None:
    action = Action(object_id=0, angle=0.0, magnitude=300.0)
    a = simulate(_hand_scene(0.1, 0.2, (0.0, -900.0)), action)
    b = simulate(_hand_scene(0.6, 0.7, (0.0, -900.0)), action)
    np.testing.assert_array_equal(a.obs[0], b.obs[0])
    assert not np.array_equal(a.hidden, b.hidden)


def test_static_columns_constant_and_no_hidden_column() -> None:
    for preset in ("train", "ood_mass", "ood_objects"):
        for seed in range(5):
            scene = generate_scene(seed, RANGES[preset])
            tr = simulate(scene, sample_action(action_rng(seed), scene.n_objects))
            n = scene.n_objects
            assert (tr.obs[:, :n, 6] == tr.obs[0, :n, 6]).all()
            assert (tr.obs[:, :n, 7] == tr.obs[0, :n, 7]).all()
            for i in range(n):
                for h in range(3):
                    hidden_col = np.full(tr.obs.shape[0], tr.hidden[i, h])
                    for f in range(OBS_DIM):
                        assert not np.allclose(tr.obs[:, i, f], hidden_col), (preset, seed, i, f)
