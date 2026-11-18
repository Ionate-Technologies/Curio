"""Fitted engine: closed-form mass, simulator search, identifiability flags, prediction.

Hand-built scenes keep each property's evidence isolated (a push in free flight for mass, a
vertical drop for elasticity, a slide along the floor for friction) and tiny budgets keep the
whole file fast.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import numpy as np
import pytest

from curio.data.writer import default_action
from curio.env import Action, ObjectSpec, Scene, generate_scene, simulate
from curio.env.generator import boundary_statics
from curio.env.scene import BOX, CIRCLE, MAX_OBJ
from curio.models.baselines import FittedEngine as ReExported
from curio.models.fitted_engine import (
    PRIOR_MEAN,
    FitConfig,
    FittedEngine,
    fit_scene,
    impulse_mass_estimate,
    predict_experiment,
    rollout_hidden,
)

FAST = FitConfig(max_sims=400, horizon=60, max_passes=3)


class NoLabels(Mapping[str, np.ndarray]):
    """An experiment that fails the test if anything asks for a label."""

    def __init__(self, data: dict[str, np.ndarray]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> np.ndarray:
        assert key not in ("hidden", "scene_seed", "contacts", "preset"), f"read label {key!r}"
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def _obj(shape: int, size: float, x: float, y: float, **kw: float) -> ObjectSpec:
    props = {"mass": 1.0, "friction": 0.4, "elasticity": 0.5, **kw}
    return ObjectSpec(
        shape_type=shape,
        size=size,
        x=x,
        y=y,
        vx=0.0,
        vy=0.0,
        angle=0.0,
        angular_velocity=0.0,
        mass=props["mass"],
        friction=props["friction"],
        elasticity=props["elasticity"],
    )


def _experiments(scene: Scene, actions: list[Action], n_frames: int = 100) -> list[NoLabels]:
    out = []
    for a in actions:
        tr = simulate(scene, a, n_frames=n_frames)
        out.append(
            NoLabels(
                {
                    "obs": tr.obs.astype(np.float32),
                    "action": tr.action.astype(np.float32),
                    "mask": tr.mask,
                    "statics": tr.statics.astype(np.float32),
                    "static_mask": tr.static_mask,
                }
            )
        )
    return out


def _scene(*objects: ObjectSpec) -> Scene:
    return Scene(seed=-1, objects=objects, statics=boundary_statics())


def test_reexported_from_baselines() -> None:
    assert ReExported is FittedEngine
    assert not getattr(FittedEngine(), "privileged", False)


def test_replay_with_true_properties_is_bit_exact() -> None:
    """Inserting bodies with their pre-impulse velocity reproduces the recorded run exactly,
    contacts included (the plain `scene_from_observation` replay drifts after contacts)."""
    for seed in (3, 7, 11):
        scene = generate_scene(seed)
        tr = simulate(scene, default_action(seed, scene.n_objects))
        mass = tr.hidden[:, 0]
        pre = tr.obs[0, :, 2:4].copy()
        obj = int(tr.action[0])
        pre[obj] -= np.asarray(Action.from_array(tr.action).impulse) / mass[obj]
        obs, contacts = rollout_hidden(
            tr.obs[0], tr.mask, tr.statics, tr.static_mask, tr.hidden, 100, pre
        )
        np.testing.assert_array_equal(obs, tr.obs)
        assert contacts.any()


def test_mass_from_two_pushes_is_exact_and_one_push_is_close() -> None:
    scene = _scene(_obj(CIRCLE, 20.0, 400.0, 300.0, mass=2.3))
    two = _experiments(scene, [Action(0, 0.3, 500.0), Action(0, 2.0, 300.0)], n_frames=2)
    est = impulse_mass_estimate(two)
    assert est.exact[0]
    assert est.mass[0] == pytest.approx(2.3, rel=1e-4)
    # One push: v0 along the impulse is unknown but bounded by the generator's START_SPEED.
    one = impulse_mass_estimate(two[:1])
    assert not one.exact[0]
    assert one.lo[0] <= 2.3 <= one.hi[0]
    assert one.mass[0] == pytest.approx(2.3, rel=0.10)


def test_fit_recovers_elasticity_of_a_dropped_ball() -> None:
    """A ball pushed straight down bounces on the floor: rebound height reveals elasticity.
    Its motion is purely vertical, so friction has nothing to act on and is not identified."""
    scene = _scene(_obj(CIRCLE, 20.0, 400.0, 200.0, elasticity=0.65, friction=0.2))
    exps = _experiments(scene, [Action(0, -np.pi / 2, 200.0)])
    fit = fit_scene(exps, config=FAST)
    assert fit.hidden[0, 2] == pytest.approx(0.65, abs=0.03)
    assert fit.identified[0, 2]
    assert not fit.identified[0, 1]
    assert fit.hidden[0, 1] == pytest.approx(PRIOR_MEAN[1])


def test_fit_recovers_friction_of_a_sliding_box() -> None:
    """A box resting on the floor pushed sideways decelerates at friction * g."""
    scene = _scene(_obj(BOX, 20.0, 200.0, 23.5, friction=0.25, elasticity=0.2))
    exps = _experiments(scene, [Action(0, 0.0, 450.0)])
    fit = fit_scene(exps, config=FAST)
    assert fit.hidden[0, 1] == pytest.approx(0.25, abs=0.03)
    assert fit.identified[0, 1]


def test_untouched_object_is_flagged_not_identified() -> None:
    """Object 1 floats far from everything for the whole (short) horizon and is never pushed:
    nothing about it is identifiable, so it keeps the prior mean and is flagged."""
    scene = _scene(
        _obj(BOX, 20.0, 200.0, 23.5, friction=0.25),
        _obj(CIRCLE, 20.0, 600.0, 500.0, mass=3.0, friction=0.9, elasticity=0.9),
    )
    exps = _experiments(scene, [Action(0, 0.0, 450.0)], n_frames=20)
    fit = fit_scene(exps, config=FitConfig(max_sims=200, horizon=20, max_passes=2))
    assert not fit.identified[1].any()
    np.testing.assert_allclose(fit.hidden[1], PRIOR_MEAN)
    assert fit.sensitivity[1, 1] == 0.0 and fit.sensitivity[1, 2] == 0.0
    assert fit.identified[0, 0]  # the pushed box's mass is pinned by its impulse
    assert (fit.hidden[2:] == 0).all() and not fit.identified[2:].any()


def test_fit_is_deterministic() -> None:
    scene = _scene(_obj(BOX, 20.0, 200.0, 23.5, friction=0.25))
    exps = _experiments(scene, [Action(0, 0.0, 450.0)], n_frames=40)
    cfg = FitConfig(max_sims=120, horizon=40, max_passes=2)
    a = fit_scene(exps, rng=np.random.default_rng(1), config=cfg)
    b = fit_scene(exps, rng=np.random.default_rng(2), config=cfg)
    np.testing.assert_array_equal(a.hidden, b.hidden)
    assert a.loss == b.loss and a.n_sims == b.n_sims <= cfg.max_sims


def test_held_out_prediction_beats_prior_mean() -> None:
    scene = _scene(_obj(BOX, 20.0, 200.0, 23.5, mass=0.6, friction=0.15, elasticity=0.2))
    fit_exps = _experiments(scene, [Action(0, 0.0, 300.0)])
    held = _experiments(scene, [Action(0, 0.4, 250.0)])[0]
    fit = fit_scene(fit_exps, config=FAST)
    true = np.asarray(held["obs"], dtype=np.float64)
    args = (held["obs"][0], held["mask"], held["statics"], held["static_mask"], 100)
    pred = predict_experiment(fit, *args, action=held["action"])
    prior = np.where(held["mask"][:, None], PRIOR_MEAN, 0.0)
    base = predict_experiment(prior, *args, action=held["action"])
    err_fit = np.linalg.norm(pred[:, 0, :2] - true[:, 0, :2], axis=-1).mean()
    err_prior = np.linalg.norm(base[:, 0, :2] - true[:, 0, :2], axis=-1).mean()
    assert err_fit < 0.2 * err_prior


def test_predict_states_shapes_and_requires_fit() -> None:
    scene = _scene(_obj(BOX, 20.0, 200.0, 23.5), _obj(CIRCLE, 15.0, 500.0, 300.0))
    exps = _experiments(scene, [Action(0, 0.0, 300.0), Action(1, 1.0, 200.0)], n_frames=30)
    with pytest.raises(NotImplementedError):
        FittedEngine().predict_states({}, 0, 5)
    engine = FittedEngine.for_scene(exps, config=FitConfig(max_sims=60, horizon=30))
    batch = {k: np.stack([e[k] for e in exps]) for k in exps[0]}
    for start in (0, 5):
        out = engine.predict_states(batch, start, 10)
        assert out.shape == (2, 10, MAX_OBJ, 4)
        assert (out[:, :, 2:] == 0).all()
