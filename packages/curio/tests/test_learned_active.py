"""Tests of the learned-ensemble engine and its strategies (tiny untrained members, fast)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch

from curio.active.engines import EXPERIMENT_KEYS, InferenceEngine, SampleEngine, observe_scene
from curio.active.learned import LatentBelief, LatentEnsembleEngine
from curio.active.learned_loop import run_learned_loop
from curio.active.learned_strategies import (
    EnsembleDisagreementStrategy,
    EnsembleInfoGainStrategy,
)
from curio.active.loop import heldout_actions_for, run_active_loop, run_experiment
from curio.active.strategies import ExperimentContext, RandomStrategy
from curio.env.generator import RANGES, generate_scene
from curio.env.scene import MAX_OBJ
from curio.models.latent_dynamics import LatentDynamics

Z_DIM = 4


def tiny_member(seed: int, mass_slope: float = 0.0) -> LatentDynamics:
    """An untrained LatentDynamics; `mass_slope` != 0 makes log-mass depend on z."""
    torch.manual_seed(seed)
    m = LatentDynamics(
        dynamics={"hidden_dim": 16, "n_message_passing": 1, "history": 2},
        encoder={"z_dim": Z_DIM, "hidden_dim": 8},
        impulse_head=True,
    )
    with torch.no_grad():
        m.inv_mass_head.weight.normal_(0.0, mass_slope)
        m.encoder.prior_z.normal_(0.0, 1.0)
    return m.eval()


def make_engine(k: int, mass_slope: float = 0.0) -> LatentEnsembleEngine:
    return LatentEnsembleEngine([tiny_member(s, mass_slope) for s in range(k)])


@pytest.fixture(scope="module")
def scene():
    return generate_scene(7, RANGES["train"])


def context_for(scene, engine, n_exp: int = 1) -> ExperimentContext:
    view = observe_scene(scene)
    acts = heldout_actions_for(scene.seed, n_exp, scene.n_objects)
    exps = [run_experiment(scene, a, 30) for a in acts]
    belief = engine.update([{k: e[k] for k in EXPERIMENT_KEYS} for e in exps])
    return ExperimentContext(
        obs0=view["pre_obs"],
        mask=view["mask"],
        statics=view["statics"],
        static_mask=view["static_mask"],
        engine=engine,
        belief=belief,
    )


def test_protocol_and_shapes(scene) -> None:
    eng = make_engine(3, mass_slope=0.3)
    assert isinstance(eng, InferenceEngine) and isinstance(eng, SampleEngine)
    view = observe_scene(scene)
    args = (view["pre_obs"], view["mask"], view["statics"], view["static_mask"])
    prior = eng.prior(*args)
    assert prior.z.shape == (3, MAX_OBJ, Z_DIM)
    ctx = context_for(scene, eng)
    b = ctx.belief
    act = heldout_actions_for(scene.seed, 4, scene.n_objects)
    assert eng.predict(b, *args, act[0], 12).shape == (12, MAX_OBJ, 8)
    assert eng.predict_samples(b, *args, act[0], 12).shape == (3, 12, MAX_OBJ, 8)
    assert eng.predict_batch(b, *args, act, 5).shape == (3, 4, 5, MAX_OBJ, 8)
    est, unc = eng.property_estimate(b), eng.uncertainty(b)
    m = view["mask"]
    assert est.shape == unc.shape == (MAX_OBJ, 3)
    assert np.all(est[m, 0] > 0) and np.all(np.isnan(est[m, 1:]))
    assert np.all(est[~m] == 0) and np.all(unc[m, 0] >= 0)
    # frame 0 is the post-impulse frame: the pushed object's velocity changed
    obj = int(act[0, 0])
    p = eng.predict(b, *args, act[0], 2)
    assert not np.allclose(p[0, obj, 2:4], view["pre_obs"][obj, 2:4])


def test_single_member_has_zero_spread(scene) -> None:
    eng = make_engine(1, mass_slope=0.3)
    ctx = context_for(scene, eng)
    assert np.all(eng.uncertainty(ctx.belief)[:, 0] == 0)
    cands = heldout_actions_for(scene.seed + 1, 6, scene.n_objects)
    assert np.allclose(EnsembleDisagreementStrategy(horizon=5).scores(cands, ctx), 0.0)
    assert np.allclose(EnsembleInfoGainStrategy(horizon=5).scores(cands, ctx), 0.0)


class FakeEngine(LatentEnsembleEngine):
    """Members' predictions are canned: candidate c has member spread `spread[c]`."""

    def __init__(self, spread: Sequence[float]) -> None:
        super().__init__([tiny_member(0)])
        self.spread = np.asarray(spread, dtype=float)

    def predict_batch(self, belief, pre_obs, mask, statics, static_mask, actions, n_frames):
        out = np.zeros((3, len(actions), n_frames, MAX_OBJ, 8))
        for c in range(len(actions)):
            out[:, c, :, :, 0] = (np.array([-1.0, 0.0, 1.0]) * self.spread[c])[:, None, None]
        return out


def test_disagreement_picks_largest_member_variance(scene) -> None:
    eng = FakeEngine([0.5, 3.0, 1.0, 0.0])
    ctx = context_for(scene, make_engine(1))
    ctx = ExperimentContext(**{**ctx.__dict__, "engine": eng})
    cands = heldout_actions_for(scene.seed, 4, scene.n_objects)
    s = EnsembleDisagreementStrategy(horizon=4)
    assert s.select(cands, ctx, np.random.default_rng(0)) == 1
    assert np.argsort(s.scores(cands, ctx)).tolist() == [3, 0, 2, 1]


def test_info_gain_zero_when_outcome_cannot_move_beliefs(scene) -> None:
    # mass_slope 0: the impulse head ignores z, so no imagined outcome can change any member's
    # mass; members still disagree on the outcome (different weights), but info gain must be 0.
    eng = make_engine(3, mass_slope=0.0)
    ctx = context_for(scene, eng)
    cands = heldout_actions_for(scene.seed + 2, 5, scene.n_objects)
    ig = EnsembleInfoGainStrategy(horizon=6).scores(cands, ctx)
    assert np.allclose(ig, 0.0, atol=1e-9)
    assert EnsembleDisagreementStrategy(horizon=6).scores(cands, ctx).max() > 0


def test_info_gain_subsample_and_finite(scene) -> None:
    eng = make_engine(3, mass_slope=0.5)
    ctx = context_for(scene, eng, n_exp=2)
    cands = heldout_actions_for(scene.seed + 3, 8, scene.n_objects)
    s = EnsembleInfoGainStrategy(horizon=6, max_candidates=4).scores(cands, ctx)
    assert np.isfinite(s).sum() == 4 and np.isneginf(s).sum() == 4


class RecordingEngine(LatentEnsembleEngine):
    seen: list[set[str]]

    def update(self, experiments):
        self.seen.extend(set(e) for e in experiments)
        return super().update(experiments)


def test_no_hidden_labels_reach_engine(scene) -> None:
    eng = RecordingEngine([tiny_member(0, 0.3), tiny_member(1, 0.3)])
    eng.seen = []
    run_learned_loop(
        scene,
        EnsembleInfoGainStrategy(horizon=5),
        2,
        np.random.default_rng(0),
        engine=eng,
        n_candidates=4,
        n_frames=60,
    )
    assert eng.seen and all(keys == set(EXPERIMENT_KEYS) for keys in eng.seen)
    assert set(LatentBelief.__dataclass_fields__) == {"z", "mass", "mask", "experiments"}


def test_deterministic_and_matches_reference_loop(scene) -> None:
    eng = make_engine(2, mass_slope=0.3)
    kw = {"engine": eng, "n_candidates": 6, "n_frames": 60}
    held = [run_experiment(scene, a, 60) for a in heldout_actions_for(scene.seed, 3, 3)]
    held = [h for h in held]  # the same list for every run
    a, _ = run_learned_loop(
        scene,
        EnsembleDisagreementStrategy(horizon=5),
        2,
        np.random.default_rng(1),
        heldout=held,
        **kw,
    )
    b, _ = run_learned_loop(
        scene,
        EnsembleDisagreementStrategy(horizon=5),
        2,
        np.random.default_rng(1),
        heldout=held,
        **kw,
    )
    assert np.array_equal(a.actions, b.actions)
    assert np.array_equal(a.heldout_error, b.heldout_error)
    ref = run_active_loop(scene, RandomStrategy(), 2, np.random.default_rng(1), heldout=held, **kw)
    mine, kept = run_learned_loop(
        scene,
        RandomStrategy(),
        2,
        np.random.default_rng(1),
        heldout=held,
        keep_member_predictions=True,
        **kw,
    )
    assert np.array_equal(ref.actions, mine.actions)
    assert np.allclose(ref.mass_rel_error, mine.mass_rel_error)
    assert np.allclose(ref.heldout_error, mine.heldout_error, rtol=1e-4, atol=1e-3)
    assert len(kept) == 3 and kept[0].shape[:2] == (2, 3)
