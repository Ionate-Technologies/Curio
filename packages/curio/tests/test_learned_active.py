"""Tests of the learned-ensemble engine and its strategies (tiny untrained members, fast)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch

from curio.active.engines import EXPERIMENT_KEYS, InferenceEngine, SampleEngine, observe_scene
from curio.active.learned import (
    PRIOR_LOGMASS_VAR,
    LatentBelief,
    LatentEnsembleEngine,
    n_pushes,
    prior_logmass_variance,
)
from curio.active.learned_loop import run_learned_loop
from curio.active.learned_strategies import (
    EnsembleDisagreementStrategy,
    EnsembleInfoGainStrategy,
    NaiveEnsembleDisagreementStrategy,
    NaiveEnsembleInfoGainStrategy,
    logmass_variance,
)
from curio.active.loop import heldout_actions_for, run_active_loop, run_experiment
from curio.active.strategies import ExperimentContext, RandomStrategy
from curio.env.generator import RANGES, generate_scene
from curio.env.scene import MAX_OBJ
from curio.models.latent_dynamics import LatentDynamics

Z_DIM = 4


def tiny_member(seed: int, mass_slope: float = 0.0) -> LatentDynamics:
    """An untrained LatentDynamics; `mass_slope` != 0 makes log-mass depend on z. The head's
    bias is set non-zero so the engine's untrained-head guard accepts it."""
    torch.manual_seed(seed)
    m = LatentDynamics(
        dynamics={"hidden_dim": 16, "n_message_passing": 1, "history": 2},
        encoder={"z_dim": Z_DIM, "hidden_dim": 8},
        impulse_head=True,
    )
    with torch.no_grad():
        m.inv_mass_head.weight.normal_(0.0, mass_slope)
        m.inv_mass_head.bias.fill_(0.1)
        m.encoder.prior_z.normal_(0.0, 1.0)
    return m.eval()


def make_engine(k: int, mass_slope: float = 0.0) -> LatentEnsembleEngine:
    return LatentEnsembleEngine([tiny_member(s, mass_slope) for s in range(k)])


@pytest.fixture(scope="module")
def scene():
    return generate_scene(7, RANGES["train"])


EXP_FRAMES = 30


def context_for(scene, engine, n_exp: int = 1, acts=None) -> ExperimentContext:
    view = observe_scene(scene)
    if acts is None:
        acts = heldout_actions_for(scene.seed, n_exp, scene.n_objects)
    exps = [run_experiment(scene, a, EXP_FRAMES) for a in acts]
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
    assert np.allclose(NaiveEnsembleDisagreementStrategy(horizon=5).scores(cands, ctx), 0.0)
    assert np.allclose(NaiveEnsembleInfoGainStrategy(horizon=5).scores(cands, ctx), 0.0)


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
    s = NaiveEnsembleDisagreementStrategy(horizon=4)
    assert s.select(cands, ctx, np.random.default_rng(0)) == 1
    assert np.argsort(s.scores(cands, ctx)).tolist() == [3, 0, 2, 1]


def test_info_gain_zero_when_outcome_cannot_move_beliefs(scene) -> None:
    # mass_slope 0: the impulse head ignores z, so no imagined outcome can change any member's
    # mass; members still disagree on the outcome (different weights), but info gain must be 0.
    eng = make_engine(3, mass_slope=0.0)
    ctx = context_for(scene, eng)
    cands = heldout_actions_for(scene.seed + 2, 5, scene.n_objects)
    ig = NaiveEnsembleInfoGainStrategy(horizon=6).scores(cands, ctx)
    assert np.allclose(ig, 0.0, atol=1e-9)
    assert NaiveEnsembleDisagreementStrategy(horizon=6).scores(cands, ctx).max() > 0


def test_info_gain_subsample_and_finite(scene) -> None:
    eng = make_engine(3, mass_slope=0.5)
    ctx = context_for(scene, eng, n_exp=2)
    cands = heldout_actions_for(scene.seed + 3, 8, scene.n_objects)
    s = NaiveEnsembleInfoGainStrategy(horizon=6, max_candidates=4).scores(cands, ctx)
    assert np.isfinite(s).sum() == 4 and np.isneginf(s).sum() == 4
    s = EnsembleInfoGainStrategy(horizon=EXP_FRAMES, max_candidates=4).scores(cands, ctx)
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
        EnsembleInfoGainStrategy(horizon=60),
        2,
        np.random.default_rng(0),
        engine=eng,
        n_candidates=4,
        n_frames=60,
    )
    assert eng.seen and all(keys == set(EXPERIMENT_KEYS) for keys in eng.seen)
    assert set(LatentBelief.__dataclass_fields__) == {
        "z",
        "mass",
        "mask",
        "experiments",
        "logmass_mean",  # the learned head's outputs (None without one), never labels
        "logmass_var",
    }


def test_deterministic_and_matches_reference_loop(scene) -> None:
    eng = make_engine(2, mass_slope=0.3)
    kw = {"engine": eng, "n_candidates": 6, "n_frames": 60}
    held = [run_experiment(scene, a, 60) for a in heldout_actions_for(scene.seed, 3, 3)]
    held = [h for h in held]  # the same list for every run
    a, _ = run_learned_loop(
        scene,
        EnsembleDisagreementStrategy(),
        2,
        np.random.default_rng(1),
        heldout=held,
        **kw,
    )
    b, _ = run_learned_loop(
        scene,
        EnsembleDisagreementStrategy(),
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


# --- prior-aware scores (audit fixes) ---------------------------------------------------------


def _on(action: np.ndarray, obj: int, magnitude: float | None = None) -> np.ndarray:
    out = np.array(action, dtype=np.float64)
    out[0] = obj
    if magnitude is not None:
        out[2] = magnitude
    return out


def test_prior_logmass_variance_matches_generator() -> None:
    # generate_scene draws mass uniformly on RANGES[preset].mass; check the closed form.
    lo, hi = RANGES["train"].mass
    mc = np.log(np.random.default_rng(0).uniform(lo, hi, 2_000_000)).var()
    assert PRIOR_LOGMASS_VAR == pytest.approx(mc, rel=5e-3)
    assert PRIOR_LOGMASS_VAR == pytest.approx(0.14586, abs=1e-4)
    assert prior_logmass_variance("ood_mass") != PRIOR_LOGMASS_VAR


def test_push_counts(scene) -> None:
    base = heldout_actions_for(scene.seed, 1, scene.n_objects)[0]
    acts = [_on(base, 0), _on(base, 0), _on(base, 1)]
    ctx = context_for(scene, make_engine(2, 0.05), acts=acts)
    want = np.zeros(MAX_OBJ, dtype=np.int64)
    want[:2] = [2, 1]
    np.testing.assert_array_equal(n_pushes(ctx.belief), want)
    view = observe_scene(scene)
    prior = make_engine(2, 0.05).prior(
        view["pre_obs"], view["mask"], view["statics"], view["static_mask"]
    )
    np.testing.assert_array_equal(n_pushes(prior), 0)


def test_zero_head_member_rejected() -> None:
    bad = tiny_member(1)
    with torch.no_grad():
        bad.inv_mass_head.weight.zero_()
        bad.inv_mass_head.bias.zero_()
    with pytest.raises(ValueError, match="all zero"):
        LatentEnsembleEngine([tiny_member(0), bad])


def test_unpushed_object_outranks_pushed_under_both_scores(scene) -> None:
    eng = make_engine(3, mass_slope=0.05)
    base = heldout_actions_for(scene.seed, 1, scene.n_objects)[0]
    ctx = context_for(scene, eng, acts=[_on(base, 0)])
    v = logmass_variance(eng, ctx.belief)
    assert v[1] == PRIOR_LOGMASS_VAR and v[0] < PRIOR_LOGMASS_VAR and v[0] >= eng.noise_floor
    cands = np.stack([_on(base, 0), _on(base, 1)])
    dis = EnsembleDisagreementStrategy().scores(cands, ctx)
    ig = EnsembleInfoGainStrategy(horizon=EXP_FRAMES).scores(cands, ctx)
    assert dis[1] > dis[0]
    assert ig[1] > ig[0]
    assert ig[1] > 0  # the first push of an object gains (the naive score went negative here)


def test_info_gain_first_push_positive_from_prior(scene) -> None:
    eng = make_engine(3, mass_slope=0.05)
    view = observe_scene(scene)
    args = (view["pre_obs"], view["mask"], view["statics"], view["static_mask"])
    ctx = ExperimentContext(*args, engine=eng, belief=eng.prior(*args))
    cands = heldout_actions_for(scene.seed + 4, 5, scene.n_objects)
    assert np.all(EnsembleInfoGainStrategy(horizon=EXP_FRAMES).scores(cands, ctx) > 0)


def test_info_gain_rejects_truncated_imagination(scene) -> None:
    eng = make_engine(2, mass_slope=0.05)
    ctx = context_for(scene, eng)
    cands = heldout_actions_for(scene.seed + 5, 2, scene.n_objects)
    with pytest.raises(ValueError, match="horizon"):
        EnsembleInfoGainStrategy(horizon=EXP_FRAMES - 10).scores(cands, ctx)


class LinearFakeEngine(LatentEnsembleEngine):
    """Every object moves linearly with the impulse magnitude, at a member-specific rate: a raw
    px^2 variance would scale with |J|^2."""

    def __init__(self) -> None:
        super().__init__([tiny_member(0)])

    def predict_batch(self, belief, pre_obs, mask, statics, static_mask, actions, n_frames):
        rate = np.array([0.8, 1.0, 1.3])[:, None, None, None]  # [K, 1, 1, 1]
        t = np.arange(n_frames)[None, None, :, None]
        mag = np.asarray(actions)[:, 2][None, :, None, None]
        out = np.zeros((3, len(actions), n_frames, MAX_OBJ, 8))
        out[..., :2] = np.asarray(pre_obs)[None, None, None, :, :2]
        out[..., 0] += rate * mag * t * 0.01 * (1 + np.arange(MAX_OBJ))
        return out


def test_disagreement_is_magnitude_free(scene) -> None:
    eng = make_engine(3, mass_slope=0.05)
    base = heldout_actions_for(scene.seed, 1, scene.n_objects)[0]
    ctx = context_for(scene, eng, acts=[_on(base, 0)])
    small, big = _on(base, 1, magnitude=base[2] * 0.5), _on(base, 1, magnitude=base[2] * 2.0)
    cands = np.stack([small, big])
    s = EnsembleDisagreementStrategy()
    p = s.primary(cands, ctx)
    assert p[0] == p[1] == PRIOR_LOGMASS_VAR
    # With outcomes linear in |J|, the normalised secondary term carries no |J|^2 scale.
    fake = ExperimentContext(**{**ctx.__dict__, "engine": LinearFakeEngine()})
    sec = EnsembleDisagreementStrategy(eps=1e-12).secondary(cands, fake)
    assert sec[0] > 0 and sec[0] == pytest.approx(sec[1], rel=1e-9)


def test_naive_strategies_still_selectable(scene) -> None:
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "scripts" / "run_active_learned.py"
    spec = importlib.util.spec_from_file_location("run_active_learned", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._OPTS.update(
        dis_secondary=0.1, dis_horizon=5, ig_horizon=6, ig_candidates=4, ig_naive_candidates=4
    )
    assert {"disagreement_naive", "info_gain_naive"} <= set(mod.NAMES)
    assert isinstance(mod.make_strategy("disagreement_naive"), NaiveEnsembleDisagreementStrategy)
    assert isinstance(mod.make_strategy("info_gain_naive"), NaiveEnsembleInfoGainStrategy)
    ctx = context_for(scene, make_engine(2, mass_slope=0.3))
    cands = heldout_actions_for(scene.seed + 6, 4, scene.n_objects)
    for name in ("disagreement_naive", "info_gain_naive"):
        idx = mod.make_strategy(name).select(cands, ctx, np.random.default_rng(0))
        assert 0 <= idx < 4
