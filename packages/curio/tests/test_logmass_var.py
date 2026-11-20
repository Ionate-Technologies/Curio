"""The learned log-mass variance head: model, loss, frozen training stage, engine and strategies."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from curio.active.engines import EXPERIMENT_KEYS, observe_scene
from curio.active.learned import LatentEnsembleEngine
from curio.active.learned_loop import run_learned_loop
from curio.active.learned_strategies import (
    EnsembleDisagreementStrategy,
    EnsembleInfoGainStrategy,
    LearnedDisagreementStrategy,
    LearnedInfoGainStrategy,
)
from curio.active.loop import heldout_actions_for, run_experiment
from curio.active.strategies import ExperimentContext
from curio.env.generator import RANGES, generate_scene
from curio.env.scene import MAX_OBJ, MAX_STATIC, OBS_DIM
from curio.eval.calibration import logmass_interval_sums
from curio.models.context_encoder import ContextEncoder, push_counts
from curio.models.latent_dynamics import (
    LOGMASS_QUALITY_FEATURES,
    LV_MAX,
    LV_MIN,
    LatentDynamics,
    experiment_proximity,
    logmass_inputs,
)
from curio.train.context_trainer import (
    ContextConfig,
    infer_z_budget,
    logmass_nll,
    logmass_queries,
    pre_impulse_frame,
    train_context,
    validate_logmass,
)
from curio.train.trainer import TrainConfig, load_checkpoint, save_checkpoint
from curio.utils.seeding import seed_everything

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_context_trainer import _impulse_scenes  # noqa: E402

TINY = {
    "dynamics": {"hidden_dim": 16, "n_message_passing": 1, "history": 2},
    "encoder": {"z_dim": 4, "hidden_dim": 8},
}


def var_member(
    seed: int, mass_slope: float = 0.3, var_scale: float = 0.0, features: str = "counts"
) -> LatentDynamics:
    """A tiny member with both heads; `var_scale` != 0 randomises the variance head's last
    layer so it is not at its init."""
    torch.manual_seed(seed)
    m = LatentDynamics(**TINY, impulse_head=True, logmass_var_head=True, logmass_features=features)
    with torch.no_grad():
        m.inv_mass_head.weight.normal_(0.0, mass_slope)
        m.inv_mass_head.bias.fill_(0.1)
        m.encoder.prior_z.normal_(0.0, 1.0)
        m.logmass_var_net[2].weight.normal_(0.0, var_scale)
    return m.eval()


def plain_member(seed: int) -> LatentDynamics:
    torch.manual_seed(seed)
    m = LatentDynamics(**TINY, impulse_head=True)
    with torch.no_grad():
        m.inv_mass_head.weight.normal_(0.0, 0.3)
        m.inv_mass_head.bias.fill_(0.1)
        m.encoder.prior_z.normal_(0.0, 1.0)
    return m.eval()


# --- model --------------------------------------------------------------------------------------


def test_flag_off_keeps_old_kwargs_and_checkpoints(tmp_path: Path) -> None:
    old = LatentDynamics(**TINY, impulse_head=True)
    assert "logmass_var_head" not in old.hparams()
    assert not any(k.startswith("logmass_var_net.") for k in old.state_dict())
    save_checkpoint(tmp_path / "old.pt", old, name="o", config={}, provenance={}, step=0, val={})
    loaded, _ = load_checkpoint(tmp_path / "old.pt")
    assert loaded.logmass_var_head is False
    new = LatentDynamics(**TINY, impulse_head=True, logmass_var_head=True)
    assert new.hparams()["logmass_var_head"] is True
    save_checkpoint(tmp_path / "new.pt", new, name="n", config={}, provenance={}, step=0, val={})
    loaded, _ = load_checkpoint(tmp_path / "new.pt")
    assert loaded.logmass_var_head is True
    with pytest.raises(ValueError, match="impulse_head"):
        LatentDynamics(**TINY, logmass_var_head=True)
    with pytest.raises(RuntimeError, match="logmass_var_head"):
        old.logmass_head(
            torch.zeros(1, MAX_OBJ, 4), torch.zeros(1, MAX_OBJ, 8), torch.zeros(1, 6, 3)
        )


def test_head_shapes_bounds_and_init() -> None:
    m = var_member(0)
    z = torch.randn(3, MAX_OBJ, 4)
    obs = torch.randn(3, MAX_OBJ, OBS_DIM)
    counts = torch.rand(3, MAX_OBJ, 3)
    ell, lv = m.logmass_head(z, obs, counts)
    assert ell.shape == lv.shape == (3, MAX_OBJ)
    # zero-init last layer: offset 0 (mean = point head) and log-variance at the midpoint
    assert torch.equal(ell, m.log_inv_mass(z, obs))
    assert torch.allclose(lv, torch.full_like(lv, 0.5 * (LV_MIN + LV_MAX)))
    assert math.exp(0.5 * 0.5 * (LV_MIN + LV_MAX)) == pytest.approx(0.1414, abs=1e-3)
    mean, var = m.logmass_dist(z, obs, counts)
    assert torch.allclose(mean, -ell) and torch.allclose(var, torch.exp(lv))
    assert torch.equal(m.inv_mass(z, obs), torch.exp(m.log_inv_mass(z, obs)))
    wild = var_member(1, var_scale=50.0)
    _ell, lv = wild.logmass_head(z * 10, obs, counts * 10)
    assert (lv >= LV_MIN - 1e-6).all() and (lv <= LV_MAX + 1e-6).all()
    # offset dropped: mean is exactly the point head's
    ell0, _ = wild.logmass_head(z, obs, counts, mean_offset=False)
    assert torch.equal(ell0, wild.log_inv_mass(z, obs))


def test_push_counts_matches_encoder_forward() -> None:
    """Capture the counts the encoder's head receives (its last 3 input columns)."""
    torch.manual_seed(0)
    enc = ContextEncoder(z_dim=4, hidden_dim=8)
    b, e = 3, 5
    obs = torch.randn(b, e, 9, MAX_OBJ, OBS_DIM)
    act = torch.stack(
        [torch.randint(0, 4, (b, e)).float(), torch.rand(b, e) * 6, torch.rand(b, e) * 500], -1
    )
    mask = torch.zeros(b, MAX_OBJ, dtype=torch.bool)
    mask[:, :4] = True
    mask[2, 3] = False
    em = torch.rand(b, e) > 0.3
    em[0] = True
    seen = {}
    hook = enc.head.register_forward_hook(lambda _m, inp, _o: seen.update(x=inp[0]))
    enc(obs, act, torch.zeros(b, MAX_STATIC, 5), mask, None, em)
    hook.remove()
    torch.testing.assert_close(push_counts(act, mask, em), seen["x"][..., -3:], rtol=0, atol=0)
    assert push_counts(act[:, :0], mask).abs().sum() == 0  # E = 0: zeros


# --- loss and frozen stage ------------------------------------------------------------------------


def test_logmass_nll_falls_and_backbone_untouched() -> None:
    data = _impulse_scenes(8, 4, seed=0)
    seed_everything(0)
    m = LatentDynamics(
        dynamics={"hidden_dim": 16, "n_message_passing": 1, "history": 1, "use_angle": False},
        encoder={"z_dim": 4, "hidden_dim": 16, "frame_stride": 1},
        impulse_head=True,
        logmass_var_head=True,
    )
    rows = torch.arange(8).repeat_interleave(4)
    exps = torch.arange(4).repeat(8)
    pre, ok = pre_impulse_frame(data, rows, exps)
    z = m.prior_z(data.mask[rows])
    counts = torch.zeros(len(rows), MAX_OBJ, 3)
    act = data.action[rows, exps]
    v0 = data.obs[rows, exps, 0, :, 2:4]
    opt = torch.optim.Adam(m.logmass_var_net.parameters(), lr=1e-2)
    before = {k: v.clone() for k, v in m.state_dict().items() if "logmass_var_net" not in k}
    losses = []
    for _ in range(60):
        loss, terms = logmass_nll(m, pre, act, v0, z, counts, ok)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] - 0.3
    ok = terms["ok"]
    assert 20 < ok.sum() < len(ok)  # rows whose object has no unpushed reference are masked
    # y is the exact log inverse mass (frame 0 is post-impulse, no physics step)
    truth = -torch.log(torch.as_tensor(data.provenance["hidden"][rows, :, 0]))[
        torch.arange(len(rows)), act[:, 0].long()
    ]
    torch.testing.assert_close(terms["y"][ok], truth[ok], atol=1e-4, rtol=0)
    for k, v in m.state_dict().items():
        if "logmass_var_net" not in k:
            assert torch.equal(v, before[k]), k


def _cfg(steps: int) -> TrainConfig:
    return TrainConfig(
        batch_size=32,
        lr=1e-3,
        warmup_steps=10,
        max_steps=steps,
        rollout_k=1,
        eval_every=0,
        log_every=0,
        num_threads=2,
        val_horizon=10,
    )


@pytest.fixture(scope="module")
def stage3() -> tuple[LatentDynamics, object, object]:
    """A tiny member through a short stage 3 (impulse head) on the synthetic impulse scenes."""
    train, val = _impulse_scenes(160, 6, seed=0), _impulse_scenes(40, 16, seed=1)
    seed_everything(0)
    m = LatentDynamics(
        dynamics={"hidden_dim": 16, "n_message_passing": 1, "history": 1, "use_angle": False},
        encoder={"z_dim": 4, "hidden_dim": 16, "frame_stride": 1},
        impulse_head=True,
    )
    with torch.no_grad():
        m.normalizer.delta_std.copy_(torch.tensor([1.0, 1.0, 10.0, 10.0]))
    ccfg = ContextConfig(
        k_max=4, windows_per_scene=1, encoder_lr=3e-3, warm_start=None, impulse_weight=1.0
    )
    train_context(m, train, None, _cfg(200), ccfg, None)
    return m, train, val


@pytest.mark.parametrize("features", ["counts", "quality"])
def test_frozen_stage_learns_wide_unpushed_narrow_pushed(stage3, features: str) -> None:
    base, train, val = stage3
    m = LatentDynamics(**base.hparams(), logmass_var_head=True, logmass_features=features)
    res = m.load_state_dict(base.state_dict(), strict=False)
    assert all(k.startswith("logmass_var_net.") for k in res.missing_keys)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    ccfg = ContextConfig(
        k_max=4,
        windows_per_scene=1,
        encoder_lr=1e-2,
        warm_start=None,
        var_only=True,
        var_weight=1.0,
    )
    train_context(m, train, None, _cfg(300), ccfg, None)
    after = m.state_dict()
    changed = [k for k in after if not torch.equal(after[k], before[k])]
    assert changed and all(k.startswith("logmass_var_net.") for k in changed)
    m.eval()
    for b in (0, 2):
        z1, z2 = infer_z_budget(m, val, b), infer_z_budget(base.eval(), val, b)
        assert torch.equal(z1, z2)
        assert torch.equal(
            m.mass_estimate(z1, val.obs[:, 0, 0]), base.mass_estimate(z2, val.obs[:, 0, 0])
        )
    t0 = logmass_queries(m, val, 0, targets=tuple(range(10, 16)))
    t4 = logmass_queries(m, val, 6, targets=tuple(range(10, 16)))
    std0 = float(np.exp(0.5 * t0["lv"][t0["ok"]]).mean())
    s4 = t4["ok"] & (t4["c"] >= 2)
    std4 = float(np.exp(0.5 * t4["lv"][s4]).mean())
    # log-uniform mass on [0.5, 2]: std of log m 0.40 with no evidence
    assert 0.25 < std0 < 0.6, std0
    assert std4 < std0 / 3, (std0, std4)
    v = validate_logmass(m, val, budgets=(0, 2))
    assert np.isfinite(v["lm_nll"]) and v["lm_std_c0"] > v["lm_std_c2p"]


# --- engine and strategies ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def scene():
    return generate_scene(7, RANGES["train"])


EXP_FRAMES = 30


def context_for(scene, engine, acts) -> ExperimentContext:
    view = observe_scene(scene)
    exps = [run_experiment(scene, a, EXP_FRAMES) for a in acts]
    belief = (
        engine.update([{k: e[k] for k in EXPERIMENT_KEYS} for e in exps])
        if exps
        else engine.prior(view["pre_obs"], view["mask"], view["statics"], view["static_mask"])
    )
    return ExperimentContext(
        obs0=view["pre_obs"],
        mask=view["mask"],
        statics=view["statics"],
        static_mask=view["static_mask"],
        engine=engine,
        belief=belief,
    )


def test_old_members_fail_clearly_and_mix_rejected(scene) -> None:
    eng = LatentEnsembleEngine([plain_member(0), plain_member(1)])
    assert not eng.has_logmass_var
    acts = heldout_actions_for(scene.seed, 2, scene.n_objects)
    ctx = context_for(scene, eng, acts[:1])
    assert ctx.belief.logmass_mean is None and ctx.belief.logmass_var is None
    for strat in (LearnedDisagreementStrategy(), LearnedInfoGainStrategy(horizon=EXP_FRAMES)):
        with pytest.raises(RuntimeError, match="stage 4"):
            strat.scores(acts, ctx)
    with pytest.raises(ValueError, match="variance head"):
        LatentEnsembleEngine([plain_member(0), var_member(1)])


@pytest.mark.parametrize("features", ["counts", "quality"])
def test_total_variance_and_belief_fields(scene, features: str) -> None:
    eng = LatentEnsembleEngine([var_member(s, var_scale=0.5, features=features) for s in range(3)])
    assert eng.has_logmass_var
    acts = heldout_actions_for(scene.seed, 2, scene.n_objects)
    m = observe_scene(scene)["mask"]
    for ctx in (context_for(scene, eng, []), context_for(scene, eng, acts)):
        mean, var = eng.learned_logmass(ctx.belief)
        assert mean.shape == var.shape == (3, MAX_OBJ)
        assert np.isnan(mean[:, ~m]).all() and np.isfinite(mean[:, m]).all()
        tot = eng.total_logmass_var(ctx.belief)
        want = var[:, m].mean(0) + ((mean[:, m] - mean[:, m].mean(0)) ** 2).mean(0)
        np.testing.assert_allclose(tot[m], want, rtol=1e-12)
        assert np.all(tot[~m] == 0) and np.all(tot[m] >= math.exp(LV_MIN) * (1 - 1e-6))
        # The belief's mean is the head's, not the point estimate (offset is non-zero here).
        assert ctx.belief.logmass_mean.shape == ctx.belief.mass.shape


@pytest.mark.parametrize("features", ["counts", "quality"])
def test_learned_strategies_score(scene, features: str) -> None:
    eng = LatentEnsembleEngine([var_member(s, var_scale=0.5, features=features) for s in range(2)])
    acts = heldout_actions_for(scene.seed, 6, scene.n_objects)
    ctx = context_for(scene, eng, acts[:1])
    dis = LearnedDisagreementStrategy(secondary_weight=0.0)
    v = eng.total_logmass_var(ctx.belief)
    np.testing.assert_array_equal(dis.scores(acts, ctx), v[acts[:, 0].astype(int)])
    ig = LearnedInfoGainStrategy(horizon=EXP_FRAMES, max_candidates=4).scores(acts, ctx)
    assert np.isfinite(ig).sum() == 4 and np.isneginf(ig).sum() == 2
    mu, var = eng.logmass_dist_after(
        ctx.belief,
        ctx.statics,
        ctx.static_mask,
        eng.predict_batch(
            ctx.belief, ctx.obs0, ctx.mask, ctx.statics, ctx.static_mask, acts[:2], EXP_FRAMES
        )[0].astype(np.float32),
        acts[:2],
    )
    assert mu.shape == var.shape == (2, 2, MAX_OBJ) and np.all(var > 0)


def test_old_strategies_identical_with_and_without_head(scene) -> None:
    """Adding a variance head (here: random, untrained) must not change any old strategy."""
    plain = [plain_member(s) for s in range(2)]
    withv = []
    for p in plain:
        m = LatentDynamics(**p.hparams(), logmass_var_head=True)
        m.load_state_dict(p.state_dict(), strict=False)
        with torch.no_grad():
            m.logmass_var_net[2].weight.normal_(0.0, 1.0)
        withv.append(m.eval())
    e1, e2 = LatentEnsembleEngine(plain), LatentEnsembleEngine(withv)
    held = [run_experiment(scene, a, 60) for a in heldout_actions_for(scene.seed, 3, 3)]
    for strat in (EnsembleDisagreementStrategy(), EnsembleInfoGainStrategy(horizon=60)):
        a, _ = run_learned_loop(
            scene,
            strat,
            2,
            np.random.default_rng(3),
            engine=e1,
            n_candidates=6,
            heldout=held,
            n_frames=60,
        )
        dists: list = []
        b, _ = run_learned_loop(
            scene,
            strat,
            2,
            np.random.default_rng(3),
            engine=e2,
            n_candidates=6,
            heldout=held,
            n_frames=60,
            member_logmass_dist=dists,
        )
        assert np.array_equal(a.actions, b.actions)
        assert np.array_equal(a.mass_rel_error, b.mass_rel_error)
        assert np.array_equal(a.heldout_error, b.heldout_error)
        assert len(dists) == 3 and dists[0][0].shape == (2, MAX_OBJ)


def test_logmass_interval_sums() -> None:
    mean = np.array([[0.0, 1.0, 0.0], [0.2, 1.0, 0.0]])
    var = np.array([[0.04, 0.01, 1.0], [0.04, 0.01, 1.0]])
    true = np.array([0.1, 1.5, 0.0])
    out = logmass_interval_sums(
        mean, var, true, np.array([True, True, False]), np.array([True, False, False])
    )
    assert out["n_pushed"] == 1 and out["n_unpushed"] == 1
    v = 0.04 + 0.01  # mean var + var of means
    assert out["s_pushed"] == pytest.approx(math.sqrt(v))
    assert out["s_epi_pushed"] == pytest.approx(0.1) and out["s_alea_pushed"] == pytest.approx(0.2)
    assert out["in50_pushed"] == 1 and out["in90_unpushed"] == 0  # 0.5 off at std 0.1
    assert out["nll_pushed"] == pytest.approx(0.5 * math.log(2 * math.pi * v))


def _load_script(name: str):
    import importlib.util

    path = Path(__file__).resolve().parents[3] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_head_sees_only_pushes_and_reference_flag() -> None:
    """The head's count inputs are (log1p n_pushed, n_unpushed > 0): the total experiment count
    and how many unpushed references there are must not change its output."""
    from curio.models.latent_dynamics import logmass_count_features

    m = var_member(3, var_scale=0.5)
    z = torch.randn(1, MAX_OBJ, m.z_dim)
    obs = torch.rand(1, MAX_OBJ, OBS_DIM)
    a = torch.log1p(torch.tensor([[[1.0, 1.0, 3.0]] * MAX_OBJ]))
    b = torch.log1p(torch.tensor([[[1.0, 5.0, 9.0]] * MAX_OBJ]))
    no_ref = torch.log1p(torch.tensor([[[1.0, 0.0, 1.0]] * MAX_OBJ]))
    torch.testing.assert_close(m.logmass_head(z, obs, a), m.logmass_head(z, obs, b))
    assert not torch.equal(m.logmass_head(z, obs, a)[1], m.logmass_head(z, obs, no_ref)[1])
    feats = logmass_count_features(b)
    assert feats.shape[-1] == 2 and torch.all(feats[..., 1] == 1.0)


def test_picked_least_pushed() -> None:
    drv = _load_script("run_active_learned")
    mask = np.array([True, True, True, False, False, False])
    past = np.array([[0, 0.0, 1.0], [1, 0.0, 1.0]])
    assert drv.picked_least_pushed(past, np.array([2, 0.0, 1.0]), mask) == 1
    assert drv.picked_least_pushed(past, np.array([0, 0.0, 1.0]), mask) == 0
    assert drv.picked_least_pushed(past[:0], np.array([1, 0.0, 1.0]), mask) == 1


def test_check_script_within_cell_spearman_and_mean_error_var() -> None:
    chk = _load_script("check_logmass_var")
    rng = np.random.default_rng(0)
    # Two cells whose std and |resid| differ between cells but are unrelated inside each:
    # pooled Spearman is high, within-cell ~0.
    key = np.repeat([0, 1], 500)
    std = np.where(key == 0, 1.0, 0.1) * (1 + 0.1 * rng.random(1000))
    resid = np.where(key == 0, 1.0, 0.1) * rng.normal(size=1000)
    pooled = chk.spearman(std, np.abs(resid))
    within, cells = chk.within_cell_spearman(std, resid, key)
    assert pooled > 0.5 and abs(within) < 0.1 and set(cells) == {"0", "1"}
    # Identity behind the diagnostic: for any K values, the mixture mean's squared error is the
    # mean member squared error minus the members' spread.
    mu = rng.normal(size=(5, 200))
    y = rng.normal(size=200)
    var = (y[None] - mu) ** 2
    torch.testing.assert_close(
        chk.ensemble_mean_error_var(mu, var), np.maximum((y - mu.mean(0)) ** 2, math.exp(LV_MIN))
    )


# --- measurement-quality inputs (logmass_features="quality") ------------------------------------


def test_quality_head_kwargs_and_inputs(tmp_path: Path) -> None:
    old = var_member(0)
    assert old.logmass_features == "counts" and "logmass_features" not in old.hparams()
    q = var_member(0, var_scale=0.5, features="quality")
    assert q.hparams()["logmass_features"] == "quality"
    save_checkpoint(tmp_path / "q.pt", q, name="q", config={}, provenance={}, step=0, val={})
    loaded, _ = load_checkpoint(tmp_path / "q.pt")
    assert loaded.logmass_features == "quality"
    z = torch.randn(1, MAX_OBJ, q.z_dim)
    obs = torch.rand(1, MAX_OBJ, OBS_DIM)
    full = torch.rand(1, MAX_OBJ, 3 + LOGMASS_QUALITY_FEATURES)
    torch.testing.assert_close(loaded.logmass_head(z, obs, full), q.logmass_head(z, obs, full))
    with pytest.raises(ValueError, match="logmass_inputs"):
        q.logmass_head(z, obs, full[..., :3])
    # a "counts" head reads only the first 3 columns, so it accepts either input
    torch.testing.assert_close(
        old.logmass_head(z, obs, full), old.logmass_head(z, obs, full[..., :3])
    )
    # the quality columns change a quality head's output
    other = full.clone()
    other[..., 3:] += 1.0
    assert not torch.equal(q.logmass_head(z, obs, full)[1], q.logmass_head(z, obs, other)[1])
    with pytest.raises(ValueError, match="logmass_features"):
        LatentDynamics(**TINY, impulse_head=True, logmass_var_head=True, logmass_features="x")


def _push_obs(
    v_pre: torch.Tensor, pushes: list[tuple[int, float, float]], inv_m: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Frame-0 observations [1, E, 1, MAX_OBJ, 8] and actions [1, E, 3] of experiments that push
    object `obj` with impulse magnitude `mag` at angle `ang`: every object starts at `v_pre`
    [MAX_OBJ, 2] and the pushed one gains J * inv_m. Objects are far apart."""
    obs, act = [], []
    for obj, ang, mag in pushes:
        f = torch.zeros(MAX_OBJ, OBS_DIM)
        f[:, 0] = torch.arange(MAX_OBJ) * 100.0
        f[:, 2:4] = v_pre
        f[:, 7] = 10.0
        f[obj, 2] += mag * math.cos(ang) * inv_m
        f[obj, 3] += mag * math.sin(ang) * inv_m
        obs.append(f)
        act.append(torch.tensor([float(obj), ang, mag]))
    return torch.stack(obs)[None, :, None], torch.stack(act)[None]


def test_logmass_inputs_quality_features() -> None:
    mask = torch.zeros(1, MAX_OBJ, dtype=torch.bool)
    mask[0, :3] = True
    v_pre = torch.zeros(MAX_OBJ, 2)
    v_pre[0] = torch.tensor([30.0, -20.0])
    # pushed twice in different directions, with an unpushed reference: exact evidence
    obs, act = _push_obs(v_pre, [(0, 0.3, 400.0), (0, 2.0, 200.0), (1, 0.0, 300.0)], 0.8)
    x = logmass_inputs(obs, act, mask)
    assert x.shape == (1, MAX_OBJ, 3 + LOGMASS_QUALITY_FEATURES)
    torch.testing.assert_close(x[..., :3], push_counts(act, mask))
    q = x[0, 0, 3:]
    assert q[0] == pytest.approx(0.5 * (math.log(400 / 500) + math.log(200 / 500)), abs=1e-5)
    assert q[1] == pytest.approx(0.0, abs=1e-4)  # launch exactly along J
    assert q[2] == pytest.approx(0.0, abs=1e-3)  # both pushes give the same mass
    assert q[5] == pytest.approx(math.log(3.0))
    assert torch.all(x[0, 3:, 3:] == 0)  # padded slots
    # the same two pushes with NO unpushed reference: the moving start shows up as launch
    # misalignment and as a spread between the two pushes
    obs2, act2 = obs[:, :2], act[:, :2]
    q2 = logmass_inputs(obs2, act2, mask)[0, 0, 3:]
    assert q2[1] > 0.05 and q2[2] > 0.05
    # one push: no spread is defined
    assert logmass_inputs(obs[:, :1], act[:, :1], mask)[0, 0, 3 + 2] == 0.0
    # no experiment: counts 0, quality 0 except the object count
    e0 = logmass_inputs(obs[:, :0], act[:, :0], mask)
    assert torch.all(e0[0, :, :8] == 0) and e0[0, 0, 8] == pytest.approx(math.log(3.0))
    # masked experiments count as absent
    em = torch.tensor([[True, True, False]])
    torch.testing.assert_close(logmass_inputs(obs, act, mask, em), logmass_inputs(obs2, act2, mask))


def test_experiment_proximity_and_cached_proximity() -> None:
    mask = torch.zeros(1, MAX_OBJ, dtype=torch.bool)
    mask[0, :3] = True
    obs = torch.zeros(1, 2, 5, MAX_OBJ, OBS_DIM)
    obs[..., 0] = torch.arange(MAX_OBJ, dtype=torch.float32) * 100.0
    obs[..., 7] = 10.0
    obs[0, 1, 3, 1, 0] = 21.0  # experiment 1, frame 3: object 1 within 2 px of object 0
    obs[0, 0, 2, 4, 0] = 1.0  # padded slot 4 overlaps object 0: must not count
    c = experiment_proximity(obs, mask)
    assert c[0].tolist() == [[False] * MAX_OBJ, [True, True] + [False] * 4]
    act = torch.tensor([[[0.0, 0.0, 300.0], [1.0, 0.0, 300.0]]])
    full = logmass_inputs(obs, act, mask)
    torch.testing.assert_close(full, logmass_inputs(obs[:, :, :1], act, mask, proximity=c))
    # object 1 touched something in its pushed experiment; object 0 in its unpushed one
    assert full[0, 1, 3 + 3] == 1.0 and full[0, 0, 3 + 4] == 1.0 and full[0, 0, 3 + 3] == 0.0
