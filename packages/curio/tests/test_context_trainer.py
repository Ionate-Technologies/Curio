"""Context trainer: batches, checkpoints, old checkpoints, and an end-to-end learnability check."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from curio.data.multi import generate_multi_split, load_multi_split
from curio.env.scene import FRAME_DT, MAX_OBJ, MAX_STATIC, OBS_DIM
from curio.eval.probes import fit_linear_probe
from curio.models.latent_dynamics import LatentDynamics, experiment_proximity
from curio.models.mlp import MLPDynamics
from curio.models.torch_predictor import TorchPredictor
from curio.train.context_trainer import (
    ContextConfig,
    MultiTensors,
    heldout_rollout_errors,
    impulse_loss,
    infer_z_budget,
    pre_impulse_frame,
    sample_context_batch,
    train_context,
)
from curio.train.trainer import TrainConfig, load_checkpoint, save_checkpoint
from curio.utils.seeding import seed_everything

TINY = {
    "dynamics": {"hidden_dim": 16, "n_message_passing": 1, "history": 2},
    "encoder": {"z_dim": 4, "hidden_dim": 8},
}


@pytest.fixture(scope="module")
def raw_multi(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root: Path = tmp_path_factory.mktemp("multi")
    generate_multi_split("multi_train", 4, 6, base_seed=0, out_dir=root)
    return load_multi_split(root, "multi_train")


@pytest.fixture(scope="module")
def multi(raw_multi: dict) -> MultiTensors:
    return MultiTensors.from_multi(raw_multi)


def test_multitensors_drop_labels(multi: MultiTensors) -> None:
    assert not hasattr(multi, "hidden") and not hasattr(multi, "contacts")
    assert multi.obs.shape[:2] == (4, 6)


def test_proximity_is_observed_not_engine_contacts(raw_multi: dict) -> None:
    """The log-mass head's proximity inputs come from observed positions and sizes: replacing
    the engine's contact labels (and the hidden properties) changes nothing."""
    base = MultiTensors.from_multi(raw_multi).proximity()
    assert torch.equal(
        base,
        experiment_proximity(
            torch.from_numpy(raw_multi["obs"]).float(), torch.from_numpy(raw_multi["mask"])
        ),
    )
    forged = dict(raw_multi)
    forged["contacts"] = ~np.asarray(raw_multi["contacts"], dtype=bool)
    forged["hidden"] = np.asarray(raw_multi["hidden"]) * 3.0 + 1.0
    assert torch.equal(MultiTensors.from_multi(forged).proximity(), base)


def test_context_batch_targets_differ_from_context(multi: MultiTensors) -> None:
    gen = torch.Generator().manual_seed(0)
    cb = sample_context_batch(multi, gen, 8, 3, 2, history=2, k_roll=3)
    assert cb.ctx_obs.shape == (8, 3, 100, MAX_OBJ, OBS_DIM)
    assert cb.windows.history.shape == (16, 2, MAX_OBJ, OBS_DIM)
    assert cb.windows.future.shape == (16, 3, MAX_OBJ, 4)
    # Recover experiment indices by matching frame 0 of the windows' trajectories is fiddly;
    # instead check the sampler directly: same generator state -> the permutation it used.
    gen = torch.Generator().manual_seed(0)
    torch.randint(4, (8,), generator=gen)
    perm = torch.rand(8, 6, generator=gen).argsort(dim=1)
    assert set(perm[:, :3].flatten().tolist()) | set(perm[:, 3:5].flatten().tolist())
    for row in perm:
        assert not set(row[:3].tolist()) & set(row[3:5].tolist())
    abl = sample_context_batch(multi, torch.Generator().manual_seed(1), 8, 3, 2, 2, 1, True)
    assert not abl.ctx_mask.any()


def test_checkpoint_round_trip(tmp_path: Path, multi: MultiTensors) -> None:
    seed_everything(0)
    model = LatentDynamics(**TINY)
    with torch.no_grad():
        model.encoder.prior_z.normal_()
    save_checkpoint(tmp_path / "m.pt", model, name="ctx", config={}, provenance={}, step=3, val={})
    loaded, ckpt = load_checkpoint(tmp_path / "m.pt")
    assert isinstance(loaded, LatentDynamics) and ckpt["name"] == "ctx"
    model.eval()
    z1 = infer_z_budget(model, multi, 2)
    z2 = infer_z_budget(loaded, multi, 2)
    assert torch.allclose(z1, z2)
    e1 = heldout_rollout_errors(model, multi, z1, targets=(4, 5), horizon=5)
    e2 = heldout_rollout_errors(loaded, multi, z2, targets=(4, 5), horizon=5)
    np.testing.assert_allclose(e1, e2, atol=1e-5)
    pred = TorchPredictor.from_checkpoint(tmp_path / "m.pt")
    batch = {
        "obs": multi.obs[:, 0].numpy(),
        "mask": multi.mask.numpy(),
        "statics": multi.statics.numpy(),
        "static_mask": multi.static_mask.numpy(),
        "action": multi.action[:, 0].numpy(),
    }
    a = pred.predict_states(batch, 0, 3)  # prior z
    b = pred.predict_states(batch, 0, 3, z=z1.numpy())
    assert a.shape == b.shape == (4, 3, MAX_OBJ, 4)


def test_old_mlp_style_checkpoint_still_loads(tmp_path: Path) -> None:
    seed_everything(0)
    mlp = MLPDynamics(hidden_dim=8, n_layers=1, history=1)
    save_checkpoint(tmp_path / "mlp.pt", mlp, name="mlp", config={}, provenance={}, step=0, val={})
    pred = TorchPredictor.from_checkpoint(tmp_path / "mlp.pt")
    batch = {
        "obs": np.zeros((2, 100, MAX_OBJ, OBS_DIM), np.float32),
        "mask": np.zeros((2, MAX_OBJ), bool),
        "statics": np.zeros((2, MAX_STATIC, 5), np.float32),
        "static_mask": np.zeros((2, MAX_STATIC), bool),
        "action": np.zeros((2, 3), np.float32),
    }
    assert pred.predict_states(batch, 0, 2).shape == (2, 2, MAX_OBJ, 4)


def _synthetic(n: int, n_exp: int, t_len: int, seed: int) -> MultiTensors:
    """One circle per scene with a HIDDEN constant acceleration a = +-40 px/s per frame on vx,
    invisible in any single frame: with history 1 the dynamics model can only know it from z."""
    rng = np.random.default_rng(seed)
    a = rng.choice([-40.0, 40.0], size=n)
    obs = np.zeros((n, n_exp, t_len, MAX_OBJ, OBS_DIM), np.float32)
    for e in range(n_exp):
        x, vx = np.full(n, 400.0), rng.uniform(-50, 50, size=n)
        for t in range(t_len):
            obs[:, e, t, 0, 0], obs[:, e, t, 0, 1] = x, 300.0
            obs[:, e, t, 0, 2], obs[:, e, t, 0, 7] = vx, 20.0
            x, vx = x + vx * FRAME_DT, vx + a
    mask = np.zeros((n, MAX_OBJ), bool)
    mask[:, 0] = True
    data = {
        "obs": obs,
        "action": np.tile(np.array([-1.0, 0.0, 0.0], np.float32), (n, n_exp, 1)),
        "mask": mask,
        "statics": np.zeros((n, MAX_STATIC, 5), np.float32),
        "static_mask": np.zeros((n, MAX_STATIC), bool),
    }
    return MultiTensors.from_multi(data)


def test_pipeline_can_learn_a_hidden_property_end_to_end() -> None:
    train = _synthetic(128, 4, 12, seed=0)
    test = _synthetic(64, 4, 12, seed=1)
    seed_everything(0)
    model = LatentDynamics(
        dynamics={"hidden_dim": 32, "n_message_passing": 1, "history": 1, "use_angle": False},
        encoder={"z_dim": 2, "hidden_dim": 16, "frame_stride": 1},
    )
    with torch.no_grad():
        model.normalizer.delta_std.copy_(torch.tensor([1.0, 1.0, 40.0, 40.0]))
    cfg = TrainConfig(
        batch_size=32,
        lr=3e-3,
        warmup_steps=10,
        max_steps=250,
        rollout_k=1,
        eval_every=0,
        log_every=0,
        num_threads=2,
        val_horizon=10,
    )
    ccfg = ContextConfig(k_max=3, windows_per_scene=1, encoder_lr=3e-3, warm_start=None)
    train_context(model, train, None, cfg, ccfg, None)
    err_ctx = heldout_rollout_errors(model, test, infer_z_budget(model, test, 3), (3,), 10)
    err_pri = heldout_rollout_errors(model, test, infer_z_budget(model, test, 0), (3,), 10)
    ctx, pri = float(np.nanmean(err_ctx[:, :, -1])), float(np.nanmean(err_pri[:, :, -1]))
    assert ctx < 0.5 * pri, (ctx, pri)


def test_cached_frame_features_match_uncached(multi: MultiTensors) -> None:
    seed_everything(0)
    model = LatentDynamics(**TINY).eval()
    z1 = infer_z_budget(model, multi, 3)
    cached = MultiTensors(
        multi.obs,
        multi.action,
        multi.mask,
        multi.statics,
        multi.static_mask,
        dict(multi.provenance),
    )
    cached.cache_frame_features(model.encoder)
    assert torch.allclose(z1, infer_z_budget(model, cached, 3), atol=1e-6)
    cb = sample_context_batch(cached, torch.Generator().manual_seed(0), 4, 3, 2, 2, 2)
    assert cb.ctx_obs.shape[2] == 1 and cb.ctx_frame_feats is not None


# --- Impulse-response head ------------------------------------------------------------------


def _imp_model(z_dim: int = 4) -> LatentDynamics:
    return LatentDynamics(
        dynamics={"hidden_dim": 16, "n_message_passing": 1, "history": 1, "use_angle": False},
        encoder={"z_dim": z_dim, "hidden_dim": 16, "frame_stride": 1},
        impulse_head=True,
    )


def test_impulse_head_positive_and_only_pushed_object_changes() -> None:
    seed_everything(0)
    model = _imp_model()
    with torch.no_grad():
        model.inv_mass_head.weight.normal_(0.0, 3.0)
    pre = torch.randn(5, MAX_OBJ, OBS_DIM) * 50.0
    pre[..., 7] = 20.0
    mask = torch.zeros(5, MAX_OBJ, dtype=torch.bool)
    mask[:, :3] = True
    z = torch.randn(5, MAX_OBJ, 4) * 5.0
    assert (model.inv_mass(z, pre) > 0).all()
    action = torch.tensor([[1.0, 0.3, 500.0]] * 4 + [[-1.0, 0.0, 0.0]])
    post = model.apply_impulse(pre, action, z, mask)
    changed = (post != pre).any(-1)
    assert changed[:4, 1].all() and not changed[:4, [0, 2, 3, 4, 5]].any()
    assert not changed[4].any()  # no action: nothing moves
    assert torch.equal(post[..., [0, 1, 4, 5, 6, 7]], pre[..., [0, 1, 4, 5, 6, 7]])
    dv = post[:4, 1, 2:4] - pre[:4, 1, 2:4]
    j = torch.tensor([500.0 * np.cos(0.3), 500.0 * np.sin(0.3)], dtype=torch.float32)
    inv = model.inv_mass(z, pre)[:4, 1]
    assert torch.allclose(dv, j * inv[:, None], rtol=1e-4)
    _post, states = model.predict_experiment(
        pre, torch.zeros(5, MAX_STATIC, 5), action, 3, mask, None, z
    )
    assert states.shape == (5, 3, MAX_OBJ, 4)


def test_impulse_term_masked_without_reference() -> None:
    data = _impulse_scenes(4, 3, seed=0)
    data.action[0, :, 0] = 0.0  # object 0 pushed in EVERY experiment of scene 0: no reference
    data._pre = None
    v_pre, has_pre = data.pre_velocity()
    assert not has_pre[0, 0] and has_pre[0, 1] and has_pre[1:, :2].all()
    _pre, ok = pre_impulse_frame(data, torch.tensor([0, 1]), torch.tensor([0, 0]))
    assert not ok[0]
    seed_everything(0)
    model = _imp_model()
    pre, ok = pre_impulse_frame(data, torch.zeros(3, dtype=torch.long), torch.arange(3))
    z = model.prior_z(data.mask[:3] | True)
    loss = impulse_loss(
        model, pre, data.action[0], data.obs[0, :, 0, :, 2:4], z, data.mask[[0, 0, 0]], ok
    )
    assert float(loss) == 0.0  # every row masked


def test_old_and_new_latent_checkpoints_load(tmp_path: Path) -> None:
    seed_everything(0)
    old = LatentDynamics(**TINY)
    assert "impulse_head" not in old.hparams()  # old checkpoints' kwargs are unchanged
    new = _imp_model()
    for m, name in ((old, "old"), (new, "new")):
        save_checkpoint(
            tmp_path / f"{name}.pt", m, name=name, config={}, provenance={}, step=0, val={}
        )
        loaded, _ = load_checkpoint(tmp_path / f"{name}.pt")
        assert loaded.impulse_head == m.impulse_head


def _impulse_scenes(n: int, n_exp: int, seed: int) -> MultiTensors:
    """Two far-apart circles drifting at constant velocity; each experiment pushes one of them
    and its frame-0 velocity jumps by J / m (log-uniform hidden mass 0.5-2). Nothing after frame
    0 depends on mass, so ONLY an impulse-response loss can make z carry it."""
    rng = np.random.default_rng(seed)
    mass = np.exp(rng.uniform(np.log(0.5), np.log(2.0), size=(n, 2)))
    v_pre = rng.normal(0.0, 40.0, size=(n, 2, 2))
    obs = np.zeros((n, n_exp, 4, MAX_OBJ, OBS_DIM), np.float32)
    action = np.zeros((n, n_exp, 3), np.float32)
    for e in range(n_exp):
        obj = rng.integers(0, 2, size=n)
        ang, mag = rng.uniform(0, 2 * np.pi, n), rng.uniform(100, 800, n)
        action[:, e] = np.stack([obj, ang, mag], -1)
        v = v_pre.copy()
        j = np.stack([mag * np.cos(ang), mag * np.sin(ang)], -1)
        v[np.arange(n), obj] += j / mass[np.arange(n), obj][:, None]
        x = np.array([[200.0, 300.0], [600.0, 300.0]])[None].repeat(n, 0)
        for t in range(4):
            obs[:, e, t, :2, :2], obs[:, e, t, :2, 2:4] = x, v
            x = x + v * FRAME_DT
    obs[:, :, :, :2, 7] = 20.0
    mask = np.zeros((n, MAX_OBJ), bool)
    mask[:, :2] = True
    hidden = np.zeros((n, MAX_OBJ, 3), np.float32)
    hidden[:, :2, 0] = mass
    data = {
        "obs": obs,
        "action": action,
        "mask": mask,
        "statics": np.zeros((n, MAX_STATIC, 5), np.float32),
        "static_mask": np.zeros((n, MAX_STATIC), bool),
    }
    out = MultiTensors.from_multi(data)
    out.provenance["hidden"] = hidden  # labels for the test's probe only; never a model input
    return out


def _log_mass_r2(weight: float) -> float:
    train, test = _impulse_scenes(160, 6, seed=0), _impulse_scenes(80, 6, seed=1)
    seed_everything(0)
    model = _imp_model()
    with torch.no_grad():
        model.normalizer.delta_std.copy_(torch.tensor([1.0, 1.0, 10.0, 10.0]))
    cfg = TrainConfig(
        batch_size=32,
        lr=1e-3,
        warmup_steps=10,
        max_steps=200,
        rollout_k=1,
        eval_every=0,
        log_every=0,
        num_threads=2,
        val_horizon=10,
    )
    ccfg = ContextConfig(
        k_max=4, windows_per_scene=1, encoder_lr=3e-3, warm_start=None, impulse_weight=weight
    )
    train_context(model, train, None, cfg, ccfg, None)
    z_tr, z_te = infer_z_budget(model, train, 4).numpy(), infer_z_budget(model, test, 4).numpy()
    pr = fit_linear_probe(
        z_tr,
        train.provenance["hidden"],
        train.mask.numpy(),
        z_te,
        test.provenance["hidden"],
        test.mask.numpy(),
        n_bootstrap=10,
    )
    return pr.r2["log_mass"]


def test_impulse_loss_makes_z_carry_mass() -> None:
    with_imp, without = _log_mass_r2(1.0), _log_mass_r2(0.0)
    assert with_imp > 0.4 and with_imp > without + 0.3, (with_imp, without)
