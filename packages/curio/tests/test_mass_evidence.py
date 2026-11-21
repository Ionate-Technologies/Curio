"""The mass-evidence path of `LatentDynamics` (mass_evidence=True): inputs, fallback, old
checkpoints, extrapolation past the training range, and that it reads only observables."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from curio.active.learned import LatentEnsembleEngine
from curio.active.loop import run_experiment
from curio.env.generator import RANGES, generate_scene
from curio.env.scene import MAX_OBJ
from curio.env.simulate import scene_hidden_array
from curio.models.latent_dynamics import (
    MASS_EVIDENCE_FEATURES,
    LatentDynamics,
    logmass_inputs,
    mass_evidence,
)
from curio.train.context_trainer import (
    ContextConfig,
    infer_z_budget,
    launch_errors,
    train_context,
)
from curio.train.trainer import TrainConfig, load_checkpoint, save_checkpoint
from curio.utils.seeding import seed_everything

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_context_trainer import _impulse_scenes  # noqa: E402

TINY = {
    "dynamics": {"hidden_dim": 16, "n_message_passing": 1, "history": 2},
    "encoder": {"z_dim": 4, "hidden_dim": 8},
}


def evidence_member(seed: int, gain: float = 1.0, var_head: bool = False) -> LatentDynamics:
    """Tiny member with the evidence path; a random (not zero) head so the fallback is tested
    against something non-trivial."""
    torch.manual_seed(seed)
    m = LatentDynamics(
        **TINY,
        impulse_head=True,
        mass_evidence=True,
        evidence_gain_init=gain,
        logmass_var_head=var_head,
        logmass_features="quality" if var_head else "counts",
    )
    with torch.no_grad():
        m.inv_mass_head.weight.normal_(0.0, 0.3)
        m.inv_mass_head.bias.fill_(0.1)
        m.encoder.prior_z.normal_(0.0, 1.0)
    return m.eval()


def _one_scene(n: int = 1) -> tuple[torch.Tensor, ...]:
    data = _impulse_scenes(n, 6, seed=3)
    return data.obs, data.action, data.mask, data.statics, data.static_mask


def test_flag_off_keeps_old_kwargs_and_old_checkpoints_load(tmp_path: Path) -> None:
    old = LatentDynamics(**TINY, impulse_head=True)
    assert "mass_evidence" not in old.hparams()
    assert old.belief_dim == old.z_dim == 4
    assert not any(k.startswith("evidence_head.") for k in old.state_dict())
    save_checkpoint(tmp_path / "old.pt", old, name="o", config={}, provenance={}, step=0, val={})
    loaded, _ = load_checkpoint(tmp_path / "old.pt")
    assert loaded.mass_evidence is False and loaded.belief_dim == 4
    new = evidence_member(0)
    assert new.hparams()["mass_evidence"] is True and new.belief_dim == 4 + MASS_EVIDENCE_FEATURES
    save_checkpoint(tmp_path / "new.pt", new, name="n", config={}, provenance={}, step=0, val={})
    loaded, _ = load_checkpoint(tmp_path / "new.pt")
    assert loaded.mass_evidence is True
    torch.testing.assert_close(loaded.evidence_head.weight, new.evidence_head.weight)
    with pytest.raises(ValueError, match="impulse_head"):
        LatentDynamics(**TINY, mass_evidence=True)
    with pytest.raises(RuntimeError, match="mass_evidence"):
        old.evidence(torch.zeros(1, MAX_OBJ, 4))


@pytest.mark.parametrize("member", ["s11/ctx_imp/last.pt", "s11/ctx_var/last.pt"])
def test_real_old_members_still_load(member: str) -> None:
    """The trained members of runs/ens_ind (no mass_evidence) load unchanged, when present."""
    path = Path(__file__).resolve().parents[3] / "runs" / "ens_ind" / member
    if not path.exists():
        pytest.skip(f"{path} not on this machine")
    model, _ = load_checkpoint(path)
    assert isinstance(model, LatentDynamics)
    assert model.mass_evidence is False and model.belief_dim == model.z_dim


def test_evidence_matches_the_encoders_per_push_input() -> None:
    """Column 0 is log of the mean of the encoder's own (v0 - v_ref) . J / |J|^2 over pushes:
    on the synthetic scenes (exact J / m launches, reference from an unpushed experiment) it is
    exactly -log m; never-pushed objects and padded slots get all zeros."""
    data = _impulse_scenes(16, 6, seed=1)
    true_m = torch.as_tensor(data.provenance["hidden"][..., 0])
    ev = mass_evidence(data.obs, data.action, data.mask)
    counts = logmass_inputs(data.obs[:, :, :1], data.action, data.mask)
    n_p = torch.round(torch.expm1(counts[..., 0]))
    has_ref = counts[..., 1] > 0
    assert torch.equal(ev[..., 1], (n_p > 0).float())
    assert torch.equal(ev[..., 2], ((n_p > 0) & has_ref).float())
    torch.testing.assert_close(ev[..., 3], torch.log1p(n_p))
    ok = (n_p > 0) & has_ref
    assert ok.sum() > 10
    torch.testing.assert_close(ev[..., 0][ok], -torch.log(true_m[ok]), atol=1e-4, rtol=0)
    assert torch.all(ev[~data.mask] == 0) and torch.all(ev[n_p == 0] == 0)
    # Masked experiments do not count, and an empty context gives zeros.
    em = torch.zeros(16, 6, dtype=torch.bool)
    assert torch.all(mass_evidence(data.obs, data.action, data.mask, em) == 0)
    assert mass_evidence(data.obs[:, :0], data.action[:, :0], data.mask).abs().sum() == 0


def test_evidence_reads_only_frame_zero_and_actions() -> None:
    """Hidden properties and simulator labels have no way in: the function takes observations
    and actions only, and frames after 0 (where collisions would mix masses) are ignored."""
    obs, act, mask, *_ = _one_scene(4)
    base = mass_evidence(obs, act, mask)
    later = obs.clone()
    later[:, :, 1:] = torch.randn_like(later[:, :, 1:]) * 100.0
    assert torch.equal(mass_evidence(later, act, mask), base)
    assert torch.equal(mass_evidence(obs[:, :, :1], act, mask), base)


def test_unpushed_objects_fall_back_to_the_head_and_dynamics_ignore_evidence() -> None:
    m = evidence_member(0, gain=1.0)
    with torch.no_grad():
        m.evidence_head.weight.normal_(0.0, 1.0)  # any weights: unpushed still reads the head
    obs, act, mask, st, sm = _one_scene(3)
    z = m.infer_z(obs, act, st, mask, sm)
    assert z.shape == (3, MAX_OBJ, m.belief_dim)
    head_only = m.inv_mass_head(
        torch.cat([m.latent(z), obs[:, 0, 0, :, 6:7], obs[:, 0, 0, :, 7:8] / 30.0], -1)
    ).squeeze(-1)
    unpushed = m.evidence(z)[..., 1] == 0
    assert unpushed.any()
    torch.testing.assert_close(
        m.log_inv_mass(z, obs[:, 0, 0])[unpushed], head_only[unpushed].clamp(-6, 6)
    )
    prior = m.prior_z(mask)
    assert torch.all(m.evidence(prior) == 0)
    torch.testing.assert_close(
        m.log_inv_mass(prior, obs[:, 0, 0]),
        m.inv_mass_head(
            torch.cat([m.latent(prior), obs[:, 0, 0, :, 6:7], obs[:, 0, 0, :, 7:8] / 30.0], -1)
        )
        .squeeze(-1)
        .clamp(-6, 6),
    )
    # The dynamics read the encoder's z only: changing the evidence columns changes no rollout.
    z2 = torch.cat([m.latent(z), torch.randn_like(m.evidence(z))], -1)
    hist = obs[:, 0, :2]
    a = m.rollout(hist, st, act[:, 0], 3, mask, sm, z)
    b = m.rollout(hist, st, act[:, 0], 3, mask, sm, z2)
    assert torch.equal(a, b)


def test_gain_zero_is_exactly_the_old_readout() -> None:
    """With the gain and flag weights at 0 (the default init), every number equals the same
    weights loaded into a model without the path."""
    torch.manual_seed(0)
    old = LatentDynamics(**TINY, impulse_head=True)
    with torch.no_grad():
        old.inv_mass_head.weight.normal_(0.0, 0.3)
    new = LatentDynamics(**TINY, impulse_head=True, mass_evidence=True)
    res = new.load_state_dict(old.state_dict(), strict=False)
    assert res.missing_keys == ["evidence_head.weight"] and not res.unexpected_keys
    old.eval()
    new.eval()
    obs, act, mask, st, sm = _one_scene(3)
    zo, zn = old.infer_z(obs, act, st, mask, sm), new.infer_z(obs, act, st, mask, sm)
    assert torch.equal(zo, new.latent(zn))
    assert torch.equal(old.mass_estimate(zo, obs[:, 0, 0]), new.mass_estimate(zn, obs[:, 0, 0]))


def test_one_push_of_a_heavy_object_reads_its_mass_with_unit_gain() -> None:
    """Pymunk scene whose objects all weigh 4.5 (train range 0.5-2): one push of object 0 plus
    one experiment that pushes another object (the reference velocity) gives ~4.5 through the
    evidence path with gain 1 and a zero head, where a saturating readout cannot pass ~2.6."""
    scene = generate_scene(7, replace(RANGES["train"], mass=(4.5, 4.5)))
    true_m = scene_hidden_array(scene)[:, 0]
    assert np.allclose(true_m[: scene.n_objects], 4.5)
    exps = [
        run_experiment(scene, np.array([0.0, 0.3, 500.0])),
        run_experiment(scene, np.array([1.0, 2.0, 400.0])),
    ]
    m = LatentDynamics(**TINY, impulse_head=True, mass_evidence=True, evidence_gain_init=1.0)
    m.eval()
    z = m.infer_z_from_experiments(exps)
    mass = m.mass_estimate(z, torch.as_tensor(exps[0]["obs"][0])[None])[0]
    assert float(mass[0]) == pytest.approx(4.5, rel=0.02)
    assert float(mass[1]) == pytest.approx(4.5, rel=0.02)
    if scene.n_objects > 2:  # never pushed: the (zero) head's mass 1
        assert float(mass[2]) == pytest.approx(1.0)


def test_engine_rejects_mixed_members_and_var_head_sees_evidence() -> None:
    plain = LatentDynamics(**TINY, impulse_head=True)
    with torch.no_grad():
        plain.inv_mass_head.bias.fill_(0.1)
    with pytest.raises(ValueError, match="z widths"):
        LatentEnsembleEngine([plain, evidence_member(1)])
    m = evidence_member(2, var_head=True)
    with torch.no_grad():
        m.logmass_var_net[2].weight.normal_(0.0, 1.0)
    assert m.logmass_var_net[0].in_features == m.belief_dim + 2 + 2 + 6
    obs, act, mask, st, sm = _one_scene(2)
    z = m.infer_z(obs, act, st, mask, sm)
    counts = logmass_inputs(obs, act, mask)
    _, lv = m.logmass_head(z, obs[:, 0, 0], counts)
    shifted = torch.cat([m.latent(z), m.evidence(z) + torch.tensor([1.0, 0, 0, 0])], -1)
    _, lv2 = m.logmass_head(shifted, obs[:, 0, 0], counts)
    assert not torch.equal(lv, lv2)


@pytest.mark.parametrize("gain0", [0.0, 1.0])
def test_training_moves_the_gain_toward_the_evidence(gain0: float) -> None:
    """End to end on synthetic scenes (mass 0.5-2), the gain is trained, not fixed: from 0 the
    launch loss moves it up while in-range launch errors fall; from 1 (the unit slope of the
    evidence's definition) training keeps it near 1 instead of handing the job to z. WHY both:
    from 0 the head on z, which also fits the train range, takes part of the job, and the
    gain then rises slowly (here ~0.18 after 150 steps, launch error 0.36 -> 0.29); that
    share is what stops extrapolating."""
    train = _impulse_scenes(120, 6, seed=0)
    test = _impulse_scenes(40, 6, seed=1)
    seed_everything(0)
    m = LatentDynamics(**TINY, impulse_head=True, mass_evidence=True, evidence_gain_init=gain0)
    with torch.no_grad():
        m.normalizer.delta_std.copy_(torch.tensor([1.0, 1.0, 10.0, 10.0]))
    m.eval()
    before = float(np.nanmedian(launch_errors(m, test, infer_z_budget(m, test, 4), (4, 5))["rel"]))
    cfg = TrainConfig(
        batch_size=32,
        lr=1e-3,
        warmup_steps=10,
        max_steps=150,
        rollout_k=1,
        eval_every=0,
        log_every=0,
        num_threads=2,
        val_horizon=10,
    )
    ccfg = ContextConfig(
        k_max=4, windows_per_scene=1, encoder_lr=3e-3, warm_start=None, impulse_weight=1.0
    )
    train_context(m, train, None, cfg, ccfg, None)
    m.eval()
    after = float(np.nanmedian(launch_errors(m, test, infer_z_budget(m, test, 4), (4, 5))["rel"]))
    gain = float(m.evidence_head.weight[0, 0].detach())
    if gain0 == 0.0:
        assert gain > 0.1 and after < before, (gain, before, after)
    else:
        assert abs(gain - 1.0) < 0.2 and after < 0.05, (gain, before, after)
