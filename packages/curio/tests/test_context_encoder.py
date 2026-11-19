"""ContextEncoder invariances: prior, experiment order, object permutation, masks, no labels."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from curio.data.multi import experiment_view, generate_scene_set
from curio.env.scene import MAX_OBJ, MAX_STATIC, OBS_DIM
from curio.models.context_encoder import ContextEncoder
from curio.models.graph_dynamics import GraphDynamics
from curio.models.latent_dynamics import LatentDynamics, warm_start_dynamics

B, E, T = 3, 4, 20


def _inputs(seed: int = 0, n_real: int = 4) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(B, E, T, MAX_OBJ, OBS_DIM, generator=g) * 50.0
    obs[..., 0] += 400.0
    obs[..., 1] += 300.0
    obs[..., 6] = (torch.rand(B, 1, 1, MAX_OBJ, generator=g) > 0.5).float()
    obs[..., 7] = 15.0 + 25.0 * torch.rand(B, 1, 1, MAX_OBJ, generator=g)
    mask = torch.zeros(B, MAX_OBJ, dtype=torch.bool)
    mask[:, :n_real] = True
    obs = torch.where(mask[:, None, None, :, None], obs, 0.0)
    act = torch.stack(
        [
            torch.randint(0, n_real, (B, E), generator=g).float(),
            torch.rand(B, E, generator=g) * 6.28,
            100.0 + 700.0 * torch.rand(B, E, generator=g),
        ],
        dim=-1,
    )
    statics = torch.zeros(B, MAX_STATIC, 5)
    statics[:, 0] = torch.tensor([0.0, 0.0, 20.0, 800.0, 20.0])
    statics[:, 1] = torch.tensor([1.0, 20.0, 0.0, 20.0, 600.0])
    static_mask = torch.zeros(B, MAX_STATIC, dtype=torch.bool)
    static_mask[:, :2] = True
    return obs, act, statics, mask, static_mask


@pytest.fixture(scope="module")
def enc() -> ContextEncoder:
    torch.manual_seed(0)
    e = ContextEncoder(z_dim=5, hidden_dim=16)
    with torch.no_grad():
        e.prior_z.copy_(torch.arange(5.0))  # a non-zero prior, so "equals prior" is meaningful
    return e.eval()


def test_shapes_and_padding(enc: ContextEncoder) -> None:
    obs, act, st, mask, sm = _inputs()
    z = enc(obs, act, st, mask, sm)
    assert z.shape == (B, MAX_OBJ, 5)
    assert torch.all(z[:, 4:] == 0.0)
    assert torch.isfinite(z).all()


def test_no_experiments_gives_prior(enc: ContextEncoder) -> None:
    obs, act, st, mask, sm = _inputs()
    prior = torch.where(mask[..., None], enc.prior(B), 0.0)
    assert torch.equal(enc(obs[:, :0], act[:, :0], st, mask, sm), prior)
    none = torch.zeros(B, E, dtype=torch.bool)
    assert torch.equal(enc(obs, act, st, mask, sm, none), prior)
    obs2, act2, st2, _m, sm2 = _inputs(seed=7)
    assert torch.equal(enc(obs2, act2, st2, mask, sm2, none), prior)  # other inputs irrelevant


def test_experiment_order_invariance(enc: ContextEncoder) -> None:
    obs, act, st, mask, sm = _inputs()
    perm = torch.tensor([2, 0, 3, 1])
    a = enc(obs, act, st, mask, sm)
    b = enc(obs[:, perm], act[:, perm], st, mask, sm)
    assert torch.allclose(a, b, atol=1e-5)


def test_object_permutation_equivariance(enc: ContextEncoder) -> None:
    obs, act, st, mask, sm = _inputs(n_real=6)
    perm = torch.tensor([3, 5, 0, 1, 4, 2])
    inv = torch.argsort(perm)
    act_p = act.clone()
    act_p[..., 0] = inv[act[..., 0].long()].float()  # object k moves to slot inv[k]
    a = enc(obs, act, st, mask, sm)
    b = enc(obs[:, :, :, perm], act_p, st, mask[:, perm], sm)
    assert torch.allclose(a[:, perm], b, atol=1e-5)


def test_masked_experiments_and_padded_slots_ignored(enc: ContextEncoder) -> None:
    obs, act, st, mask, sm = _inputs()
    em = torch.tensor([[True, True, False, False]] * B)
    a = enc(obs, act, st, mask, sm, em)
    junk = obs.clone()
    junk[:, 2:] = torch.randn_like(junk[:, 2:]) * 1e4
    junk[:, :, :, 4:] = float("nan")  # padded slots hold garbage, even NaN
    act_j = act.clone()
    act_j[:, 2:] = torch.tensor([1.0, 3.0, 9999.0])
    b = enc(junk, act_j, st, mask, sm, em)
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(a, enc(obs[:, :2], act[:, :2], st, mask, sm), atol=1e-5)


def test_six_objects_work(enc: ContextEncoder) -> None:
    obs, act, st, mask, sm = _inputs(n_real=6)
    z = enc(obs, act, st, mask, sm)
    assert torch.isfinite(z).all() and not torch.all(z == 0.0)


def test_hidden_never_reaches_encoder() -> None:
    """The encoder has no argument that could carry labels; the real-data path goes through
    `experiment_view`, which exposes no `hidden` key."""
    assert "hidden" not in inspect.signature(ContextEncoder.forward).parameters
    row = generate_scene_set(3, "train", 2)
    data = {k: v[None] for k, v in row.items()}
    view = experiment_view(data, 0)
    assert all("hidden" not in exp for exp in view)
    torch.manual_seed(0)
    model = LatentDynamics(
        dynamics={"hidden_dim": 16, "n_message_passing": 1, "history": 2},
        encoder={"z_dim": 4, "hidden_dim": 8},
    ).eval()
    z = model.infer_z_from_experiments(view)
    assert z.shape == (1, MAX_OBJ, 4)
    assert torch.all(z[0, ~torch.as_tensor(row["mask"])] == 0.0)


def test_warm_start_reproduces_no_z_model() -> None:
    torch.manual_seed(0)
    base = GraphDynamics(hidden_dim=16, n_message_passing=1, history=2).eval()
    model = LatentDynamics(
        dynamics={"hidden_dim": 16, "n_message_passing": 1, "history": 2},
        encoder={"z_dim": 4, "hidden_dim": 8},
    ).eval()
    warm_start_dynamics(model, base.state_dict())
    obs, act, st, mask, sm = _inputs()
    hist = obs[:, 0, :2]
    z = torch.randn(B, MAX_OBJ, 4)  # any z: its input weights start at zero
    with torch.no_grad():
        np.testing.assert_allclose(
            base(hist, st, act[:, 0], mask, sm).numpy(),
            model(hist, st, act[:, 0], mask, sm, z=z).numpy(),
            atol=1e-4,
        )
