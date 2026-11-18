"""MLP baseline and shared features: contract, padding, hidden-label isolation, normalisation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from curio.env.scene import MAX_OBJ, MAX_STATIC, OBS_DIM
from curio.models.base import DynamicsModel, check_delta_shape, rollout_states
from curio.models.mlp import MLPDynamics
from curio.train.features import (
    FeatureConfig,
    action_features,
    delta_prior,
    fit_feature_stats,
    object_feature_dim,
)
from curio.utils.normalize import Normalizer

B = 5


def _inputs(h: int = 1, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random contract inputs with 3 real objects and 4 real statics."""
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(B, h, MAX_OBJ, OBS_DIM, generator=g) * 50 + 100
    obs[..., 7] = 20.0
    mask = torch.zeros(B, MAX_OBJ, dtype=torch.bool)
    mask[:, :3] = True
    obs[:, :, ~mask[0]] = 0.0
    statics = torch.rand(B, MAX_STATIC, 5, generator=g) * 400
    statics[..., 0] = torch.tensor([0, 1, 1, 3, 2, 2], dtype=torch.float32)
    static_mask = torch.zeros(B, MAX_STATIC, dtype=torch.bool)
    static_mask[:, :4] = True
    statics[:, 4:] = 0.0  # padded statics are zero rows, as in the dataset
    action = torch.tensor([[1.0, 0.5, 300.0]]).repeat(B, 1)
    return {
        "obs_history": obs,
        "statics": statics,
        "action": action,
        "mask": mask,
        "static_mask": static_mask,
    }


def test_forward_contract_shape() -> None:
    model = MLPDynamics(hidden_dim=16, n_layers=2, history=2)
    assert isinstance(model, DynamicsModel)
    out = model(**_inputs(h=2))
    assert check_delta_shape(out, B) is out
    with pytest.raises(ValueError):
        model(**_inputs(h=1))  # fewer frames than the model's history
    # A longer history is cut to the last `history` frames.
    inp = _inputs(h=3)
    short = {**inp, "obs_history": inp["obs_history"][:, 1:]}
    torch.testing.assert_close(model(**inp), model(**short))


def test_padded_slots_zero_and_isolated() -> None:
    torch.manual_seed(0)
    model = MLPDynamics(hidden_dim=16, n_layers=2)
    inp = _inputs()
    out = model(**inp)
    assert torch.all(out[:, 3:] == 0.0)
    # Garbage in padded object/static slots changes nothing.
    dirty = {k: v.clone() for k, v in inp.items()}
    dirty["obs_history"][:, :, 3:] = 1e6
    dirty["statics"][:, 4:] = -1e6
    torch.testing.assert_close(model(**dirty), out)
    # No gradient flows from padded outputs, even with a loss on every slot.
    obs = inp["obs_history"].clone().requires_grad_(True)
    model(**{**inp, "obs_history": obs})[:, 3:].sum().backward()
    for p in model.parameters():
        assert p.grad is None or torch.all(p.grad == 0)


def test_mask_defaults_from_size_column() -> None:
    model = MLPDynamics(hidden_dim=8, n_layers=1)
    inp = _inputs()
    no_mask = {**inp, "mask": None, "static_mask": None}
    torch.testing.assert_close(model(**no_mask), model(**inp))


def test_action_one_hot() -> None:
    act = torch.tensor([[2.0, 0.0, 100.0], [-1.0, 1.0, 50.0]])
    f = action_features(act)
    assert f.shape == (2, MAX_OBJ, 3)
    torch.testing.assert_close(f[0, 2], torch.tensor([1.0, 100.0, 0.0]))
    assert torch.all(f[0, [0, 1, 3, 4, 5]] == 0) and torch.all(f[1] == 0)


def test_feature_dims() -> None:
    assert object_feature_dim(FeatureConfig(1, True, True)) == 7 + 3 + 3
    assert object_feature_dim(FeatureConfig(2, False, False)) == 2 * 4 + 3


def test_normalizer_round_trip_and_stats() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 3.0, size=(200, 4))
    n = Normalizer.fit(x)
    np.testing.assert_allclose(n.invert(n.apply(x)), x)
    np.testing.assert_allclose(Normalizer.from_dict(n.to_dict()).mean, n.mean)

    obs = rng.normal(0, 100, size=(20, 10, MAX_OBJ, OBS_DIM)).astype(np.float32)
    mask = np.zeros((20, MAX_OBJ), dtype=bool)
    mask[:, :3] = True
    obs[:, :, 3:] = 1e5  # padding garbage must not reach the statistics
    statics = rng.uniform(0, 400, size=(20, MAX_STATIC, 5)).astype(np.float32)
    static_mask = np.ones((20, MAX_STATIC), dtype=bool)
    action = np.tile(np.array([0.0, 1.0, 200.0], dtype=np.float32), (20, 1))
    cfg = FeatureConfig(history=2)
    stats = fit_feature_stats(obs, mask, statics, static_mask, action, cfg)
    assert stats["obj"].mean.shape == (object_feature_dim(cfg),)
    assert abs(stats["obj"].mean[0]) < 100  # x mean of real objects only
    np.testing.assert_allclose(stats["obj"].mean[:7], stats["obj"].mean[7:14])  # shared per frame
    # The model's buffers round-trip the statistics.
    model = MLPDynamics(hidden_dim=8, n_layers=1, history=2)
    model.normalizer.set_stats(stats)
    back = model.normalizer.stats()
    for key in stats:
        np.testing.assert_allclose(back[key].std, stats[key].std, rtol=1e-6)


def test_zero_output_equals_prior_plus_mean() -> None:
    model = MLPDynamics(hidden_dim=8, n_layers=1)
    torch.nn.init.zeros_(model.head.weight)
    torch.nn.init.zeros_(model.head.bias)
    inp = _inputs()
    out = model(**inp)
    want = delta_prior(inp["obs_history"][:, -1, :, :4])
    torch.testing.assert_close(out[:, :3], want[:, :3])


def test_rollout_states_matches_manual_loop() -> None:
    torch.manual_seed(1)
    model = MLPDynamics(hidden_dim=16, n_layers=2, history=2)
    inp = _inputs(h=2)
    with torch.no_grad():
        states = rollout_states(
            model,
            inp["obs_history"],
            inp["statics"],
            inp["action"],
            3,
            inp["mask"],
            inp["static_mask"],
        )
        hist = inp["obs_history"].clone()
        for k in range(3):
            d = model(hist, inp["statics"], inp["action"], inp["mask"], inp["static_mask"])
            nxt = hist[:, -1].clone()
            nxt[..., :4] += d
            torch.testing.assert_close(states[:, k], nxt[..., :4])
            hist = torch.cat([hist[:, 1:], nxt[:, None]], dim=1)
    assert torch.all(states[:, :, 3:] == inp["obs_history"][:, -1:, 3:, :4])
