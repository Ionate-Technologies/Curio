"""Graph dynamics model: contract, symmetries, masking, radius, z hook, training and checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from curio.data.reader import load_split
from curio.data.writer import generate_split
from curio.env.scene import MAX_OBJ, MAX_STATIC, OBS_DIM
from curio.eval.runner import LABEL_KEYS
from curio.models.base import DynamicsModel, check_delta_shape, rollout_states
from curio.models.graph_dynamics import GraphDynamics
from curio.models.torch_predictor import TorchPredictor
from curio.train.trainer import TrainConfig, TrajectoryTensors, build_model, train
from curio.utils.seeding import seed_everything

B = 4
ATOL = 1e-5  # sums over permuted edges round differently in float32


def _inputs(n_real: int = 3, h: int = 2, seed: int = 0) -> dict[str, torch.Tensor]:
    """Contract inputs: `n_real` objects packed close together in a box with a floor nearby."""
    g = torch.Generator().manual_seed(seed)
    obs = torch.zeros(B, h, MAX_OBJ, OBS_DIM)
    obs[..., 0] = 300 + torch.rand(B, 1, MAX_OBJ, generator=g) * 120
    obs[..., 1] = 60 + torch.rand(B, 1, MAX_OBJ, generator=g) * 80
    obs[..., 2:4] = torch.randn(B, h, MAX_OBJ, 2, generator=g) * 200
    obs[..., 4] = torch.rand(B, 1, MAX_OBJ, generator=g)
    obs[..., 6] = (torch.rand(B, 1, MAX_OBJ, generator=g) > 0.5).float()
    obs[..., 7] = 15 + torch.rand(B, 1, MAX_OBJ, generator=g) * 25
    mask = torch.zeros(B, MAX_OBJ, dtype=torch.bool)
    mask[:, :n_real] = True
    obs[:, :, ~mask[0]] = 0.0
    statics = torch.zeros(B, MAX_STATIC, 5)
    statics[:, 0] = torch.tensor([0.0, 0.0, 50.0, 800.0, 50.0])  # floor
    statics[:, 1] = torch.tensor([1.0, 250.0, 0.0, 250.0, 600.0])  # wall
    statics[:, 2] = torch.tensor([2.0, 300.0, 200.0, 500.0, 150.0])  # ramp
    statics[:, 3] = torch.tensor([3.0, 0.0, 600.0, 800.0, 600.0])  # ceiling
    static_mask = torch.zeros(B, MAX_STATIC, dtype=torch.bool)
    static_mask[:, :4] = True
    action = torch.tensor([[1.0, 0.7, 400.0]]).repeat(B, 1)
    return {
        "obs_history": obs,
        "statics": statics,
        "action": action,
        "mask": mask,
        "static_mask": static_mask,
    }


def _model(**kw: Any) -> GraphDynamics:
    torch.manual_seed(0)
    base: dict[str, Any] = dict(hidden_dim=32, n_message_passing=2, history=2, radius=60.0)
    base.update(kw)
    return GraphDynamics(**base).eval()


def test_contract_shape_and_registry() -> None:
    model = _model()
    assert isinstance(model, DynamicsModel)
    out = model(**_inputs())
    assert check_delta_shape(out, B) is out
    with pytest.raises(ValueError):
        model(**_inputs(h=1))
    built = build_model({"class": "graph", **model.hparams()})
    assert isinstance(built, GraphDynamics) and built.hparams() == model.hparams()


def test_permutation_equivariance() -> None:
    model = _model()
    inp = _inputs(n_real=4)
    perm = torch.tensor([3, 5, 0, 2, 1, 4])  # new slot k holds old object perm[k]
    inv = torch.argsort(perm)
    p = dict(inp)
    p["obs_history"] = inp["obs_history"][:, :, perm]
    p["mask"] = inp["mask"][:, perm]
    p["action"] = inp["action"].clone()
    p["action"][:, 0] = inv[inp["action"][:, 0].long()].float()  # pushed object follows its slot
    out, out_p = model(**inp), model(**p)
    torch.testing.assert_close(out_p, out[:, perm], atol=ATOL, rtol=1e-5)


def test_static_order_invariance() -> None:
    model = _model()
    inp = _inputs()
    perm = torch.tensor([5, 2, 0, 4, 3, 1])
    p = {**inp, "statics": inp["statics"][:, perm], "static_mask": inp["static_mask"][:, perm]}
    torch.testing.assert_close(model(**p), model(**inp), atol=ATOL, rtol=1e-5)


def test_padded_slots_zero_and_isolated() -> None:
    model = _model()
    inp = _inputs()
    out = model(**inp)
    assert torch.all(out[:, 3:] == 0.0)
    dirty = {k: v.clone() for k, v in inp.items()}
    dirty["obs_history"][:, :, 3:] = 1e6
    dirty["statics"][:, 4:] = -1e6
    torch.testing.assert_close(model(**dirty), out, rtol=0, atol=0)


def test_far_object_has_no_influence() -> None:
    model = _model(radius=60.0)
    inp = _inputs(n_real=3)
    far = {k: v.clone() for k, v in inp.items()}
    # Object 2 moved to the far side of the room: > 60 px surface gap from objects 0 and 1.
    far["obs_history"][:, :, 2, 0] = 700.0
    far["obs_history"][:, :, 2, 1] = 400.0
    changed = {k: v.clone() for k, v in far.items()}
    changed["obs_history"][:, :, 2, 2:4] = -999.0  # its velocity does not reach anyone
    changed["obs_history"][:, :, 2, 7] = 39.0
    a, b = model(**far), model(**changed)
    torch.testing.assert_close(a[:, :2], b[:, :2], rtol=0, atol=0)
    assert not torch.allclose(a[:, 2], b[:, 2])
    # Within the radius the same change does matter (the mask, not the features, cut it).
    near = {k: v.clone() for k, v in inp.items()}
    near["obs_history"][:, :, 2, :2] = inp["obs_history"][:, :, 0, :2] + 70.0
    near2 = {k: v.clone() for k, v in near.items()}
    near2["obs_history"][:, :, 2, 2:4] = -999.0
    assert not torch.allclose(model(**near)[:, 0], model(**near2)[:, 0])


def test_six_objects_without_count_notion() -> None:
    model = _model()
    out = model(**_inputs(n_real=6))
    assert torch.isfinite(out).all() and torch.all(out.abs().sum(-1) > 0)
    # Same model, an object added far away: the others are unaffected.
    two = _inputs(n_real=2)
    three = {k: v.clone() for k, v in two.items()}
    three["mask"][:, 2] = True
    three["obs_history"][:, :, 2] = torch.tensor([700.0, 450.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0])
    torch.testing.assert_close(model(**three)[:, :2], model(**two)[:, :2], rtol=0, atol=0)


def test_z_conditioning() -> None:
    inp = _inputs()
    plain = _model()
    torch.testing.assert_close(plain(**inp, z=torch.zeros(B, MAX_OBJ, 0)), plain(**inp))
    with pytest.raises(ValueError):
        plain(**inp, z=torch.zeros(B, MAX_OBJ, 4))
    model = _model(z_dim=4)
    with pytest.raises(ValueError):
        model(**inp)
    z = torch.randn(B, MAX_OBJ, 4, generator=torch.Generator().manual_seed(1))
    a = model(**inp, z=z)
    z2 = z.clone()
    z2[:, 0] += 1.0
    assert not torch.allclose(a, model(**inp, z=z2))
    z3 = z.clone()
    z3[:, 4:] = 1e3  # z of padded slots is ignored
    torch.testing.assert_close(model(**inp, z=z3), a, rtol=0, atol=0)
    # rollout_states forwards z to every step.
    states = rollout_states(
        model,
        *[inp[k] for k in ("obs_history", "statics", "action")],
        3,
        inp["mask"],
        inp["static_mask"],
        z,
    )
    assert states.shape == (B, 3, MAX_OBJ, 4)


@pytest.fixture(scope="module")
def raw(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root: Path = tmp_path_factory.mktemp("data")
    generate_split("train", 6, base_seed=0, out_dir=root, shard_size=6)
    return load_split(root, "train")


def test_hidden_labels_never_reach_the_model(raw: dict[str, Any]) -> None:
    """The model's only inputs are the contract tensors; hidden labels change nothing."""
    model = _model()
    batch = {k: v for k, v in raw.items() if k not in LABEL_KEYS}
    assert "hidden" not in batch
    pred = TorchPredictor(model, "g")
    a = pred.predict_states(batch, 10, 3)
    garbage = {**raw, "hidden": np.full_like(raw["hidden"], 1e9)}
    b = pred.predict_states({k: v for k, v in garbage.items() if k not in LABEL_KEYS}, 10, 3)
    np.testing.assert_array_equal(a, b)
    import inspect

    assert "hidden" not in inspect.signature(GraphDynamics.forward).parameters


def test_trains_and_round_trips(raw: dict[str, Any], tmp_path: Path) -> None:
    data = TrajectoryTensors.from_split(raw)
    seed_everything(0)
    model = GraphDynamics(hidden_dim=32, n_message_passing=2, history=2)
    cfg = TrainConfig(
        batch_size=32,
        max_steps=15,
        warmup_steps=0,
        eval_every=0,
        log_every=0,
        val_n=6,
        val_horizon=10,
        num_threads=2,
        stats_rows=6,
        noise_pos=0.5,
        noise_vel=5.0,
        rollout_k=2,
    )
    res = train(model, data, data, cfg, tmp_path, name="graph_tiny")
    assert res["steps"] == 15 and all(np.isfinite(res["losses"]))
    assert float(model.normalizer.delta_std[2]) != 1.0  # stats were fitted
    pred = TorchPredictor.from_checkpoint(tmp_path / "last.pt")
    assert pred.name == "graph_tiny" and pred.history == 2
    batch = {k: v for k, v in raw.items() if k not in LABEL_KEYS}
    out = pred.predict_states(batch, 5, 4)
    with torch.no_grad():
        idx = [4, 5]
        manual = rollout_states(
            model.eval(),
            torch.as_tensor(raw["obs"][:, idx]),
            torch.as_tensor(raw["statics"]),
            torch.as_tensor(raw["action"]),
            4,
            torch.as_tensor(raw["mask"]),
            torch.as_tensor(raw["static_mask"]),
        )
    np.testing.assert_allclose(out, manual.double().numpy() * raw["mask"][:, None, :, None])
