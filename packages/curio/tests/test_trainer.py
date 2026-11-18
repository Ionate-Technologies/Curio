"""Training loop, noise injection, checkpoints and the eval adapter, on a tiny generated dataset."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from curio.data.reader import load_split
from curio.data.writer import generate_split
from curio.eval.runner import LABEL_KEYS, evaluate_predictor
from curio.models.base import rollout_states
from curio.models.mlp import MLPDynamics
from curio.models.torch_predictor import TorchPredictor
from curio.train.trainer import (
    TrainConfig,
    TrajectoryTensors,
    add_state_noise,
    corrected_delta_target,
    curriculum_k,
    load_checkpoint,
    lr_factor,
    sample_windows,
    save_checkpoint,
    train,
)
from curio.utils.seeding import seed_everything


@pytest.fixture(scope="module")
def raw(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root: Path = tmp_path_factory.mktemp("data")
    generate_split("train", 6, base_seed=0, out_dir=root, shard_size=6)
    return load_split(root, "train")


@pytest.fixture(scope="module")
def tensors(raw: dict[str, Any]) -> TrajectoryTensors:
    return TrajectoryTensors.from_split(raw)


def _tiny(history: int = 1) -> MLPDynamics:
    return MLPDynamics(hidden_dim=32, n_layers=2, history=history)


def _cfg(**kw: Any) -> TrainConfig:
    base: dict[str, Any] = dict(
        batch_size=32,
        max_steps=20,
        warmup_steps=0,
        eval_every=0,
        log_every=0,
        val_n=6,
        val_horizon=10,
        num_threads=2,
        stats_rows=6,
    )
    base.update(kw)
    return TrainConfig(**base)


def test_hidden_never_reaches_the_model(raw: dict[str, Any]) -> None:
    garbage = dict(raw)
    garbage["hidden"] = np.full_like(raw["hidden"], 1e9)
    garbage["contacts"] = ~raw["contacts"]
    a, b = TrajectoryTensors.from_split(raw), TrajectoryTensors.from_split(garbage)
    for key in ("obs", "mask", "statics", "static_mask", "action"):
        assert torch.equal(getattr(a, key), getattr(b, key))
    wa = sample_windows(a, torch.Generator().manual_seed(0), 16, 2, 3)
    wb = sample_windows(b, torch.Generator().manual_seed(0), 16, 2, 3)
    assert torch.equal(wa.history, wb.history) and torch.equal(wa.future, wb.future)
    assert not hasattr(a, "hidden")


def test_noise_injection_targets(tensors: TrajectoryTensors) -> None:
    w = sample_windows(tensors, torch.Generator().manual_seed(0), 32, 2, 2)
    clean = add_state_noise(w.history, w.mask, 0.0, 0.0)
    plain = w.future[:, 0] - w.history[:, -1, :, :4]
    torch.testing.assert_close(corrected_delta_target(clean, w.future), plain)

    noisy = add_state_noise(w.history, w.mask, 2.0, 20.0, torch.Generator().manual_seed(1))
    assert not torch.equal(noisy, w.history)
    assert torch.equal(noisy[..., 4:], w.history[..., 4:])  # only x, y, vx, vy are noised
    assert torch.equal(
        noisy[~w.mask[:, None, :].expand(-1, 2, -1)],
        w.history[~w.mask[:, None, :].expand(-1, 2, -1)],
    )  # padding untouched
    target = corrected_delta_target(noisy, w.future)
    # Applying the corrected target to the noisy state lands exactly on the true next state.
    torch.testing.assert_close(noisy[:, -1, :, :4] + target, w.future[:, 0])


def test_schedules() -> None:
    cfg = _cfg(rollout_k=5, curriculum_steps=100, max_steps=200, warmup_steps=10)
    assert [curriculum_k(s, cfg) for s in (0, 24, 25, 50, 100, 150)] == [1, 1, 2, 3, 5, 5]
    assert lr_factor(0, cfg) == pytest.approx(0.1)
    assert lr_factor(10, cfg) == pytest.approx(1.0)
    assert lr_factor(200, cfg) == pytest.approx(cfg.min_lr_ratio)


def test_tiny_model_overfits(raw: dict[str, Any]) -> None:
    """The loop really learns: a small MLP memorises 3 trajectories (loss drops > 10x)."""
    seed_everything(0)
    model = MLPDynamics(hidden_dim=256, n_layers=3)
    small = TrajectoryTensors.from_split(raw, max_n=3)
    cfg = _cfg(max_steps=600, lr=1e-3, batch_size=128, weight_decay=0.0, num_threads=4)
    losses = train(model, small, None, cfg, None)["losses"]
    first, last = np.mean(losses[:10]), np.mean(losses[-20:])
    assert last < first / 10, (first, last)


def test_training_is_deterministic(tensors: TrajectoryTensors) -> None:
    curves = []
    for _ in range(2):
        seed_everything(3)
        model = _tiny(history=2)
        cfg = _cfg(seed=3, noise_pos=0.5, noise_vel=5.0, rollout_k=3, curriculum_steps=10)
        curves.append(train(model, tensors, None, cfg, None)["losses"])
    assert len(curves[0]) == 20 and curves[0] == curves[1]
    assert all(math.isfinite(x) for x in curves[0])


@pytest.fixture(scope="module")
def trained(tensors: TrajectoryTensors, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("run")
    seed_everything(0)
    model = _tiny(history=2)
    res = train(model, tensors, tensors, _cfg(eval_every=10, rollout_k=2), out, name="tiny")
    assert res["best"]["step"] > 0
    return out


def test_checkpoint_round_trip(trained: Path, raw: dict[str, Any], tmp_path: Path) -> None:
    model, ckpt = load_checkpoint(trained / "best.pt")
    assert ckpt["name"] == "tiny" and ckpt["model_kwargs"]["history"] == 2
    assert ckpt["provenance"]["train"]["split"] == "train"
    assert set(ckpt["val"]) >= {"pos_mae", "roll_mean"}
    assert (trained / "last.pt").exists() and (trained / "metrics.jsonl").exists()
    save_checkpoint(
        tmp_path / "again.pt",
        model,
        name="tiny",
        config=ckpt["config"],
        provenance=ckpt["provenance"],
        step=ckpt["step"],
        val=ckpt["val"],
    )
    again, _ = load_checkpoint(tmp_path / "again.pt")
    obs = torch.as_tensor(raw["obs"][:, :2])
    args = (torch.as_tensor(raw["statics"]), torch.as_tensor(raw["action"]))
    with torch.no_grad():
        torch.testing.assert_close(model(obs, *args), again(obs, *args), rtol=0, atol=0)


def test_torch_predictor_matches_manual_rollout(trained: Path, raw: dict[str, Any]) -> None:
    pred = TorchPredictor.from_checkpoint(trained / "best.pt")
    assert pred.name == "tiny" and pred.history == 2 and not pred.privileged
    batch = {k: v for k, v in raw.items() if k not in LABEL_KEYS}  # what the runner passes
    for start in (0, 30):
        out = pred.predict_states(batch, start, 7)
        assert out.shape == (6, 7, 6, 4) and out.dtype == np.float64
        assert np.all(out[~raw["mask"][:, None, :].repeat(7, axis=1)] == 0)
        idx = [max(0, start - 1), start]  # true history: frames start-1, start (0 repeated)
        with torch.no_grad():
            manual = rollout_states(
                pred.model,
                torch.as_tensor(raw["obs"][:, idx]),
                torch.as_tensor(raw["statics"]),
                torch.as_tensor(raw["action"]),
                7,
                torch.as_tensor(raw["mask"]),
                torch.as_tensor(raw["static_mask"]),
            )
        np.testing.assert_allclose(out, manual.double().numpy() * raw["mask"][:, None, :, None])


def test_trained_model_runs_through_eval(trained: Path, raw: dict[str, Any]) -> None:
    pred = TorchPredictor.from_checkpoint(trained / "last.pt", name="tiny_last")
    res = evaluate_predictor(pred, raw, batch_size=4)
    assert {"pos_mae", "rollout@50", "contact_f1"} <= set(res)
    assert all(math.isfinite(v) for v in res.values())
