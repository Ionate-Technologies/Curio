"""Interface stubs for later milestones: they import, construct, and fail loudly until built.

Also tests the two pieces that are real already: `Ensemble` (model-agnostic plumbing) and the
random candidate proposal / random strategy.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable

import numpy as np
import pytest
import torch
from torch import nn

from curio.active.candidates import N_CANDIDATES, propose_candidates
from curio.active.loop import ActiveRunResult, run_active_loop
from curio.active.strategies import (
    DisagreementStrategy,
    ExperimentContext,
    HeuristicStrategy,
    InfoGainStrategy,
    RandomStrategy,
    Strategy,
)
from curio.env.actions import IMPULSE_RANGE
from curio.env.generator import generate_scene
from curio.env.scene import MAX_OBJ, MAX_STATIC, OBS_DIM
from curio.eval.calibration import (
    ensemble_nll,
    error_disagreement_correlation,
    interval_coverage,
)
from curio.eval.gallery import save_gallery, worst_rollouts
from curio.eval.probes import fit_linear_probe
from curio.models.base import DynamicsModel, check_delta_shape, check_inputs
from curio.models.context_encoder import ContextEncoder
from curio.models.ensemble import Ensemble
from curio.models.graph_dynamics import GraphDynamics
from curio.models.mlp import MLPDynamics

B, H = 2, 3


def _inputs(b: int = B, h: int = H) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.zeros(b, h, MAX_OBJ, OBS_DIM), torch.zeros(b, MAX_STATIC, 5), torch.zeros(b, 3)


def _context() -> ExperimentContext:
    return ExperimentContext(
        obs0=np.zeros((MAX_OBJ, OBS_DIM)),
        mask=np.array([True, True, True, False, False, False]),
        statics=np.zeros((MAX_STATIC, 5)),
        static_mask=np.ones(MAX_STATIC, dtype=bool),
    )


class _Const(nn.Module):
    """Fake member: returns a fixed value everywhere, whatever the input."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(
        self,
        obs_history: torch.Tensor,
        statics: torch.Tensor,
        action: torch.Tensor,
        mask: torch.Tensor | None = None,
        static_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.full((obs_history.shape[0], MAX_OBJ, 4), self.value)


# --- Stubs raise with their milestone ------------------------------------------------------


def _stub_calls() -> list[tuple[str, Callable[[], object]]]:
    obs, st, act = _inputs()
    mask = torch.ones(B, MAX_OBJ, dtype=torch.bool)
    exp_obs = torch.zeros(B, 1, 5, MAX_OBJ, OBS_DIM)
    z = np.zeros((4, MAX_OBJ, 8))
    hidden = np.zeros((4, MAX_OBJ, 3))
    m = np.ones((4, MAX_OBJ), dtype=bool)
    arr = np.zeros((4, MAX_OBJ, 4))
    cands = propose_candidates(np.random.default_rng(0), 3, 8)
    ctx, rng = _context(), np.random.default_rng(0)
    return [
        ("Milestone 2", lambda: MLPDynamics()(obs, st, act)),
        ("Milestone 3", lambda: GraphDynamics()(obs, st, act)),
        ("Milestone 4", lambda: ContextEncoder()(exp_obs, torch.zeros(B, 1, 3), st, mask)),
        ("Milestone 4", lambda: ContextEncoder().prior(B)),
        (
            "Milestone 4",
            lambda: ContextEncoder().posterior(exp_obs, torch.zeros(B, 1, 3), st, mask),
        ),
        ("Milestone 5", lambda: HeuristicStrategy().select(cands, ctx, rng)),
        ("Milestone 5", lambda: DisagreementStrategy().select(cands, ctx, rng)),
        ("Milestone 5", lambda: InfoGainStrategy().select(cands, ctx, rng)),
        ("Milestone 5", lambda: run_active_loop(generate_scene(0), RandomStrategy(), 3, rng)),
        ("Milestone 4", lambda: fit_linear_probe(z, hidden, m)),
        ("Milestone 5", lambda: interval_coverage(arr, arr, arr, m)),
        ("Milestone 5", lambda: ensemble_nll(arr, arr, arr, m)),
        ("Milestone 5", lambda: error_disagreement_correlation(arr, arr, arr, m)),
        (
            "Milestone 2",
            lambda: worst_rollouts(np.zeros(4), arr, np.zeros(4), model="m", split="s"),
        ),
        ("Milestone 2", lambda: save_gallery([], "unused", preset="train")),
    ]


@pytest.mark.parametrize(("milestone", "call"), _stub_calls())
def test_stub_raises_with_milestone(milestone: str, call: Callable[[], object]) -> None:
    with pytest.raises(NotImplementedError, match=milestone):
        call()


def test_constructors_store_hyperparameters() -> None:
    mlp = MLPDynamics(hidden_dim=32, n_layers=2, history=4)
    assert (mlp.hidden_dim, mlp.n_layers, mlp.history) == (32, 2, 4)
    g = GraphDynamics(hidden_dim=16, n_message_passing=2, radius=50.0, z_dim=6, history=2)
    assert (g.hidden_dim, g.n_message_passing, g.radius, g.z_dim, g.history) == (16, 2, 50.0, 6, 2)
    assert GraphDynamics().n_message_passing == 3
    enc = ContextEncoder(hidden_dim=64)
    assert (enc.z_dim, enc.hidden_dim) == (8, 64)
    for model in (mlp, g, enc):
        assert isinstance(model, nn.Module)
    assert isinstance(mlp, DynamicsModel) and isinstance(g, DynamicsModel)
    with pytest.raises(ValueError):
        GraphDynamics(radius=0.0)


# --- Contract helpers ------------------------------------------------------------------------


def test_contract_helpers() -> None:
    assert check_inputs(*_inputs()) == (B, H)
    with pytest.raises(ValueError):
        check_inputs(torch.zeros(B, H, MAX_OBJ - 1, OBS_DIM), *_inputs()[1:])
    d = torch.zeros(B, MAX_OBJ, 4)
    assert check_delta_shape(d, B) is d
    with pytest.raises(ValueError):
        check_delta_shape(torch.zeros(B, MAX_OBJ, 3))
    with pytest.raises(ValueError):
        check_delta_shape(d, B + 1)


# --- Ensemble ----------------------------------------------------------------------------------


def test_ensemble_mean_std() -> None:
    ens = Ensemble([_Const(1.0), _Const(2.0), _Const(6.0)])
    mean, std = ens(*_inputs())
    assert mean.shape == std.shape == (B, MAX_OBJ, 4)
    torch.testing.assert_close(mean, torch.full((B, MAX_OBJ, 4), 3.0))
    expected_std = float(np.std([1.0, 2.0, 6.0]))  # population std, ddof=0
    torch.testing.assert_close(std, torch.full((B, MAX_OBJ, 4), expected_std))
    assert ens.forward_members(*_inputs()).shape == (3, B, MAX_OBJ, 4)
    assert ens.k == 3


def test_ensemble_single_member_and_mask() -> None:
    mean, std = Ensemble([_Const(2.5)])(*_inputs())
    assert torch.all(mean == 2.5) and torch.all(std == 0.0)

    mask = torch.zeros(B, MAX_OBJ, dtype=torch.bool)
    mask[:, :2] = True
    mean, std = Ensemble([_Const(1.0), _Const(3.0)])(*_inputs(), mask)
    assert torch.all(mean[:, :2] == 2.0) and torch.all(std[:, :2] == 1.0)
    assert torch.all(mean[:, 2:] == 0.0) and torch.all(std[:, 2:] == 0.0)
    with pytest.raises(ValueError):
        Ensemble([])


# --- Candidates and random strategy --------------------------------------------------------


def test_propose_candidates() -> None:
    c = propose_candidates(np.random.default_rng(7), n_objects=3)
    assert c.shape == (N_CANDIDATES, 3) and c.dtype == np.float64
    np.testing.assert_array_equal(c, propose_candidates(np.random.default_rng(7), 3))
    assert not np.array_equal(c, propose_candidates(np.random.default_rng(8), 3))
    ids = c[:, 0]
    assert np.all(ids == np.round(ids)) and ids.min() >= 0 and ids.max() <= 2
    assert np.all((c[:, 1] >= 0.0) & (c[:, 1] <= 2 * np.pi))
    assert np.all((c[:, 2] >= IMPULSE_RANGE[0]) & (c[:, 2] <= IMPULSE_RANGE[1]))
    np.testing.assert_array_equal(c, c.astype(np.float32))  # survives float32 storage
    assert propose_candidates(np.random.default_rng(0), 1, n=5).shape == (5, 3)


def test_random_strategy() -> None:
    cands = propose_candidates(np.random.default_rng(0), 3, n=10)
    strat = RandomStrategy()
    assert isinstance(strat, Strategy) and strat.name == "random"
    picks = [strat.select(cands, _context(), np.random.default_rng(s)) for s in range(50)]
    assert all(0 <= p < 10 for p in picks) and len(set(picks)) > 1
    again = [strat.select(cands, _context(), np.random.default_rng(s)) for s in range(50)]
    assert picks == again
    with pytest.raises(ValueError):
        strat.select(np.zeros((0, 3)), _context(), np.random.default_rng(0))


def test_context_and_result_types() -> None:
    assert _context().n_objects == 3
    assert "hidden" not in ExperimentContext.__dataclass_fields__
    assert "z_estimates" in ActiveRunResult.__dataclass_fields__


# --- Import hygiene ----------------------------------------------------------------------------


def test_model_eval_active_do_not_import_pygame() -> None:
    code = (
        "import sys\n"
        "import curio.models, curio.active, curio.eval\n"
        "import curio.models.base, curio.models.mlp, curio.models.graph_dynamics\n"
        "import curio.models.context_encoder, curio.models.ensemble\n"
        "import curio.active.candidates, curio.active.strategies, curio.active.loop\n"
        "import curio.eval.probes, curio.eval.calibration, curio.eval.gallery\n"
        "assert 'pygame' not in sys.modules, 'pygame was imported'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
