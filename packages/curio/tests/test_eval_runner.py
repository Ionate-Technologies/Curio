"""The evaluation runner: oracle ~0, constant velocity worse, batch-size invariant aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from curio.data.reader import load_split
from curio.data.writer import generate_split
from curio.eval.runner import (
    COLUMNS,
    ERROR_KEYS,
    HORIZONS,
    ROLLOUT_STARTS,
    evaluate_all,
    evaluate_predictor,
    format_table,
    to_markdown,
)
from curio.models.baselines import Batch, ConstantVelocity, FittedEngine, Oracle

N_EXP = 12
ROLLOUT_KEYS = tuple(f"rollout@{h}" for h in HORIZONS)


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root: Path = tmp_path_factory.mktemp("data")
    generate_split("test_id", N_EXP, base_seed=0, out_dir=root, shard_size=5)
    return load_split(root, "test_id")


@pytest.fixture(scope="module")
def results(data: dict[str, Any]) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    return evaluate_all([ConstantVelocity(), Oracle(), FittedEngine()], data, batch_size=5)


class _Perfect:
    """Returns the stored truth itself: every error must be exactly zero."""

    name = "perfect"

    def predict_states(self, batch: Batch, start: int, n_steps: int) -> np.ndarray:
        return np.asarray(batch["obs"][:, start + 1 : start + 1 + n_steps, :, :4], np.float64)


def test_protocol_constants_fit_the_trajectory(data: dict[str, Any]) -> None:
    t_len = data["obs"].shape[1]
    assert all(s + max(HORIZONS) <= t_len - 1 for s in ROLLOUT_STARTS)


def test_oracle_is_near_zero(results: tuple[dict[str, dict[str, float]], dict[str, str]]) -> None:
    oracle = results[0]["oracle"]
    for key in (*ERROR_KEYS, *ROLLOUT_KEYS):
        assert oracle[key] < 1e-2, key
    assert oracle["contact_f1"] == 1.0


def test_constant_velocity_is_worse_and_grows_with_horizon(
    results: tuple[dict[str, dict[str, float]], dict[str, str]],
) -> None:
    cv, oracle = results[0]["constant_velocity"], results[0]["oracle"]
    for key in (*ERROR_KEYS, *ROLLOUT_KEYS):
        assert cv[key] > oracle[key], key
    rolls = [cv[k] for k in ROLLOUT_KEYS]
    assert rolls[0] > 0 and rolls == sorted(rolls)
    assert cv["rollout@50"] > cv["rollout@1"]


def test_fitted_engine_is_pending_not_dropped(
    results: tuple[dict[str, dict[str, float]], dict[str, str]],
) -> None:
    res, notes = results
    assert res["fitted_engine"] == {}
    assert "Milestone 2" in notes["fitted_engine"]


def test_perfect_predictor_scores_exactly_zero(data: dict[str, Any]) -> None:
    r = evaluate_predictor(_Perfect(), data, batch_size=7)
    for key in (*ERROR_KEYS, *ROLLOUT_KEYS):
        assert r[key] == 0.0, key
    assert r["contact_precision"] == r["contact_recall"] == r["contact_f1"] == 1.0


@pytest.mark.parametrize("predictor", [ConstantVelocity(), Oracle()], ids=lambda p: p.name)
def test_aggregation_is_batch_size_invariant(
    data: dict[str, Any], predictor: ConstantVelocity | Oracle
) -> None:
    runs = [evaluate_predictor(predictor, data, batch_size=b) for b in (1, 5, N_EXP)]
    for other in runs[1:]:
        assert other.keys() == runs[0].keys()
        for key, value in runs[0].items():
            assert other[key] == pytest.approx(value, rel=1e-9, abs=1e-12), key


def test_tables_list_every_model_and_column(
    results: tuple[dict[str, dict[str, float]], dict[str, str]],
) -> None:
    res, notes = results
    for text in (format_table(res, "test_id", notes=notes), to_markdown(res, "test_id")):
        for name in res:
            assert name in text
        for _key, label in COLUMNS:
            assert label in text
        assert "not implemented (Milestone 2)" in text
    lines = format_table(res, "t").splitlines()
    assert len({len(line) for line in lines[1:4]}) == 1  # header, rule and first row align


def test_results_round_trip_through_json(
    results: tuple[dict[str, dict[str, float]], dict[str, str]],
) -> None:
    res, notes = results
    payload = {"results": res, "not_implemented": notes}
    assert json.loads(json.dumps(payload)) == payload


class _KeyRecorder:
    """Records which batch entries an ordinary (non-privileged) predictor is handed."""

    name = "key_recorder"

    def __init__(self) -> None:
        self.seen: set[str] = set()

    def predict_states(self, batch, start: int, n_steps: int) -> np.ndarray:
        self.seen |= set(batch)
        return np.zeros((len(batch["obs"]), n_steps, batch["obs"].shape[2], 4))


def test_ordinary_predictors_never_receive_labels(tmp_path) -> None:
    from curio.data.reader import load_split
    from curio.data.writer import generate_split
    from curio.eval.runner import LABEL_KEYS, evaluate_predictor

    generate_split("test_id", 4, 0, tmp_path)
    recorder = _KeyRecorder()
    evaluate_predictor(recorder, load_split(tmp_path, "test_id"))
    assert {"obs", "mask", "statics", "action"} <= recorder.seen
    assert not (recorder.seen & LABEL_KEYS)
