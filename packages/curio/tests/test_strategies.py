"""Strategies on hand-built scenes and fake engines with known beliefs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from curio.active.engines import PRIOR_STD, SampleEngine
from curio.active.strategies import (
    DisagreementStrategy,
    ExpectedInfoStrategy,
    ExperimentContext,
    HeuristicStrategy,
    InfoGainStrategy,
    PastExperiment,
    exercise,
)
from curio.env.scene import BOX, CIRCLE, MAX_OBJ, MAX_STATIC, OBS_DIM


def _scene_obs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Three objects on a line: 0 at x=100, 1 at x=300, 2 at x=600; floor at y=0."""
    obs0 = np.zeros((MAX_OBJ, OBS_DIM))
    for i, x in enumerate((100.0, 300.0, 600.0)):
        obs0[i, :2] = (x, 200.0)
        obs0[i, 6] = CIRCLE if i != 1 else BOX
        obs0[i, 7] = 20.0
    mask = np.array([True, True, True, False, False, False])
    statics = np.zeros((MAX_STATIC, 5))
    statics[0] = (0, 0.0, 0.0, 800.0, 0.0)
    static_mask = np.zeros(MAX_STATIC, dtype=bool)
    static_mask[0] = True
    return obs0, mask, statics, static_mask


def _past(obj: int, obs0: np.ndarray) -> PastExperiment:
    """A quiet experiment (everything frozen) that pushed `obj`."""
    obs = np.repeat(obs0[None], 10, axis=0)
    return PastExperiment(action=np.array([obj, 0.0, 300.0]), obs=obs)


def test_heuristic_pushes_untested_object_at_neighbour() -> None:
    obs0, mask, statics, static_mask = _scene_obs()
    ctx = ExperimentContext(
        obs0=obs0,
        mask=mask,
        statics=statics,
        static_mask=static_mask,
        past=(_past(0, obs0), _past(1, obs0)),
    )
    # Object 2 is untested; its nearest neighbour (object 1) is to the LEFT (angle pi).
    cands = np.array(
        [
            [0.0, np.pi, 800.0],  # tested object
            [1.0, 0.0, 800.0],  # tested object
            [2.0, 0.0, 400.0],  # untested, pointing away from everything
            [2.0, np.pi + 0.05, 400.0],  # untested, at the neighbour
            [2.0, np.pi / 2, 400.0],  # untested, straight up (ceiling-less: away)
        ]
    )
    assert HeuristicStrategy().select(cands, ctx, np.random.default_rng(0)) == 3


def test_heuristic_single_object_aims_at_surface() -> None:
    obs0, _, statics, static_mask = _scene_obs()
    mask = np.array([True, False, False, False, False, False])
    ctx = ExperimentContext(obs0=obs0, mask=mask, statics=statics, static_mask=static_mask)
    cands = np.array([[0.0, np.pi / 2, 400.0], [0.0, -np.pi / 2, 400.0], [0.0, 0.0, 400.0]])
    assert HeuristicStrategy().select(cands, ctx, np.random.default_rng(0)) == 1  # at the floor


class _FakeEngine:
    """Records calls; predicts a frozen world (no contacts) with a known uncertainty."""

    name = "fake"

    def __init__(self, unc: np.ndarray | None, k: int = 3) -> None:
        self.unc = unc
        self.k = k
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def prior(self, *args: Any) -> str:
        self.calls.append(("prior", args))
        return "belief"

    def update(self, experiments: Any) -> str:
        self.calls.append(("update", (experiments,)))
        return "belief"

    def predict(self, belief: Any, pre_obs: np.ndarray, *rest: Any) -> np.ndarray:
        self.calls.append(("predict", (belief, pre_obs, *rest)))
        n = rest[-1]
        return np.repeat(np.asarray(pre_obs)[None], n, axis=0)

    def property_estimate(self, belief: Any) -> np.ndarray | None:
        return None

    def uncertainty(self, belief: Any) -> np.ndarray | None:
        return self.unc


def test_expected_info_prefers_unidentified_mass() -> None:
    obs0, mask, statics, static_mask = _scene_obs()
    unc = np.zeros((MAX_OBJ, 3))
    unc[1, 0] = PRIOR_STD[0]  # only object 1's mass is unknown
    eng = _FakeEngine(unc)
    ctx = ExperimentContext(
        obs0=obs0, mask=mask, statics=statics, static_mask=static_mask, engine=eng, belief="b"
    )
    cands = np.array([[0.0, 0.0, 800.0], [2.0, 1.0, 800.0], [1.0, 2.0, 100.0], [0.0, 3.0, 500.0]])
    s = ExpectedInfoStrategy(horizon=10)
    assert s.select(cands, ctx, np.random.default_rng(0)) == 2
    sc = s.scores(cands, ctx)
    assert sc[2] == pytest.approx(1.0) and sc[[0, 1, 3]].max() == 0.0
    assert all(c[0] == "predict" for c in eng.calls) and len(eng.calls) == 2 * len(cands)


def test_exercise_counts_bounces_and_sliding() -> None:
    mask = np.array([True, False, False, False, False, False])
    traj = np.zeros((40, MAX_OBJ, OBS_DIM))
    traj[:, 0, 7] = 10.0
    # Free fall for 10 frames, then a hard bounce, then sliding while slowing down.
    g = -900.0 / 60.0
    for t in range(1, 40):
        v = traj[t - 1, 0, 2:4].copy()
        if t < 10:
            v = v + (0.0, g)
        elif t == 10:
            v = np.array([200.0, 150.0])
        else:
            v = np.array([max(0.0, v[0] - 8.0), 0.0])
        traj[t, 0, 2:4] = v
    ex = exercise(traj, mask, pushed=0)
    assert ex[0, 0] == 1.0  # pushed -> mass probed
    assert ex[0, 2] >= 0.5  # a bounce
    assert ex[0, 1] > 0.5  # many sliding frames
    assert np.all(ex[1:] == 0.0)


class _SampleFake(_FakeEngine):
    """K belief samples; sample k moves object `obj` by `shift[k]` px per frame in x if pushed."""

    def __init__(self, latents: np.ndarray, shifts: dict[int, np.ndarray]) -> None:
        super().__init__(None, k=latents.shape[0])
        self.latents = latents
        self.shifts = shifts

    def samples(self, belief: Any) -> np.ndarray:
        return self.latents

    def predict_samples(
        self, belief: Any, pre_obs: np.ndarray, mask: Any, st: Any, sm: Any, action: Any, n: int
    ) -> np.ndarray:
        obj = int(action[0])
        out = np.repeat(np.repeat(np.asarray(pre_obs)[None, None], n, 1), self.k, 0)
        shift = self.shifts.get(obj, np.zeros(self.k))
        out[:, :, obj, 0] += shift[:, None] * np.arange(n)[None]
        return out


def test_generic_disagreement_and_info_gain() -> None:
    obs0, mask, statics, static_mask = _scene_obs()
    k = 4
    lat = np.zeros((k, MAX_OBJ, 1))
    lat[:, 0, 0] = [0.0, 0.0, 1.0, 1.0]  # object 0's latent is uncertain (two hypotheses)
    # Pushing object 0 separates the hypotheses (informative); pushing object 1 gives outcomes
    # that disagree hugely but along a split unrelated to the latent (pure noise); object 2
    # gives identical outcomes.
    shifts = {0: np.array([0.0, 0.0, 3.0, 3.0]), 1: np.array([0.0, 20.0, 0.0, 20.0])}
    eng = _SampleFake(lat, shifts)
    assert isinstance(eng, SampleEngine)
    ctx = ExperimentContext(
        obs0=obs0, mask=mask, statics=statics, static_mask=static_mask, engine=eng, belief="b"
    )
    cands = np.array([[0.0, 0.0, 300.0], [1.0, 0.0, 300.0], [2.0, 0.0, 300.0]])
    dis = DisagreementStrategy(horizon=10)
    ig = InfoGainStrategy(horizon=10, noise_px=2.0)
    d, g = dis.scores(cands, ctx), ig.scores(cands, ctx)
    assert dis.select(cands, ctx, np.random.default_rng(0)) == 1  # chases outcome noise
    assert ig.select(cands, ctx, np.random.default_rng(0)) == 0  # chases the latent
    assert d[2] == 0.0 and g[2] == pytest.approx(0.0, abs=1e-12)
    assert g[1] == pytest.approx(0.0, abs=1e-9)  # noise that does not inform the latent
    with pytest.raises(ValueError):
        dis.select(
            cands, ExperimentContext(obs0, mask, statics, static_mask), np.random.default_rng(0)
        )
