"""Array shapes, padding and masks; objects never leave the closed world box."""

from __future__ import annotations

import numpy as np
import pytest

from curio.env import (
    MAX_OBJ,
    MAX_STATIC,
    OBS_DIM,
    RANGES,
    SceneRanges,
    T,
    generate_scene,
    sample_action,
    scene_statics_array,
    simulate,
)
from curio.env.scene import RAMP, WORLD_H, WORLD_W
from curio.utils.seeding import action_rng

N_BOUNDARY = 4  # floor, two walls, ceiling


@pytest.mark.parametrize("n", [2, 6])
def test_shapes_and_masks(n: int) -> None:
    ranges = SceneRanges(n_objects=(n, n))
    for seed in range(5):
        scene = generate_scene(seed, ranges)
        tr = simulate(scene, sample_action(action_rng(seed), n))
        assert tr.obs.shape == (T, MAX_OBJ, OBS_DIM) == (100, 6, 8)
        assert tr.obs.dtype == np.float64
        assert tr.mask.shape == (MAX_OBJ,) and tr.mask.dtype == bool
        assert tr.mask.sum() == n and tr.mask[:n].all()
        assert (tr.obs[:, n:] == 0).all()
        assert (tr.hidden[n:] == 0).all() and (tr.hidden[:n] > 0).all()
        assert tr.contacts.shape == (T, MAX_OBJ) and tr.contacts.dtype == bool
        assert not tr.contacts[:, n:].any()
        assert tr.statics.shape == (MAX_STATIC, 5)
        n_ramps = sum(s.kind == RAMP for s in scene.statics)
        assert tr.static_mask.sum() == N_BOUNDARY + n_ramps
        assert (tr.statics[~tr.static_mask] == 0).all()
        assert tr.action.shape == (3,)
        statics, smask = scene_statics_array(scene)
        assert np.array_equal(statics, tr.statics) and np.array_equal(smask, tr.static_mask)


def test_finite_and_inside_world() -> None:
    tol = 1.0
    for preset in ("train", "ood_elasticity", "ood_objects"):
        for seed in range(10):
            scene = generate_scene(1000 + seed, RANGES[preset])
            tr = simulate(scene, sample_action(action_rng(1000 + seed), scene.n_objects))
            assert np.isfinite(tr.obs).all()
            xy = tr.obs[:, tr.mask, :2]
            assert (xy[..., 0] >= -tol).all() and (xy[..., 0] <= WORLD_W + tol).all(), seed
            assert (xy[..., 1] >= -tol).all() and (xy[..., 1] <= WORLD_H + tol).all(), seed
