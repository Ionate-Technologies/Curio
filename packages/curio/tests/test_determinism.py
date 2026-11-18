"""Same scene + action must give bit-identical trajectories, in-process and across processes."""

from __future__ import annotations

import hashlib
import subprocess
import sys

import numpy as np
import pytest

from curio.env import RANGES, Trajectory, generate_scene, sample_action, simulate
from curio.utils.seeding import action_rng, derive_seed

SEEDS = (0, 1, 7, 123, 99_991)


def _run(seed: int, preset: str) -> Trajectory:
    scene = generate_scene(seed, RANGES[preset])
    return simulate(scene, sample_action(action_rng(seed), scene.n_objects))


@pytest.mark.parametrize("preset", sorted(RANGES))
def test_same_seed_bit_identical(preset: str) -> None:
    for seed in SEEDS:
        a, b = _run(seed, preset), _run(seed, preset)
        for field in ("obs", "contacts", "hidden", "statics", "static_mask", "mask", "action"):
            assert np.array_equal(getattr(a, field), getattr(b, field)), (preset, seed, field)


def test_scene_generation_deterministic() -> None:
    for seed in SEEDS:
        assert generate_scene(seed) == generate_scene(seed)


def test_different_seeds_differ() -> None:
    trajs = [_run(seed, "train") for seed in SEEDS]
    for i in range(len(trajs)):
        for j in range(i + 1, len(trajs)):
            assert not np.array_equal(trajs[i].obs, trajs[j].obs)
            assert not np.array_equal(trajs[i].hidden, trajs[j].hidden)


_CHILD = """
import hashlib
from curio.env import RANGES, generate_scene, sample_action, simulate
from curio.utils.seeding import action_rng
out = []
for seed in {seeds!r}:
    scene = generate_scene(seed, RANGES["train"])
    tr = simulate(scene, sample_action(action_rng(seed), scene.n_objects))
    h = hashlib.sha256(tr.obs.tobytes() + tr.contacts.tobytes() + tr.hidden.tobytes())
    out.append(h.hexdigest())
print(",".join(out))
"""


def test_cross_process_bit_identity() -> None:
    seeds = (3, 42)
    expected = []
    for seed in seeds:
        tr = _run(seed, "train")
        h = hashlib.sha256(tr.obs.tobytes() + tr.contacts.tobytes() + tr.hidden.tobytes())
        expected.append(h.hexdigest())
    for _ in range(2):
        res = subprocess.run(
            [sys.executable, "-c", _CHILD.format(seeds=seeds)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.stdout.strip().split(",") == expected


def test_derive_seed_stable() -> None:
    # Hard-coded: any change here silently reshuffles every dataset split.
    assert derive_seed(0, "train", 0) == 2299842216974535321
    assert derive_seed(1234, "test", 7) == 6819305904547509023


def test_derive_seed_range_and_disjoint_namespaces() -> None:
    n = 10_000
    streams = {ns: {derive_seed(0, ns, i) for i in range(n)} for ns in ("train", "val", "test")}
    for ns, seeds in streams.items():
        assert len(seeds) == n, ns
        assert all(0 <= s < 2**63 for s in seeds)
    assert not streams["train"] & streams["val"]
    assert not streams["train"] & streams["test"]
    assert not streams["val"] & streams["test"]


def test_action_rng_independent_of_scene_stream() -> None:
    a = action_rng(5).random(4)
    b = np.random.default_rng(5).random(4)
    assert not np.array_equal(a, b)
    assert np.array_equal(a, action_rng(5).random(4))
