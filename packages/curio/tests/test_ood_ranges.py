"""Each preset samples inside its ranges; OOD presets shift exactly one axis."""

from __future__ import annotations

import math

import pytest

from curio.env import RANGES, generate_scene
from curio.env.generator import point_segment_distance, ramp_angle_deg
from curio.env.scene import RAMP, STATIC_RADIUS

N_SEEDS = 200
AXES = ("mass", "friction", "elasticity", "n_objects")
SHIFTED = {
    "train": None,
    "ood_mass": "mass",
    "ood_friction": "friction",
    "ood_elasticity": "elasticity",
    "ood_objects": "n_objects",
}


def _within(v: float, r: tuple[float, float]) -> bool:
    return r[0] <= v <= r[1]


def test_presets_shift_one_axis() -> None:
    train = RANGES["train"]
    for name, axis in SHIFTED.items():
        for field in (
            "mass",
            "friction",
            "elasticity",
            "n_objects",
            "size",
            "n_ramps",
            "ramp_angle_deg",
        ):
            same = getattr(RANGES[name], field) == getattr(train, field)
            assert same == (field != axis), (name, field)


@pytest.mark.parametrize("preset", sorted(SHIFTED))
def test_samples_within_ranges(preset: str) -> None:
    ranges, train = RANGES[preset], RANGES["train"]
    for seed in range(N_SEEDS):
        scene = generate_scene(seed, ranges)
        assert _within(scene.n_objects, ranges.n_objects)
        if SHIFTED[preset] != "n_objects":
            assert _within(scene.n_objects, train.n_objects)
        for o in scene.objects:
            for axis in ("mass", "friction", "elasticity"):
                v = getattr(o, axis)
                assert _within(v, getattr(ranges, axis))
                if SHIFTED[preset] != axis:
                    assert _within(v, getattr(train, axis))
            assert _within(o.size, ranges.size)
        ramps = [s for s in scene.statics if s.kind == RAMP]
        assert _within(len(ramps), ranges.n_ramps)
        for r in ramps:
            assert 10.0 - 1e-9 <= ramp_angle_deg(r) <= 35.0 + 1e-9


@pytest.mark.parametrize("preset", sorted(SHIFTED))
def test_no_initial_overlap(preset: str) -> None:
    for seed in range(N_SEEDS):
        scene = generate_scene(seed, RANGES[preset])
        objs = scene.objects
        for i, a in enumerate(objs):
            for s in scene.statics:
                d = point_segment_distance(a.x, a.y, s)
                assert d > a.bounding_radius + STATIC_RADIUS, (seed, i, s)
            for b in objs[i + 1 :]:
                d = math.hypot(a.x - b.x, a.y - b.y)
                assert d > a.bounding_radius + b.bounding_radius, (seed, i)


def test_ranges_match_the_written_spec() -> None:
    """Pin the published numbers as literals, so code and YAML cannot drift together unnoticed."""
    spec = {
        "train": ((0.5, 2.0), (0.1, 0.6), (0.1, 0.7), (2, 4)),
        "ood_mass": ((3.0, 5.0), (0.1, 0.6), (0.1, 0.7), (2, 4)),
        "ood_friction": ((0.5, 2.0), (0.8, 1.0), (0.1, 0.7), (2, 4)),
        "ood_elasticity": ((0.5, 2.0), (0.1, 0.6), (0.8, 0.95), (2, 4)),
        "ood_objects": ((0.5, 2.0), (0.1, 0.6), (0.1, 0.7), (5, 6)),
    }
    assert set(RANGES) == set(spec)
    for name, (mass, friction, elasticity, n_objects) in spec.items():
        r = RANGES[name]
        assert (r.mass, r.friction, r.elasticity, r.n_objects) == (
            mass,
            friction,
            elasticity,
            n_objects,
        )
        assert r.ramp_angle_deg == (10.0, 35.0)
        assert r.n_ramps == (0, 2)
