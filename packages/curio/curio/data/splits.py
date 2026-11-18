"""Dataset splits: which scene-range preset each split uses and how its scene seeds are drawn.

There is one OOD test split per shifted axis (mass, friction, elasticity, object count) so a
drop in accuracy can be attributed to a single cause. `train`, `val` and `test_id` share the
"train" preset; they are kept disjoint by using the split *name* as the seed namespace.
"""

from __future__ import annotations

from dataclasses import dataclass

from curio.env.generator import RANGES
from curio.utils.seeding import derive_seed


@dataclass(frozen=True)
class SplitSpec:
    """A named split and the `RANGES` preset its scenes are sampled from."""

    name: str
    preset: str


SPLITS: dict[str, SplitSpec] = {
    spec.name: spec
    for spec in (
        SplitSpec("train", "train"),
        SplitSpec("val", "train"),
        SplitSpec("test_id", "train"),
        SplitSpec("test_ood_mass", "ood_mass"),
        SplitSpec("test_ood_friction", "ood_friction"),
        SplitSpec("test_ood_elasticity", "ood_elasticity"),
        SplitSpec("test_ood_objects", "ood_objects"),
    )
}

assert all(spec.preset in RANGES for spec in SPLITS.values()), "split preset missing in RANGES"


def get_split(name: str) -> SplitSpec:
    """Look up a split by name with an error that lists the valid names."""
    try:
        return SPLITS[name]
    except KeyError:
        raise ValueError(f"unknown split {name!r}; expected one of {sorted(SPLITS)}") from None


def scene_seed_for(base_seed: int, split: str, index: int) -> int:
    """Scene seed of experiment `index` in `split`.

    The split name (not the preset) is the namespace, so train/val/test_id draw from independent
    seed streams even though they sample from identical ranges.
    """
    return derive_seed(base_seed, get_split(split).name, index)
