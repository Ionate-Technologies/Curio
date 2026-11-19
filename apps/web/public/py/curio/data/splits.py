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

MULTI_PREFIX = "multi_"

MULTI_SPLITS: dict[str, SplitSpec] = {
    MULTI_PREFIX + name: SplitSpec(MULTI_PREFIX + name, spec.preset)
    for name, spec in SPLITS.items()
}
"""Multi-experiment ("scene-set") splits: one row is one scene with several experiments.

Kept in a separate table rather than added to `SPLITS`, so every existing consumer that iterates
the single-experiment splits (`--split all`, eval tables) is unchanged. Each multi split mirrors
a single split's preset, and its seed namespace is its own name (`multi_train`, ...), so no
multi scene is ever a scene of a single-experiment split: a model trained on `train` has never
seen any `multi_test_*` scene.
"""

assert all(spec.preset in RANGES for spec in SPLITS.values()), "split preset missing in RANGES"


def get_split(name: str) -> SplitSpec:
    """Look up a single-experiment split by name with an error that lists the valid names."""
    if name in MULTI_SPLITS:
        raise ValueError(
            f"{name!r} is a multi-experiment split; load it with "
            "curio.data.multi.load_multi_split, not the single-experiment reader"
        )
    try:
        return SPLITS[name]
    except KeyError:
        raise ValueError(f"unknown split {name!r}; expected one of {sorted(SPLITS)}") from None


def get_multi_split(name: str) -> SplitSpec:
    """Look up a multi-experiment split; a single split name gets a pointer to the right API."""
    if name in SPLITS:
        raise ValueError(
            f"{name!r} is a single-experiment split; load it with "
            f"curio.data.reader.load_split (multi splits are {sorted(MULTI_SPLITS)})"
        )
    try:
        return MULTI_SPLITS[name]
    except KeyError:
        raise ValueError(
            f"unknown multi split {name!r}; expected one of {sorted(MULTI_SPLITS)}"
        ) from None


def scene_seed_for(base_seed: int, split: str, index: int) -> int:
    """Scene seed of experiment `index` in `split`.

    The split name (not the preset) is the namespace, so train/val/test_id draw from independent
    seed streams even though they sample from identical ranges. Multi splits use the same rule
    with their own names, which keeps them disjoint from every single split.
    """
    spec = MULTI_SPLITS[split] if split in MULTI_SPLITS else get_split(split)
    return derive_seed(base_seed, spec.name, index)
