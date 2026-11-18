"""Stable seed derivation.

Every dataset split draws scene seeds from its own namespaced stream, so no scene can leak
between train and test. Derivation uses `zlib.crc32` and `np.random.SeedSequence`, both of
which are stable across processes and platforms, unlike Python's salted `hash()`.
"""

from __future__ import annotations

import random
import zlib

import numpy as np

_ACTION_SPAWN_KEY: tuple[int, ...] = (1,)
"""`default_rng(seed)` uses an empty spawn key; a non-empty key gives an independent stream."""


def derive_seed(base_seed: int, namespace: str, index: int) -> int:
    """Deterministic non-negative int64 seed for item `index` of `namespace` under `base_seed`."""
    if base_seed < 0 or index < 0:
        raise ValueError("base_seed and index must be non-negative")
    ns = zlib.crc32(namespace.encode("utf-8"))
    state = np.random.SeedSequence([base_seed, ns, index]).generate_state(1, dtype=np.uint64)
    return int(state[0] >> np.uint64(1))  # drop one bit so the value fits in int64


def action_rng(scene_seed: int) -> np.random.Generator:
    """Generator for a scene's default action, independent of the scene-generation stream.

    Using the same seed with a different spawn key means the default action is reproducible
    from the scene seed alone, yet uncorrelated with the scene's own random draws.
    """
    return np.random.default_rng(np.random.SeedSequence(scene_seed, spawn_key=_ACTION_SPAWN_KEY))


def seed_everything(seed: int) -> None:
    """Seed Python `random`, NumPy's legacy global RNG and torch (for model training code).

    The environment itself never uses these global generators; this is for training loops.
    torch is imported lazily so the physics environment does not pay its import cost.
    """
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
