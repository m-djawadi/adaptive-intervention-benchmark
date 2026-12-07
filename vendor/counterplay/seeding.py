"""Deterministic seed trees.

Every random draw in the benchmark is derived from a root seed and a tuple of
names (split, family, rival, budget, draw), so any single number can be
regenerated without replaying anything else.
"""

from __future__ import annotations

import hashlib

import numpy as np

__all__ = ["derive_seed", "derive_rng"]


def _key_to_int(key) -> int:
    if isinstance(key, (int, np.integer)) and int(key) >= 0:
        return int(key)
    digest = hashlib.sha256(str(key).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def derive_seed(root: int, *keys) -> np.random.SeedSequence:
    """A :class:`numpy.random.SeedSequence` determined by ``root`` and ``keys``."""
    return np.random.SeedSequence(entropy=int(root), spawn_key=tuple(_key_to_int(k) for k in keys))


def derive_rng(root: int, *keys) -> np.random.Generator:
    return np.random.default_rng(derive_seed(root, *keys))
