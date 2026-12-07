"""Small helpers: JSON with NumPy types, hashing and configuration files."""

from __future__ import annotations

import hashlib
import json
import sys
from importlib import resources
from pathlib import Path

import numpy as np

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

__all__ = [
    "to_jsonable",
    "dump_json",
    "array_digest",
    "load_config",
    "preset_path",
    "PRESETS",
    "PRESET_ALIASES",
]

PRESETS = ("smoke", "reference", "follower_demo", "t1_roots32", "t2_adaptive", "t2_cournot", "t2_blackbox")
# Accepted alias: the reference zoo's name is counterplay-zoo-v0.1.
PRESET_ALIASES = {"v0_1": "reference"}


def to_jsonable(obj):
    """Convert NumPy scalars and arrays (recursively) to plain Python types."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def dump_json(obj, path: Path | str, *, indent: int = 2) -> None:
    Path(path).write_text(json.dumps(to_jsonable(obj), indent=indent, sort_keys=True) + "\n")


def array_digest(arrays: dict[str, np.ndarray]) -> str:
    """SHA-256 over array names, dtypes, shapes and bytes (independent of file encoding)."""
    h = hashlib.sha256()
    for key in sorted(arrays):
        a = np.ascontiguousarray(arrays[key])
        h.update(key.encode())
        h.update(a.dtype.str.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def preset_path(name: str) -> Path:
    """Path of a configuration shipped with the package (``smoke``, ``reference``, ``follower_demo``, ``t1_roots32``, ``t2_adaptive``)."""
    name = PRESET_ALIASES.get(name, name)
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; available: {PRESETS}")
    return Path(str(resources.files("counterplay") / "configs" / f"{name}.toml"))


def load_config(path_or_preset: str | Path) -> dict:
    """Load a TOML configuration from a path or a preset name."""
    p = Path(path_or_preset)
    if not p.exists():
        p = preset_path(str(path_or_preset))
    with open(p, "rb") as fh:
        return tomllib.load(fh)
