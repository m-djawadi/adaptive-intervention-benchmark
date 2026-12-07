"""On-disk format of an agent zoo: a JSON manifest plus one NPZ file per entry.

Layout::

    <zoo>/manifest.json      format, version, config, game spec and fingerprint, entries
    <zoo>/game.npz           the game's payoffs and profit benchmarks, as built
    <zoo>/arrays/<id>.npz    audited policy, rival policy, per-state labels

Every entry records a SHA-256 digest of its arrays (names, dtypes, shapes and
bytes), and loading verifies it, so a modified or corrupted zoo fails loudly.

A zoo carries its game's payoffs. Rebuilding the payoffs from the spec on another
machine gives the same numbers only to the last bit or so (NumPy's vectorized ``exp``
differs between CPUs), so a zoo built on Linux would otherwise fail its fingerprint
check on a Mac. Loading uses the stored payoffs and checks that the spec rebuilds
them to within 10⁻⁹.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from .._version import __version__
from ..games import RepeatedGame, make_game
from ..utils import array_digest, dump_json, to_jsonable

__all__ = [
    "ZOO_FORMAT",
    "ZooEntry",
    "Zoo",
    "ZooIntegrityError",
    "save_entry_arrays",
    "write_manifest",
    "load_zoo",
]

ZOO_FORMAT = "counterplay-zoo/2"
_READABLE_FORMATS = ("counterplay-zoo/1", ZOO_FORMAT)
_SPEC_TOLERANCE = 1e-9


class ZooIntegrityError(RuntimeError):
    """Raised when a zoo's files do not match its manifest."""


@dataclass(frozen=True)
class ZooEntry:
    id: str
    family: str
    split: str
    labels: dict
    digest: str
    meta: dict = field(default_factory=dict)


def save_entry_arrays(root: Path, entry_id: str, arrays: dict[str, np.ndarray]) -> str:
    """Write ``arrays/<entry_id>.npz`` and return its content digest."""
    d = Path(root) / "arrays"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{entry_id}.npz", **arrays)
    return array_digest(arrays)


def _game_arrays(game: RepeatedGame) -> dict[str, np.ndarray]:
    return {
        "payoffs": np.asarray(game.payoffs),
        "discount": np.float64(game.discount),
        "nash_profit": np.asarray(game.benchmarks.nash_profit, dtype=float),
        "collusive_profit": np.asarray(game.benchmarks.collusive_profit, dtype=float),
    }


def write_manifest(
    root: Path, *, name: str, config: dict, game: RepeatedGame, entries: list[ZooEntry]
) -> dict:
    garrays = _game_arrays(game)
    np.savez_compressed(Path(root) / "game.npz", **garrays)
    manifest = {
        "format": ZOO_FORMAT,
        "name": name,
        "package_version": __version__,
        "config": to_jsonable(config),
        "game": {
            "spec": game.spec,
            "fingerprint": game.fingerprint(),
            "arrays_digest": array_digest(garrays),
        },
        "entries": [
            {
                "id": e.id,
                "family": e.family,
                "split": e.split,
                "labels": e.labels,
                "digest": e.digest,
                "meta": e.meta,
            }
            for e in entries
        ],
    }
    dump_json(manifest, Path(root) / "manifest.json")
    return manifest


class Zoo:
    """A loaded zoo. Arrays are read lazily and verified on first access."""

    def __init__(self, root: Path, manifest: dict, *, verify: bool = True):
        self.root = Path(root)
        self.manifest = manifest
        self.verify = verify
        if manifest.get("format") not in _READABLE_FORMATS:
            raise ZooIntegrityError(f"unsupported zoo format {manifest.get('format')!r}")
        self.entries = [
            ZooEntry(
                id=e["id"],
                family=e["family"],
                split=e["split"],
                labels=e["labels"],
                digest=e["digest"],
                meta=e.get("meta", {}),
            )
            for e in manifest["entries"]
        ]
        self._by_id = {e.id: e for e in self.entries}
        _ = self.game  # load and check the game now, so a mismatched zoo fails on open

    @cached_property
    def game(self) -> RepeatedGame:
        """The zoo's game, with the payoffs stored at build time.

        Zoos written before format 2 store no payoffs; their game is rebuilt from the
        spec and must match the fingerprint bit for bit, which holds only on a machine
        whose floating point matches the builder's.
        """
        rebuilt = make_game(self.manifest["game"]["spec"])
        path = self.root / "game.npz"
        if not path.exists():
            if rebuilt.fingerprint() != self.manifest["game"]["fingerprint"]:
                raise ZooIntegrityError(
                    "rebuilt game does not match the manifest fingerprint; this zoo predates "
                    "stored payoffs, so rebuild it on this machine"
                )
            return rebuilt
        with np.load(path) as data:
            stored = {k: data[k] for k in data.files}
        if self.verify and array_digest(stored) != self.manifest["game"].get("arrays_digest"):
            raise ZooIntegrityError("game.npz does not match its digest in the manifest")
        scale = max(1.0, float(np.abs(stored["payoffs"]).max()))
        if rebuilt.payoffs.shape != stored["payoffs"].shape or (
            float(np.abs(rebuilt.payoffs - stored["payoffs"]).max()) > _SPEC_TOLERANCE * scale
        ):
            raise ZooIntegrityError("the game spec does not rebuild the stored payoffs")
        game = replace(
            rebuilt,
            payoffs=stored["payoffs"],
            discount=float(stored["discount"]),
            benchmarks=replace(
                rebuilt.benchmarks,
                nash_profit=stored["nash_profit"],
                collusive_profit=stored["collusive_profit"],
            ),
        )
        if game.fingerprint() != self.manifest["game"]["fingerprint"]:
            raise ZooIntegrityError("stored game does not match the manifest fingerprint")
        return game

    @property
    def name(self) -> str:
        return self.manifest["name"]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, entry_id: str) -> ZooEntry:
        return self._by_id[entry_id]

    def select(self, *, splits=None, families=None) -> list[ZooEntry]:
        out = self.entries
        if splits is not None:
            splits = {splits} if isinstance(splits, str) else set(splits)
            out = [e for e in out if e.split in splits]
        if families is not None:
            families = {families} if isinstance(families, str) else set(families)
            out = [e for e in out if e.family in families]
        return out

    def arrays(self, entry_id: str) -> dict[str, np.ndarray]:
        path = self.root / "arrays" / f"{entry_id}.npz"
        with np.load(path) as data:
            arrays = {k: data[k] for k in data.files}
        if self.verify:
            got = array_digest(arrays)
            if got != self._by_id[entry_id].digest:
                raise ZooIntegrityError(f"digest mismatch for entry {entry_id!r}")
        return arrays

    def verify_all(self) -> int:
        """Check the game and every entry's digest; returns the number of entries verified."""
        _ = self.game
        for e in self.entries:
            self.arrays(e.id)
        return len(self.entries)

    def summary(self) -> dict:
        fams: dict[str, dict] = {}
        for e in self.entries:
            f = fams.setdefault(e.family, {"n": 0, "splits": {}, "eta_exec": []})
            f["n"] += 1
            f["splits"][e.split] = f["splits"].get(e.split, 0) + 1
            f["eta_exec"].append(e.labels["eta_exec"])
        for f in fams.values():
            v = np.asarray(f.pop("eta_exec"))
            f["eta_exec_mean"] = float(v.mean())
            f["eta_exec_min"] = float(v.min())
            f["eta_exec_max"] = float(v.max())
        return {
            "name": self.name,
            "n_entries": len(self),
            "game": self.manifest["game"]["spec"],
            "families": fams,
        }


def load_zoo(root: Path | str, *, verify: bool = True) -> Zoo:
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    return Zoo(root, manifest, verify=verify)
