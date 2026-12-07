"""Agent zoos: rival families with exact labels, stored with content digests."""

from __future__ import annotations

from .build import build_zoo
from .families import calibrate_epsilon, grid_nash_actions, grim_trigger, polish_pair, softmax_rival
from .labels import follower_labels, label_pair
from .storage import ZOO_FORMAT, Zoo, ZooEntry, ZooIntegrityError, load_zoo

__all__ = [
    "ZOO_FORMAT",
    "Zoo",
    "ZooEntry",
    "ZooIntegrityError",
    "build_zoo",
    "calibrate_epsilon",
    "follower_labels",
    "grid_nash_actions",
    "grim_trigger",
    "label_pair",
    "load_zoo",
    "polish_pair",
    "softmax_rival",
]
