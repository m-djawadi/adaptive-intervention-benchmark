"""Counterplay: an exact-ground-truth benchmark for auditing learning agents.

An exploitability audit of a learning agent answers a question about a
particular *response model* of the agent's counterpart: frozen, executed,
tie-broken, best-responding or still learning. Counterplay computes the exact
answer under each model in finite repeated games, generates agent zoos with
exact labels, and scores auditors that only get black-box access.

Quick start
-----------
>>> import counterplay as cp
>>> game = cp.make_game("calvano", m=15)
>>> round(game.benchmarks.nash_action[0], 4)
1.4729
"""

from __future__ import annotations

from ._version import __version__
from .games import RepeatedGame, make_game
from .oracle import (
    best_response,
    evaluate,
    exact_audit,
    exploitability,
    predict_gain,
    robust_bounds,
    sflat_closed_form,
    tie_range,
)

__all__ = [
    "__version__",
    "RepeatedGame",
    "make_game",
    "best_response",
    "evaluate",
    "exact_audit",
    "exploitability",
    "predict_gain",
    "robust_bounds",
    "sflat_closed_form",
    "tie_range",
]
