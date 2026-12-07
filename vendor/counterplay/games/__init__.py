"""Game domains: every domain is a :class:`RepeatedGame` with memory-1 states."""

from __future__ import annotations

from .auction import auction_game
from .base import Benchmarks, RepeatedGame
from .calvano import calvano_game, joint_profit_prices, logit_demand, logit_profits, nash_prices
from .cournot import cournot_game
from .matrix import matching_pennies, matrix_game, prisoners_dilemma, random_game

__all__ = [
    "Benchmarks",
    "RepeatedGame",
    "auction_game",
    "calvano_game",
    "cournot_game",
    "joint_profit_prices",
    "logit_demand",
    "logit_profits",
    "make_game",
    "matching_pennies",
    "matrix_game",
    "nash_prices",
    "prisoners_dilemma",
    "random_game",
    "GAME_BUILDERS",
]


def _paper_calvano(**params) -> RepeatedGame:
    """The paper's market built with the paper's numerics (:func:`counterplay.paper.paper_market`)."""
    from ..paper.market import paper_market

    return paper_market(**params)


GAME_BUILDERS = {
    "calvano": calvano_game,
    "paper_calvano": _paper_calvano,
    "cournot": cournot_game,
    "auction": auction_game,
    "prisoners_dilemma": prisoners_dilemma,
    "matching_pennies": matching_pennies,
    "random": random_game,
}


def make_game(spec: dict | str, **overrides) -> RepeatedGame:
    """Build a game from a spec dict (as stored in ``RepeatedGame.spec``) or a name.

    Examples
    --------
    >>> make_game("calvano", m=15).n_states
    225
    >>> g = make_game({"name": "cournot", "m": 9})
    >>> make_game(g.spec).fingerprint() == g.fingerprint()
    True
    """
    if isinstance(spec, str):
        params = {"name": spec}
    else:
        params = dict(spec)
    params.update(overrides)
    name = params.pop("name", None)
    if name not in GAME_BUILDERS:
        raise KeyError(f"unknown game {name!r}; available: {sorted(GAME_BUILDERS)}")
    return GAME_BUILDERS[name](**params)
