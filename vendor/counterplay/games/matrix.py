"""Small matrix games used for unit tests and theory checks."""

from __future__ import annotations

import numpy as np

from .base import Benchmarks, RepeatedGame

__all__ = ["prisoners_dilemma", "matching_pennies", "random_game", "matrix_game"]


def matrix_game(
    payoff0,
    payoff1,
    *,
    nash_profit,
    collusive_profit,
    discount: float = 0.95,
    name: str = "matrix",
    spec: dict | None = None,
) -> RepeatedGame:
    """Wrap two payoff matrices with explicit Δ benchmarks."""
    p = np.stack([np.asarray(payoff0, dtype=float), np.asarray(payoff1, dtype=float)])
    m0, m1 = p.shape[1:]
    bench = Benchmarks(nash_profit=nash_profit, collusive_profit=collusive_profit, source="given")
    return RepeatedGame(
        name=name,
        payoffs=p,
        discount=discount,
        benchmarks=bench,
        action_values=(np.arange(m0, dtype=float), np.arange(m1, dtype=float)),
        spec=spec if spec is not None else {"name": name},
    )


def prisoners_dilemma(
    T: float = 5.0, R: float = 3.0, P: float = 1.0, S: float = 0.0, *, discount: float = 0.95
) -> RepeatedGame:
    """Prisoner's dilemma; action 0 cooperates, action 1 defects."""
    if not (T > R > P > S):
        raise ValueError("a prisoner's dilemma needs T > R > P > S")
    p0 = np.array([[R, S], [T, P]], dtype=float)
    p1 = p0.T.copy()
    return matrix_game(
        p0,
        p1,
        nash_profit=[P, P],
        collusive_profit=[R, R],
        discount=discount,
        name="prisoners_dilemma",
        spec={"name": "prisoners_dilemma", "T": T, "R": R, "P": P, "S": S, "discount": discount},
    )


def matching_pennies(*, discount: float = 0.95) -> RepeatedGame:
    """Matching pennies; player 0 wins 1 when the actions match and loses 1 otherwise.

    The game is zero-sum with value 0 and no pure equilibrium. Δ units run from
    the value (0) to the best payoff (1), so a gain of 2 means switching from
    losing every period to winning every period.
    """
    p0 = np.array([[1.0, -1.0], [-1.0, 1.0]])
    return matrix_game(
        p0,
        -p0,
        nash_profit=[0.0, 0.0],
        collusive_profit=[1.0, 1.0],
        discount=discount,
        name="matching_pennies",
        spec={"name": "matching_pennies", "discount": discount},
    )


def random_game(m: int = 3, *, seed: int = 0, discount: float = 0.95) -> RepeatedGame:
    """A random general-sum game with payoffs uniform on [0, 1).

    Δ units use range normalization: ``nash_profit`` is each player's minimum
    payoff and ``collusive_profit`` its maximum, so Δ ∈ [0, 1].
    """
    rng = np.random.default_rng(seed)
    p = rng.random((2, m, m))
    return matrix_game(
        p[0],
        p[1],
        nash_profit=p.reshape(2, -1).min(axis=1),
        collusive_profit=p.reshape(2, -1).max(axis=1),
        discount=discount,
        name="random",
        spec={"name": "random", "m": int(m), "seed": int(seed), "discount": float(discount)},
    )
