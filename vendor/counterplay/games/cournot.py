"""Cournot quantity duopoly with linear inverse demand ``P(Q) = max(0, A − B·Q)``.

Firms choose quantities on an ``m``-point grid spanning
``[q^M − ξ(q^N − q^M), q^N + ξ(q^N − q^M)]``, where ``q^N`` is the Cournot–Nash
quantity and ``q^M`` the per-firm quantity of the symmetric joint-profit
optimum. The collusive outcome uses *less* output, so the grid is the mirror
image of the pricing grid.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .base import Benchmarks, RepeatedGame

__all__ = ["cournot_game", "cournot_nash_quantities", "cournot_collusive_quantity"]


def cournot_nash_quantities(A: float, B: float, c: Sequence[float]) -> np.ndarray:
    """Interior Cournot–Nash quantities ``q_i = (A − 2c_i + c_j) / (3B)``."""
    c0, c1 = (float(x) for x in c)
    q = np.array([(A - 2 * c0 + c1) / (3 * B), (A - 2 * c1 + c0) / (3 * B)])
    if np.any(q <= 0):
        raise ValueError(
            "parameters give a corner Cournot equilibrium; choose A larger relative to costs"
        )
    return q


def cournot_collusive_quantity(A: float, B: float, c: Sequence[float]) -> float:
    """Per-firm quantity maximizing joint profit subject to equal quantities."""
    c0, c1 = (float(x) for x in c)
    return (2 * A - c0 - c1) / (8 * B)


def _profits(q0, q1, A: float, B: float, c: Sequence[float]) -> np.ndarray:
    price = np.maximum(0.0, A - B * (q0 + q1))
    return np.stack([(price - c[0]) * q0, (price - c[1]) * q1])


def cournot_game(
    m: int = 15,
    *,
    A: float = 2.0,
    B: float = 1.0,
    c: Sequence[float] = (1.0, 1.0),
    xi: float = 0.1,
    discount: float = 0.95,
) -> RepeatedGame:
    """Build a Cournot duopoly on an ``m``-point quantity grid."""
    if m < 2:
        raise ValueError("m must be at least 2")
    c_arr = np.asarray(c, dtype=float)
    qn = cournot_nash_quantities(A, B, c_arr)
    qm = cournot_collusive_quantity(A, B, c_arr)
    hi_n = float(qn.max())
    span = hi_n - qm
    grid = np.linspace(qm - xi * span, hi_n + xi * span, m)
    if grid[0] < 0:
        raise ValueError("grid reaches negative quantities; lower xi")

    q0 = grid[:, None] * np.ones((1, m))
    q1 = np.ones((m, 1)) * grid[None, :]
    payoffs = _profits(q0, q1, A, B, c_arr)

    nash_pi = _profits(qn[0], qn[1], A, B, c_arr)
    coll_pi = _profits(qm, qm, A, B, c_arr)
    bench = Benchmarks(
        nash_profit=nash_pi,
        collusive_profit=coll_pi,
        nash_action=(float(qn[0]), float(qn[1])),
        collusive_action=(float(qm), float(qm)),
        source="continuous",
    )
    spec = {
        "name": "cournot",
        "m": int(m),
        "A": float(A),
        "B": float(B),
        "c": [float(x) for x in c_arr],
        "xi": float(xi),
        "discount": float(discount),
    }
    return RepeatedGame(
        name="cournot",
        payoffs=payoffs,
        discount=discount,
        benchmarks=bench,
        action_values=(grid, grid.copy()),
        spec=spec,
    )
