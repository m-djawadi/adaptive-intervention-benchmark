"""Logit Bertrand duopoly of Calvano, Calzolari, Denicolò and Pastorello (2020).

Firm ``i`` sells at price ``p_i`` with logit demand

    q_i(p) = exp((a_i − p_i)/μ) / (Σ_j exp((a_j − p_j)/μ) + exp(a0/μ)),

and earns ``π_i = (p_i − c_i) q_i``. Prices lie on ``m`` equally spaced points
spanning ``[p^N − ξ(p^M − p^N), p^M + ξ(p^M − p^N)]``, where ``p^N`` is the
one-shot Nash price and ``p^M`` the joint-profit price.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import brentq

from .base import Benchmarks, RepeatedGame

__all__ = [
    "logit_demand",
    "logit_profits",
    "nash_prices",
    "joint_profit_prices",
    "calvano_game",
]


def logit_demand(prices: np.ndarray, a: np.ndarray, a0: float, mu: float) -> np.ndarray:
    """Logit demand for each firm; ``prices`` has shape ``(..., 2)``."""
    prices = np.asarray(prices, dtype=float)
    z = (np.asarray(a, dtype=float) - prices) / mu
    outside = a0 / mu
    zmax = np.maximum(z.max(axis=-1, keepdims=True), outside)
    e = np.exp(z - zmax)
    denom = e.sum(axis=-1, keepdims=True) + np.exp(outside - zmax)
    return e / denom


def logit_profits(prices: np.ndarray, a, c, a0: float, mu: float) -> np.ndarray:
    """Per-firm profits ``(p_i − c_i) q_i(p)``; ``prices`` has shape ``(..., 2)``."""
    prices = np.asarray(prices, dtype=float)
    return (prices - np.asarray(c, dtype=float)) * logit_demand(prices, a, a0, mu)


def _best_response_price(i: int, p_other: float, a, c, a0: float, mu: float) -> float:
    """Unique solution of firm i's first-order condition 1 − (p_i − c_i)(1 − q_i)/μ = 0."""

    def foc(p_i: float) -> float:
        p = np.empty(2)
        p[i] = p_i
        p[1 - i] = p_other
        q = logit_demand(p, a, a0, mu)[i]
        return 1.0 - (p_i - c[i]) * (1.0 - q) / mu

    lo = float(c[i])
    hi = float(c[i]) + mu
    while foc(hi) > 0:
        hi = float(c[i]) + 2.0 * (hi - float(c[i]))
    return float(brentq(foc, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=500))


def nash_prices(a=(2.0, 2.0), c=(1.0, 1.0), a0: float = 0.0, mu: float = 0.25) -> np.ndarray:
    """One-shot Nash equilibrium prices, by best-response iteration (a contraction here)."""
    a = np.asarray(a, dtype=float)
    c = np.asarray(c, dtype=float)
    p = c + mu
    for _ in range(10_000):
        new = np.array(
            [
                _best_response_price(0, p[1], a, c, a0, mu),
                _best_response_price(1, p[0], a, c, a0, mu),
            ]
        )
        if np.max(np.abs(new - p)) < 1e-15:
            return new
        p = new
    raise RuntimeError("Nash best-response iteration did not converge")  # pragma: no cover


def joint_profit_prices(
    a=(2.0, 2.0), c=(1.0, 1.0), a0: float = 0.0, mu: float = 0.25
) -> np.ndarray:
    """Prices that maximize joint profit.

    With multinomial logit demand the joint-profit optimum has equal markups
    ``M`` solving ``M (1 − Q(M)) = μ``, where ``Q`` is the total inside share.
    """
    a = np.asarray(a, dtype=float)
    c = np.asarray(c, dtype=float)

    def g(markup: float) -> float:
        q = logit_demand(c + markup, a, a0, mu)
        return markup * (1.0 - q.sum()) - mu

    hi = 1.0
    while g(hi) < 0:
        hi *= 2.0
    markup = brentq(g, 0.0, hi, xtol=1e-15, rtol=1e-15, maxiter=500)
    return c + markup


def calvano_game(
    m: int = 15,
    *,
    mu: float = 0.25,
    xi: float = 0.1,
    a: Sequence[float] = (2.0, 2.0),
    c: Sequence[float] = (1.0, 1.0),
    a0: float = 0.0,
    discount: float = 0.95,
    grid: str = "common",
) -> RepeatedGame:
    """Build the Calvano et al. (2020) logit Bertrand duopoly on an ``m``-point grid.

    Parameters
    ----------
    grid:
        ``"common"`` (default) uses one grid for both firms, spanning
        ``[min p^N − ξ(max p^M − min p^N), max p^M + ξ(max p^M − min p^N)]``.
        It reproduces the paper's asymmetric-cost results (closed form
        J = 0.2086 at c2 = 1.05). ``"per_firm"`` gives each firm its own grid;
        both conventions coincide when costs are symmetric.
    """
    if m < 2:
        raise ValueError("m must be at least 2")
    a_arr = np.asarray(a, dtype=float)
    c_arr = np.asarray(c, dtype=float)
    pn = nash_prices(a_arr, c_arr, a0, mu)
    pm = joint_profit_prices(a_arr, c_arr, a0, mu)

    if grid == "per_firm":
        grids = [
            np.linspace(pn[i] - xi * (pm[i] - pn[i]), pm[i] + xi * (pm[i] - pn[i]), m)
            for i in range(2)
        ]
    elif grid == "common":
        lo, hi = float(pn.min()), float(pm.max())
        g = np.linspace(lo - xi * (hi - lo), hi + xi * (hi - lo), m)
        grids = [g, g.copy()]
    else:
        raise ValueError("grid must be 'per_firm' or 'common'")

    p0 = grids[0][:, None] * np.ones((1, m))
    p1 = np.ones((m, 1)) * grids[1][None, :]
    prices = np.stack([p0, p1], axis=-1)  # (m, m, 2)
    prof = logit_profits(prices, a_arr, c_arr, a0, mu)  # (m, m, 2)
    payoffs = np.moveaxis(prof, -1, 0)

    nash_pi = logit_profits(pn, a_arr, c_arr, a0, mu)
    coll_pi = logit_profits(pm, a_arr, c_arr, a0, mu)
    bench = Benchmarks(
        nash_profit=nash_pi,
        collusive_profit=coll_pi,
        nash_action=(float(pn[0]), float(pn[1])),
        collusive_action=(float(pm[0]), float(pm[1])),
        source="continuous",
    )
    spec = {
        "name": "calvano",
        "m": int(m),
        "mu": float(mu),
        "xi": float(xi),
        "a": [float(x) for x in a_arr],
        "c": [float(x) for x in c_arr],
        "a0": float(a0),
        "discount": float(discount),
        "grid": grid,
    }
    return RepeatedGame(
        name="calvano",
        payoffs=payoffs,
        discount=discount,
        benchmarks=bench,
        action_values=(grids[0], grids[1]),
        spec=spec,
    )
