"""Exact audits for deterministic policies on the ``m^(2k)`` states of a :class:`MemoryMarket`.

Every function here follows :mod:`counterplay.paper.core` (``br_stochastic``,
``policy_value``, ``limit_cycle``, ``cycle_gain``) with a deterministic rival, and does the
same arithmetic in the same order. At ``k = 1`` the results are therefore the paper's to the
last bit, which ``tests/test_memory.py`` checks. Transitions are deterministic, so a best
response is a value iteration over ``S × m`` gathered entries: about a second at ``k = 2``
and 15 prices (50,625 states).
"""

from __future__ import annotations

import numpy as np

from .market import MemoryMarket

__all__ = [
    "transition_arrays",
    "best_response",
    "policy_value",
    "deviation_gain",
    "limit_cycle",
    "cycle_gain",
    "cycle_outcome",
    "equilibrium_check",
]


def transition_arrays(mm: MemoryMarket, focal: int, g_rival) -> tuple[np.ndarray, np.ndarray]:
    """``(R, NS)``: focal firm's stage payoff and next state for each state and own price.

    ``focal`` is 0 for firm 1 and 1 for firm 2; the rival plays ``g_rival[s]``.
    """
    g_rival = np.asarray(g_rival, dtype=np.int64)
    m, P = mm.m, mm.P
    own = np.arange(m, dtype=np.int64)[None, :]
    r = g_rival[:, None]
    base = mm.base[:, None]
    if focal == 0:
        R = mm.PI1[own, r]  # PI1[a, b_s]
        NS = (own * m + r) * P + base
    elif focal == 1:
        R = mm.PI2[r, own]  # PI2[a1_s, b]
        NS = (r * m + own) * P + base
    else:
        raise ValueError("focal must be 0 or 1")
    return np.ascontiguousarray(R), np.ascontiguousarray(NS)


def best_response(
    mm: MemoryMarket, focal: int, g_rival, tol: float = 1e-11, max_iter: int = 100_000
):
    """Exact best response to a deterministic rival: ``(policy, Q, V, iterations)``.

    Value iteration from zero until the sup-norm change is below ``tol``, then one more
    Q evaluation; ties go to the lowest price, as in the paper's ``br_stochastic``.
    """
    R, NS = transition_arrays(mm, focal, g_rival)
    d = mm.delta
    V = np.zeros(mm.S)
    it = 0
    for it in range(max_iter):  # noqa: B007
        Q = R + d * V[NS]
        Vn = Q.max(1)
        if np.abs(Vn - V).max() < tol:
            V = Vn
            break
        V = Vn
    Q = R + d * V[NS]
    return Q.argmax(1).astype(np.int64), Q, V, it + 1


def policy_value(
    mm: MemoryMarket, focal: int, g_own, g_rival, tol: float = 1e-11, max_iter: int = 100_000
):
    """Value of a deterministic own policy against a deterministic rival (paper's ``policy_value``)."""
    R, NS = transition_arrays(mm, focal, g_rival)
    g_own = np.asarray(g_own, dtype=np.int64)
    rows = np.arange(mm.S)
    r_own = R[rows, g_own]
    ns_own = NS[rows, g_own]
    d = mm.delta
    V = np.zeros(mm.S)
    for _ in range(max_iter):
        Vn = r_own + d * V[ns_own]
        if np.abs(Vn - V).max() < tol:
            return Vn
        V = Vn
    return V


def deviation_gain(mm: MemoryMarket, focal: int, g_own, g_rival) -> np.ndarray:
    """Per-state gain from the focal firm's best deviation, in Δ units per period (η)."""
    _, _, Vs, _ = best_response(mm, focal, g_rival)
    Vo = policy_value(mm, focal, g_own, g_rival)
    gap = mm.game.benchmarks.gap[focal]
    return (Vs - Vo) * (1 - mm.delta) / gap


def limit_cycle(mm: MemoryMarket, g1, g2, s0: int) -> list[int]:
    """Deterministic play of ``(g1, g2)`` from ``s0`` until a state repeats; the cycle's states."""
    m, P, m2 = mm.m, mm.P, mm.m2
    seen: dict[int, int] = {}
    path: list[int] = []
    s = int(s0)
    while s not in seen:
        seen[s] = len(path)
        path.append(s)
        s = (int(g1[s]) * m + int(g2[s])) * P + s // m2
    return path[seen[s] :]


def cycle_gain(mm: MemoryMarket, g1, g2, s: int) -> tuple[float, float, np.ndarray]:
    """Both firms' profit gain (Δ units) on the cycle entered from ``s`` (paper's ``cycle_gain``)."""
    cyc = limit_cycle(mm, g1, g2, int(s))
    a1 = np.array([g1[x] for x in cyc])
    a2 = np.array([g2[x] for x in cyc])
    pi1, pi2 = mm.PI1[a1, a2].mean(), mm.PI2[a1, a2].mean()
    b = mm.game.benchmarks
    d1 = (pi1 - b.nash_profit[0]) / (b.collusive_profit[0] - b.nash_profit[0])
    d2 = (pi2 - b.nash_profit[1]) / (b.collusive_profit[1] - b.nash_profit[1])
    return float(d1), float(d2), np.array(cyc, np.int64)


def cycle_outcome(mm: MemoryMarket, g1, g2, s: int) -> dict:
    """Market outcome on the cycle entered from ``s``: prices, profit gains, consumer surplus."""
    d1, d2, cyc = cycle_gain(mm, g1, g2, s)
    a1 = np.asarray(g1)[cyc]
    a2 = np.asarray(g2)[cyc]
    p = mm.prices
    cs = float(mm.consumer_surplus[a1, a2].mean())
    return dict(
        delta1=d1,
        delta2=d2,
        delta_mean=0.5 * (d1 + d2),
        price1=float(p[a1].mean()),
        price2=float(p[a2].mean()),
        price_mean=float(0.5 * (p[a1].mean() + p[a2].mean())),
        cs_index=mm.cs_index(cs),
        cycle_length=int(len(cyc)),
    )


def equilibrium_check(mm: MemoryMarket, g1, g2, s: int, tol: float = 1e-6) -> dict:
    """Is the pair a Nash equilibrium on its path, and on every state (subgame perfect)?

    Uses each firm's exact gain from its best deviation (η, Δ units per period); a firm is at
    a best response where η ≤ ``tol``, the paper's threshold for "the rival is at its best
    response".
    """
    _, _, cyc = cycle_gain(mm, g1, g2, s)
    eta1 = deviation_gain(mm, 0, g1, g2)
    eta2 = deviation_gain(mm, 1, g2, g1)
    on1, on2 = float(eta1[cyc].max()), float(eta2[cyc].max())
    return dict(
        eta1_path=on1,
        eta2_path=on2,
        eta1_max=float(eta1.max()),
        eta2_max=float(eta2.max()),
        nash_on_path=bool(max(on1, on2) <= tol),
        subgame_perfect=bool(max(eta1.max(), eta2.max()) <= tol),
        share_states_br1=float(np.mean(eta1 <= tol)),
        share_states_br2=float(np.mean(eta2 <= tol)),
    )
