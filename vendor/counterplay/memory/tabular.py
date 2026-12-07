"""Tabular Q-learning (the paper's learner) with k periods of memory, and its follower audit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paper.claim1 import ARMS
from ..paper.core import greedy
from ..paper.market import PAPER_DEFAULTS
from ._tabular import get_memory_kernel
from .audit import audit_rows
from .market import MemoryMarket

__all__ = ["TabularSession", "initial_q_k", "train_tabular", "tabular_rows", "BETA_SAME_PER_CELL"]


def BETA_SAME_PER_CELL(mm: MemoryMarket, beta1: float = PAPER_DEFAULTS["beta"]) -> float:  # noqa: N802
    """β that gives each state-price cell the paper's expected number of random visits.

    Calvano et al. calibrate exploration by ν, the expected number of times purely random
    exploration visits each cell, which scales as ``1 / (β · S)``. Keeping ν at its k = 1 value
    divides β by ``m^(2(k-1))``.
    """
    return float(beta1 / mm.P)


def initial_q_k(mm: MemoryMarket) -> tuple[np.ndarray, np.ndarray]:
    """The paper's initial Q: discounted payoff against a uniformly random rival, every state."""
    PI1, PI2, d = mm.PI1, mm.PI2, mm.delta
    Q1 = np.tile(PI1.mean(axis=1) / (1 - d), (mm.S, 1))
    Q2 = np.tile(PI2.mean(axis=0) / (1 - d), (mm.S, 1))
    return np.ascontiguousarray(Q1), np.ascontiguousarray(Q2)


@dataclass
class TabularSession:
    mm: MemoryMarket
    seed: int
    beta: float
    q: tuple[np.ndarray, np.ndarray]
    q_initial: tuple[np.ndarray, np.ndarray]
    greedy: tuple[np.ndarray, np.ndarray]
    state: int
    periods: int
    converged: bool


def train_tabular(
    mm: MemoryMarket,
    seed: int,
    *,
    beta: float = PAPER_DEFAULTS["beta"],
    alpha: float = PAPER_DEFAULTS["alpha"],
    conv_periods: int = PAPER_DEFAULTS["conv_periods"],
    max_periods: int = 50_000_000,
    use_numba: bool | None = None,
) -> TabularSession:
    """Train both firms with the paper's loop; at ``k = 1`` this is ``paper.train_session``."""
    Q1, Q2 = initial_q_k(mm)
    q0 = (Q1.copy(), Q2.copy())
    kernel = get_memory_kernel("run_session_k", use_numba=use_numba)
    s, t, conv = kernel(
        int(seed), float(alpha), float(beta), mm.delta, mm.PI1, mm.PI2, Q1, Q2, mm.m, mm.P, mm.S,
        int(conv_periods), int(max_periods),
    )  # fmt: skip
    return TabularSession(
        mm=mm,
        seed=int(seed),
        beta=float(beta),
        q=(Q1, Q2),
        q_initial=q0,
        greedy=(greedy(Q1), greedy(Q2)),
        state=int(s),
        periods=int(t),
        converged=bool(conv),
    )


def tabular_rows(
    mm: MemoryMarket,
    seed: int,
    arms=("warm-exp-0", "warm-exp-0.1"),
    *,
    beta: float = PAPER_DEFAULTS["beta"],
    T: int = 2_000_000,
    tail: int | None = None,
    max_periods: int = 50_000_000,
    live_beta: float = PAPER_DEFAULTS["beta"],
    use_numba: bool | None = None,
    session: TabularSession | None = None,
) -> list[dict]:
    """Train a session and run the paper's follower audit on it; one row per rule.

    The live rules are the paper's (:data:`counterplay.paper.claim1.ARMS`) with its seeds, its
    exploration decay ``live_beta`` and its window ``T``, whatever ``beta`` trained the
    session. At ``k = 1`` the rows equal ``paper.follower_session``'s.
    """
    tail = T // 10 if tail is None else int(tail)
    sess = session or train_tabular(
        mm, seed, beta=beta, max_periods=max_periods, use_numba=use_numba
    )
    g1, g2 = sess.greedy
    kernel = get_memory_kernel("live_rival_k", use_numba=use_numba)
    order = list(ARMS)
    alpha = PAPER_DEFAULTS["alpha"]

    def live(arm, leg_i, h):
        start, explore, step, eps0, pw = ARMS[arm]
        Q = (sess.q[1] if start == "warm" else sess.q_initial[1]).copy()
        u1, u2, sf, _n_exp, _last, _n_tail = kernel(
            int(seed) * 100_003 + 10 * order.index(arm) + leg_i, Q, np.ascontiguousarray(h, dtype=np.int64),
            alpha, mm.delta, float(eps0), float(live_beta), int(explore), int(step), float(pw),
            mm.PI1, mm.PI2, mm.m, mm.P, mm.S, int(sess.state), int(T), int(tail),
        )  # fmt: skip
        return u1, u2, int(sf), greedy(Q)

    base = dict(
        learner="tabular",
        beta=float(sess.beta),
        converged=float(sess.converged),
        train_periods=int(sess.periods),
    )
    return audit_rows(mm, seed, g1, g2, sess.state, live, arms, base=base)
