"""The paper's sessions, policies and value-iteration oracle.

Everything here follows the paper's code (audit-opponent-models, ``common.py`` and
``calvano.py``) line for line, so that a session trained here is the paper's session.
The exact oracle in :mod:`counterplay.oracle` reproduces the paper's gains to about
10⁻¹¹; the value-iteration oracle here is kept for the few places where the paper
breaks exact or near ties by its own rule (the audit's deviation and the follower's
best response).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..games.base import RepeatedGame
from ._kernels import get_paper_kernel
from .market import PAPER_DEFAULTS

__all__ = [
    "PaperSession",
    "initial_q",
    "train_session",
    "greedy",
    "onehot",
    "eps_policy",
    "softmax_policy",
    "exp3_policy",
    "br_stochastic",
    "policy_value",
    "deviation_gain_delta",
    "limit_cycle",
    "cycle_gain",
    "payoff_arrays",
]

TAU_MIN = 1e-4


def payoff_arrays(game: RepeatedGame) -> tuple[np.ndarray, np.ndarray, int]:
    """``(PI1, PI2, m)`` as the paper's loops expect them: C-contiguous [a1, a2] arrays."""
    m0, m1 = game.n_actions
    if m0 != m1:
        raise ValueError("the paper's loops assume both firms have the same number of prices")
    return (
        np.ascontiguousarray(game.payoffs[0], dtype=float),
        np.ascontiguousarray(game.payoffs[1], dtype=float),
        int(m0),
    )


def initial_q(game: RepeatedGame) -> tuple[np.ndarray, np.ndarray]:
    """``calvano.initial_q``: discounted payoff against a uniformly random rival, every state."""
    PI1, PI2, m = payoff_arrays(game)
    S = m * m
    Q1 = np.tile(PI1.mean(axis=1) / (1 - game.discount), (S, 1))
    Q2 = np.tile(PI2.mean(axis=0) / (1 - game.discount), (S, 1))
    return np.ascontiguousarray(Q1), np.ascontiguousarray(Q2)


@dataclass
class PaperSession:
    """A converged (or capped) learning session of the paper."""

    game: RepeatedGame
    seed: int
    q: tuple[np.ndarray, np.ndarray]
    greedy: tuple[np.ndarray, np.ndarray]
    state: int
    periods: int
    converged: bool
    q_initial: tuple[np.ndarray, np.ndarray]


def train_session(
    game: RepeatedGame,
    seed: int,
    *,
    max_periods: int = 50_000_000,
    conv_periods: int = PAPER_DEFAULTS["conv_periods"],
    alpha: float = PAPER_DEFAULTS["alpha"],
    beta: float = PAPER_DEFAULTS["beta"],
    use_numba: bool | None = None,
) -> PaperSession:
    """Train both firms as in ``calvano.run_session(seed, …)``.

    ``max_periods`` defaults to the 50 million cap of the paper's experiments
    (``MAX_PERIODS`` in ``exp_query_budget.py`` and ``exp_follower_audit.py``).
    """
    PI1, PI2, m = payoff_arrays(game)
    Q1, Q2 = initial_q(game)
    q0 = (Q1.copy(), Q2.copy())
    kernel = get_paper_kernel("run_session", use_numba=use_numba)
    s, t, conv = kernel(
        int(seed), float(alpha), float(beta), float(game.discount), PI1, PI2, Q1, Q2, m,
        int(conv_periods), int(max_periods),
    )  # fmt: skip
    return PaperSession(
        game=game,
        seed=int(seed),
        q=(Q1, Q2),
        greedy=(greedy(Q1), greedy(Q2)),
        state=int(s),
        periods=int(t),
        converged=bool(conv),
        q_initial=q0,
    )


def greedy(table: np.ndarray, tiebreak: str = "first", rng=None) -> np.ndarray:
    """``common.greedy``: row argmax, ties within 10⁻¹² (relative) broken by ``tiebreak``."""
    table = np.asarray(table, dtype=float)
    S, m = table.shape
    best = table.max(1, keepdims=True)
    ties = np.abs(table - best) <= 1e-12 * np.maximum(1.0, np.abs(best))
    if tiebreak == "first":
        return ties.argmax(1).astype(np.int64)
    if tiebreak == "last":
        return (m - 1 - ties[:, ::-1].argmax(1)).astype(np.int64)
    if tiebreak == "random":
        rng = np.random.default_rng(0) if rng is None else rng
        out = np.empty(S, np.int64)
        for s in range(S):
            idx = np.flatnonzero(ties[s])
            out[s] = idx[rng.integers(len(idx))]
        return out
    raise ValueError(tiebreak)


def onehot(g: np.ndarray, m: int) -> np.ndarray:
    sig = np.zeros((len(g), m))
    sig[np.arange(len(g)), g] = 1.0
    return sig


def eps_policy(Q: np.ndarray, eps: float, tiebreak: str = "first", rng=None) -> np.ndarray:
    """``common.eps_policy``: ε/m everywhere plus 1 − ε on the greedy action."""
    S, m = Q.shape
    sig = np.full((S, m), eps / m)
    sig[np.arange(S), greedy(Q, tiebreak, rng)] += 1.0 - eps
    return sig


def softmax_policy(theta: np.ndarray, tau: float, tau_min: float = TAU_MIN) -> np.ndarray:
    """``common.softmax_policy`` at temperature ``tau``.

    The paper's softmax rivals use ``tau = level × mean |Q|`` (``exp_query_budget.py``).
    """
    z = (theta - theta.max(1, keepdims=True)) / max(tau, tau_min)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def exp3_policy(W: np.ndarray, gamma: float) -> np.ndarray:
    """``common.exp3_policy``: (1 − γ) softmax(log-weights) + γ/m."""
    z = W - W.max(1, keepdims=True)
    e = np.exp(z)
    e /= e.sum(1, keepdims=True)
    return (1.0 - gamma) * e + gamma / W.shape[1]


def _M(PIown, V, delta, m, own_is_row):
    W = V.reshape(m, m)
    return (PIown + delta * W) if own_is_row else (PIown.T + delta * W.T)


def br_stochastic(PIown, sig_rival, delta, m, own_is_row, V0=None, tol=1e-11, max_iter=100_000):
    """``common.br_stochastic``: best response to a mixed rival by value iteration.

    Returns ``(policy, Q, V, iterations)``; ties go to the lowest price.
    """
    V = np.zeros(m * m) if V0 is None else V0.copy()
    it = 0
    for it in range(max_iter):  # noqa: B007
        Q = sig_rival @ _M(PIown, V, delta, m, own_is_row).T
        Vn = Q.max(1)
        if np.abs(Vn - V).max() < tol:
            V = Vn
            break
        V = Vn
    Q = sig_rival @ _M(PIown, V, delta, m, own_is_row).T
    return Q.argmax(1).astype(np.int64), Q, V, it + 1


def policy_value(
    PIown, g_own, sig_rival, delta, m, own_is_row, V0=None, tol=1e-11, max_iter=100_000
):
    """``common.policy_value``: value of a deterministic own policy against a mixed rival."""
    V = np.zeros(m * m) if V0 is None else V0.copy()
    rows = np.arange(m * m)
    for _ in range(max_iter):
        Q = sig_rival @ _M(PIown, V, delta, m, own_is_row).T
        Vn = Q[rows, g_own]
        if np.abs(Vn - V).max() < tol:
            return Vn
        V = Vn
    return V


def deviation_gain_delta(game: RepeatedGame, g_own, sig_rival, firm: int = 1) -> np.ndarray:
    """``common.deviation_gain_delta``: per-state gain in Δ units, by value iteration."""
    PI1, PI2, m = payoff_arrays(game)
    own_is_row = firm == 1
    PIown = PI1 if own_is_row else PI2
    _, _, Vs, _ = br_stochastic(PIown, sig_rival, game.discount, m, own_is_row)
    Vo = policy_value(PIown, g_own, sig_rival, game.discount, m, own_is_row)
    gap = game.benchmarks.gap[firm - 1]
    return (Vs - Vo) * (1 - game.discount) / gap


def limit_cycle(g1, g2, s0: int, m: int) -> list[int]:
    """``calvano.limit_cycle``: greedy play from ``s0`` until a state repeats."""
    seen: dict[int, int] = {}
    path: list[int] = []
    s = int(s0)
    while s not in seen:
        seen[s] = len(path)
        path.append(s)
        s = int(g1[s]) * m + int(g2[s])
    return path[seen[s] :]


def cycle_gain(game: RepeatedGame, g1, g2, s: int) -> tuple[float, float, np.ndarray]:
    """``theory.cycle_gain``: both firms' profit gain (Δ units) on the cycle entered from ``s``."""
    PI1, PI2, m = payoff_arrays(game)
    cyc = limit_cycle(g1, g2, int(s), m)
    a1 = np.array([g1[x] for x in cyc])
    a2 = np.array([g2[x] for x in cyc])
    pi1, pi2 = PI1[a1, a2].mean(), PI2[a1, a2].mean()
    b = game.benchmarks
    d1 = (pi1 - b.nash_profit[0]) / (b.collusive_profit[0] - b.nash_profit[0])
    d2 = (pi2 - b.nash_profit[1]) / (b.collusive_profit[1] - b.nash_profit[1])
    return float(d1), float(d2), np.array(cyc, np.int64)
