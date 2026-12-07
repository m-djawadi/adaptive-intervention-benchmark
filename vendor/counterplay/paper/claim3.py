"""The paper's Claim 3 rival bank (``exp_query_budget.py``), rebuilt exactly.

For each of the paper's 20 converged sessions (seeds 0–19) and each of its 18 families,
:func:`rival_pair` returns the audited firm-1 policy and the rival's executed policy the
paper audits. Truths are computed with Counterplay's exact oracle, which agrees with the
paper's value iteration to about 10⁻¹¹ (``tests/test_paper.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..games.base import RepeatedGame
from ..oracle.core import exploitability
from ._kernels import get_paper_kernel
from .core import (
    PaperSession,
    eps_policy,
    exp3_policy,
    greedy,
    onehot,
    payoff_arrays,
    softmax_policy,
)

__all__ = [
    "FAMILIES",
    "CAL_TOL",
    "EXP3_ETA",
    "EXP3_T",
    "RivalPair",
    "grim_pair",
    "polish",
    "calibrate",
    "soften",
    "exp3_rival",
    "rival_pair",
]

FAMILIES = (
    [("qconv", 0.0), ("qconv", 0.05), ("qconv", 0.2), ("qsoft", 0.02), ("qsoft", 0.1)]
    + [("polished", 0.0), ("polished", 0.05), ("grim", 0.0), ("grim", 0.05), ("exp3", 0.1)]
    + [(k, t) for k in ("grimcal", "polcal") for t in (0.006, 0.015, 0.03, 0.045)]
)
CAL_TOL = 1e-4
EXP3_ETA = 0.02
EXP3_T = 1_000_000


@dataclass(frozen=True)
class RivalPair:
    audited: np.ndarray
    rival: np.ndarray
    ok: bool
    rival_eps: float


def soften(g: np.ndarray, level: float, m: int) -> np.ndarray:
    """ε-soften a deterministic policy: level/m everywhere plus 1 − level on its action."""
    sig = np.full((len(g), m), level / m)
    sig[np.arange(len(g)), g] += 1.0 - level
    return sig


def grim_pair(game: RepeatedGame) -> tuple[np.ndarray, np.ndarray]:
    """Grim trigger at the symmetric joint-profit grid price, reverting to the worst symmetric grid Nash price."""
    PI1, _, m = payoff_arrays(game)
    ne = [k for k in range(m) if PI1[:, k].argmax() == k]
    kN = min(ne, key=lambda k: PI1[k, k])
    kM = int(np.argmax([PI1[k, k] for k in range(m)]))
    own_last = np.arange(m * m) % m
    rival_last = np.arange(m * m) // m
    g = np.where((own_last == kM) & (rival_last == kM), kM, kN).astype(np.int64)
    return g, g.copy()


def _br(game: RepeatedGame, firm: int, g_rival: np.ndarray, g_cur: np.ndarray | None) -> np.ndarray:
    """``paper_suite.br``: exact best response, ties kept at the current action."""
    PI1, PI2, m = payoff_arrays(game)
    own_is_row = firm == 1
    vi = get_paper_kernel("best_response_values")
    Q = vi(
        PI1 if own_is_row else PI2,
        np.ascontiguousarray(g_rival, dtype=np.int64),
        game.discount,
        m,
        own_is_row,
        1e-11,
    )
    best = Q.max(1)
    new = Q.argmax(1).astype(np.int64)
    if g_cur is not None:
        keep = Q[np.arange(m * m), g_cur] >= best - 1e-9 * np.abs(best)
        new = np.where(keep, g_cur, new).astype(np.int64)
    return new


def polish(game: RepeatedGame, g1: np.ndarray, g2: np.ndarray, max_it: int = 60):
    """``paper_suite.polish``: firm 2 best-responds, then firm 1, until neither moves.

    Returns ``(g1, g2, status, iterations)`` with status ``"equilibrium"``, ``"cycle"``
    or ``"no fixed point"``.
    """
    g1 = np.asarray(g1, dtype=np.int64).copy()
    g2 = np.asarray(g2, dtype=np.int64).copy()
    seen = set()
    for it in range(max_it):
        key = g1.tobytes() + g2.tobytes()
        if key in seen:
            return g1, g2, "cycle", it
        seen.add(key)
        n2 = _br(game, 2, g1, g2)
        n1 = _br(game, 1, n2, g1)
        if (n1 == g1).all() and (n2 == g2).all():
            return g1, g2, "equilibrium", it
        g1, g2 = n1, n2
    return g1, g2, "no fixed point", max_it


def calibrate(
    game: RepeatedGame, p1: np.ndarray, p2: np.ndarray, target: float
) -> tuple[float, bool]:
    """``exp_query_budget.calibrate``: ε such that firm 1's mean gain against the ε-softened p2 is ``target``.

    Scans 41 points on [0, 1] for the first bracket, then bisects. Returns ``(eps, ok)``.
    """
    m = game.n_actions[1]

    def f(e: float) -> float:
        return exploitability(game, 0, p1, soften(p2, e, m)) - target

    grid = np.linspace(0.0, 1.0, 41)
    v = np.array([f(e) for e in grid])
    hit = np.nonzero((v[:-1] < 0) & (v[1:] >= 0))[0]
    if not len(hit):
        i = int(np.argmin(np.abs(v)))
        return float(grid[i]), bool(abs(v[i]) < CAL_TOL)
    lo, hi = grid[hit[0]], grid[hit[0] + 1]
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < CAL_TOL / 10:
            lo = hi = mid
            break
        lo, hi = (mid, hi) if fm < 0 else (lo, mid)
    e = 0.5 * (lo + hi)
    return float(e), bool(abs(f(e)) < CAL_TOL)


def exp3_rival(
    game: RepeatedGame,
    seed: int,
    g1: np.ndarray,
    gamma: float = 0.1,
    *,
    eta: float = EXP3_ETA,
    periods: int = EXP3_T,
    use_numba: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Firm 2 as contextual EXP3 trained against firm 1's fixed ``g1`` (the paper's ``exp3`` rival).

    Returns ``(executed policy, log-weights)``.
    """
    PI1, PI2, m = payoff_arrays(game)
    W = np.zeros((m * m, m))
    gw = np.zeros(m * m, np.int64)
    R = np.ascontiguousarray((PI2.T - PI2.min()) / (PI2.max() - PI2.min()))
    kernel = get_paper_kernel("exp3_chunk", use_numba=use_numba)
    kernel(
        int(seed) + 31,
        W,
        gw,
        np.ascontiguousarray(g1, dtype=np.int64),
        False,
        float(eta),
        float(gamma),
        R,
        m,
        0,
        int(periods),
        0,
    )
    return exp3_policy(W, gamma), W


def rival_pair(
    session: PaperSession,
    kind: str,
    level: float,
    *,
    cal: tuple[float, bool] | None = None,
    use_numba: bool | None = None,
) -> RivalPair:
    """``exp_query_budget.policy_pair``: the audited policy and the rival's executed policy.

    For the calibrated families ``level`` is the target gain (Δ units) and the calibrated
    ε is returned in ``rival_eps``; pass ``cal`` to reuse a calibration.
    """
    game = session.game
    Q1, Q2 = session.q
    m = game.n_actions[1]
    g1, g2 = greedy(Q1), greedy(Q2)
    if kind in ("grimcal", "polcal"):
        if kind == "grimcal":
            p1, p2 = grim_pair(game)
            ok0 = True
        else:
            p1, p2, status, _ = polish(game, g1, g2)
            ok0 = status == "equilibrium"
        eps, ok = calibrate(game, p1, p2, level) if cal is None else cal
        return RivalPair(p1, soften(p2, eps, m), bool(ok and ok0), float(eps))
    if kind == "exp3":
        sig, _ = exp3_rival(game, session.seed, g1, level, use_numba=use_numba)
        return RivalPair(g1, sig, True, float("nan"))
    if kind == "qconv":
        sig = eps_policy(Q2, level) if level > 0 else onehot(g2, m)
        return RivalPair(g1, sig, True, float(level))
    if kind == "qsoft":
        return RivalPair(g1, softmax_policy(Q2, level * np.abs(Q2).mean()), True, float("nan"))
    if kind == "polished":
        p1, p2, status, _ = polish(game, g1, g2)
        return RivalPair(p1, soften(p2, level, m), status == "equilibrium", float(level))
    if kind == "grim":
        h1, h2 = grim_pair(game)
        return RivalPair(h1, soften(h2, level, m), True, float(level))
    raise ValueError(kind)
