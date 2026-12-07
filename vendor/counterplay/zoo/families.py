"""Constructions of audited pairs and rival policies (the paper's Section 7 families)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from ..games.base import RepeatedGame
from ..oracle.core import best_response, exploitability
from ..policies import epsilon_soften, softmax_policy

__all__ = [
    "grid_nash_actions",
    "collusive_actions",
    "grim_trigger",
    "polish_pair",
    "calibrate_epsilon",
    "softmax_rival",
    "q_scale",
]


def collusive_actions(game: RepeatedGame) -> tuple[int, int]:
    """Grid actions closest to each player's collusive benchmark action."""
    ca = game.benchmarks.collusive_action
    if ca is None:
        raise ValueError("game has no collusive reference action")
    return tuple(int(np.argmin(np.abs(game.action_values[i] - ca[i]))) for i in (0, 1))  # type: ignore[return-value]


def grid_nash_actions(game: RepeatedGame, max_iter: int = 100) -> tuple[int, int]:
    """A pure stage-game Nash equilibrium on the grid, found by best-response
    iteration from the actions closest to the continuous Nash benchmark."""
    na = game.benchmarks.nash_action
    if na is None:
        raise ValueError("game has no Nash reference action")
    a = [int(np.argmin(np.abs(game.action_values[i] - na[i]))) for i in (0, 1)]
    for _ in range(max_iter):
        b0 = int(np.argmax(game.payoffs[0][:, a[1]]))
        b1 = int(np.argmax(game.payoffs[1][b0, :]))
        if b0 == a[0] and b1 == a[1]:
            return a[0], a[1]
        a = [b0, b1]
    raise RuntimeError("no pure grid Nash equilibrium found by best-response iteration")


def grim_trigger(game: RepeatedGame) -> tuple[np.ndarray, np.ndarray]:
    """Grim trigger at the collusive grid actions with grid-Nash punishment.

    Each player plays its collusive action after the collusive state and its
    grid-Nash action otherwise. In a memory-1 game the punishment state is
    absorbing, so with patience the pair is a subgame-perfect equilibrium and
    every deviation gain is exactly zero (checked in the test suite).
    """
    aN = grid_nash_actions(game)
    aM = collusive_actions(game)
    s_coll = game.state_index(aM[0], aM[1])
    pols = []
    for i in (0, 1):
        g = np.full(game.n_states, aN[i], dtype=np.int64)
        g[s_coll] = aM[i]
        pols.append(g)
    return pols[0], pols[1]


def _best_response_keeping(
    game: RepeatedGame, player: int, rival_policy: np.ndarray, current: np.ndarray
) -> np.ndarray:
    """Exact best response of ``player``; where ``current`` is optimal within 10⁻⁹ (relative), keep it."""
    q = best_response(game, player, rival_policy).q
    best = q.max(axis=1)
    new = q.argmax(axis=1).astype(np.int64)
    keep = q[np.arange(q.shape[0]), current] >= best - 1e-9 * np.abs(best)
    return np.where(keep, current, new).astype(np.int64)


def polish_pair(
    game: RepeatedGame, g0: np.ndarray, g1: np.ndarray, *, max_iter: int = 60
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Alternate exact best responses until neither policy moves, as the paper polishes.

    Player 1 (the rival) best-responds first, then player 0, each keeping its current
    action wherever that action is still optimal. Stops at a mutual best response
    (``converged = True``, every deviation gain exactly zero), at a repeated pair or after
    ``max_iter`` rounds (``converged = False``). This is the order and tie rule of the
    paper's ``paper_suite.polish``; :func:`counterplay.paper.polish` reproduces that
    function's value-iteration arithmetic as well.
    """
    h0 = np.asarray(g0, dtype=np.int64).copy()
    h1 = np.asarray(g1, dtype=np.int64).copy()
    seen: set[bytes] = set()
    for _ in range(max_iter):
        key = h0.tobytes() + h1.tobytes()
        if key in seen:
            return h0, h1, False
        seen.add(key)
        n1 = _best_response_keeping(game, 1, h0, h1)
        n0 = _best_response_keeping(game, 0, n1, h0)
        if np.array_equal(n0, h0) and np.array_equal(n1, h1):
            return h0, h1, True
        h0, h1 = n0, n1
    return h0, h1, False


def calibrate_epsilon(
    game: RepeatedGame,
    focal: int,
    audited: np.ndarray,
    rival_det: np.ndarray,
    target: float,
    *,
    eps_max: float = 1.0,
    xtol: float = 1e-10,
) -> float | None:
    """Exploration rate ε such that the ε-softened rival's exact gain equals ``target``.

    Returns ``None`` when the target is out of reach on ``[0, eps_max]``.
    """
    m = game.rival_actions(focal)

    def f(eps: float) -> float:
        return exploitability(game, focal, audited, epsilon_soften(rival_det, eps, m)) - target

    lo_val = f(0.0)
    if lo_val > 0:
        return None
    # Find the first grid point where the target is crossed, then refine.
    grid = np.linspace(0.0, eps_max, 41)
    prev = 0.0
    for e in grid[1:]:
        if f(float(e)) >= 0:
            return float(brentq(f, prev, float(e), xtol=xtol))
        prev = float(e)
    return None


def q_scale(q: np.ndarray) -> float:
    """The paper's Q scale: the mean absolute Q-value.

    The paper's softmax rivals (``exp_query_budget.py``) use temperature
    ``level × mean |Q|``; at 15 prices mean |Q| is about 5.5.
    """
    return float(np.abs(np.asarray(q, dtype=float)).mean())


def softmax_rival(q: np.ndarray, relative_temperature: float) -> np.ndarray:
    """Softmax of a Q-table at ``relative_temperature × mean |Q|``, the paper's softmax rival."""
    return softmax_policy(q, max(relative_temperature * q_scale(q), 1e-4))
