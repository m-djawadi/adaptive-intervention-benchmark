"""Non-pricing domains for the candidate-source study: two matrix games and a congestion game.

Each domain is a :class:`~counterplay.games.base.RepeatedGame`, so the paper's training loop,
live kernels and exact audits run on it unchanged through :class:`counterplay.memory.MemoryMarket`
with one period of memory. Actions are ordered from most aggressive to most accommodating, the
way the pricing grid orders prices from lowest to highest, so the study's rule candidates keep
their meaning: ``match`` plays the rival's last action (tit for tat), and ``undercut`` moves one
step more aggressive than the rival's last action.

The domains, with their Δ scales (0 at the stage game's symmetric Nash profit, 1 at the
cooperative profit):

``pd``
    A prisoner's dilemma, T = 5, R = 3, P = 1, S = 0; action 0 defects, action 1 cooperates.
    Nash profit 1 (mutual defection), cooperative profit 3 (mutual cooperation).

``chicken``
    Hawk--dove: both hawks get 0, a hawk against a dove 4, a dove against a hawk 1, two doves 3;
    action 0 is hawk. The stage game's symmetric equilibrium is mixed (dove with probability
    1/2) with value 2; the cooperative profit is 3.

``congestion``
    Two players each pick one of four resources worth 4, 3, 2 and 1; a resource picked by both
    is split evenly. Action 0 is the best resource, so crowding the rival is the aggressive end.
    The stage game's symmetric equilibrium mixes the two best resources (the best with
    probability 5/7) with value 18/7; the cooperative profit is 3.5, from taking turns on the
    two best resources, which is a two-state cycle rather than a constant action: cooperation
    here means alternation, not a high price.

All three use the paper's discount δ = 0.95, and the symmetric-equilibrium values are checked
numerically in the test suite.
"""

from __future__ import annotations

import numpy as np

from .games.base import RepeatedGame
from .games.matrix import matrix_game

__all__ = ["GAMES", "CONST_ACTIONS", "make_domain", "symmetric_mixed_value"]


def symmetric_mixed_value(payoff0: np.ndarray, support: list[int]) -> tuple[np.ndarray, float]:
    """Symmetric mixed equilibrium of a symmetric game on a given support, and its value.

    Solves for σ on the support with equal expected payoffs, then checks σ is a distribution and
    that no action outside the support pays more. Raises if the support is wrong.
    """
    A = np.asarray(payoff0, dtype=float)
    k = len(support)
    sub = A[np.ix_(support, support)]
    # equal payoffs on the support and probabilities summing to one
    M = np.zeros((k, k))
    b = np.zeros(k)
    M[: k - 1] = sub[: k - 1] - sub[1:k]
    M[k - 1] = 1.0
    b[k - 1] = 1.0
    sigma_s = np.linalg.solve(M, b)
    if np.any(sigma_s < -1e-12):
        raise ValueError(f"support {support} gives negative weights {sigma_s}")
    sigma = np.zeros(A.shape[0])
    sigma[support] = np.clip(sigma_s, 0.0, None)
    payoffs = A @ sigma
    v = float(payoffs[support[0]])
    if np.any(payoffs > v + 1e-9):
        raise ValueError(f"support {support} is not an equilibrium: payoffs {payoffs}")
    return sigma, v


def pd_game(discount: float = 0.95) -> RepeatedGame:
    """Prisoner's dilemma with action 0 = defect, action 1 = cooperate."""
    T, R, P, S = 5.0, 3.0, 1.0, 0.0
    p0 = np.array([[P, T], [S, R]])
    return matrix_game(
        p0, p0.T.copy(), nash_profit=[P, P], collusive_profit=[R, R], discount=discount,
        name="pd", spec={"name": "pd"},
    )  # fmt: skip


def chicken_game(discount: float = 0.95) -> RepeatedGame:
    """Hawk--dove with action 0 = hawk, action 1 = dove."""
    p0 = np.array([[0.0, 4.0], [1.0, 3.0]])
    _, v = symmetric_mixed_value(p0, [0, 1])  # dove w.p. 1/2, value 2
    return matrix_game(
        p0, p0.T.copy(), nash_profit=[v, v], collusive_profit=[3.0, 3.0], discount=discount,
        name="chicken", spec={"name": "chicken"},
    )  # fmt: skip


def congestion_game(discount: float = 0.95) -> RepeatedGame:
    """Two players pick one of four resources worth 4, 3, 2, 1; a shared resource is split."""
    v = np.array([4.0, 3.0, 2.0, 1.0])
    m = len(v)
    p0 = np.tile(v[:, None], (1, m))
    np.fill_diagonal(p0, v / 2)
    _, nash = symmetric_mixed_value(p0, [0, 1])  # best resource w.p. 5/7, value 18/7
    coop = (v[0] + v[1]) / 2  # taking turns on the two best resources
    return matrix_game(
        p0, p0.T.copy(), nash_profit=[nash, nash], collusive_profit=[coop, coop],
        discount=discount, name="congestion", spec={"name": "congestion"},
    )  # fmt: skip


GAMES = {"pd": pd_game, "chicken": chicken_game, "congestion": congestion_game}

# The study's constant candidates: the aggressive constant and the accommodating constant.
# pd and chicken: the Nash-side action and the cooperative action. congestion: grab the best
# resource, or yield it and take the second best.
CONST_ACTIONS = {"pd": (0, 1), "chicken": (0, 1), "congestion": (0, 1)}


def make_domain(name: str) -> RepeatedGame:
    if name not in GAMES:
        raise KeyError(f"unknown domain {name!r}; available: {sorted(GAMES)}")
    return GAMES[name]()
