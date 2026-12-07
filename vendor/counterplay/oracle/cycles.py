"""Limit cycles and long-run averages of policy pairs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..games.base import RepeatedGame
from ..policies import as_mixed

__all__ = ["LongRun", "limit_cycle", "long_run"]


@dataclass(frozen=True)
class LongRun:
    """Long-run average stage profits of a policy pair from a start state."""

    profits: np.ndarray  # (2,)
    delta: np.ndarray  # (2,) in Δ units
    cycle: tuple[int, ...] | None = None  # states on the limit cycle (deterministic pairs)
    transient: tuple[int, ...] | None = None

    @property
    def joint(self) -> float:
        """Joint profit gain: the average of the two players' Δ."""
        return float(self.delta.mean())


def limit_cycle(game: RepeatedGame, policy0: np.ndarray, policy1: np.ndarray, s0: int) -> LongRun:
    """Cycle reached by two deterministic policies from ``s0`` and its average profits.

    Following the paper, profit on a cycle C is ``|C|⁻¹ Σ_{s∈C} π(F(s))`` where
    ``F(s) = (g0(s), g1(s))`` is the action pair played in state ``s``.
    """
    g0 = np.asarray(policy0, dtype=np.int64)
    g1 = np.asarray(policy1, dtype=np.int64)
    if g0.ndim != 1 or g1.ndim != 1:
        raise ValueError("limit_cycle needs deterministic policies")
    seen: dict[int, int] = {}
    path: list[int] = []
    s = int(s0)
    while s not in seen:
        seen[s] = len(path)
        path.append(s)
        s = game.state_index(g0[s], g1[s])
    start = seen[s]
    cyc = path[start:]
    pay = np.array([[game.payoffs[i, g0[t], g1[t]] for t in cyc] for i in (0, 1)])
    profits = pay.mean(axis=1)
    delta = np.array([game.delta_units(profits[i], i) for i in (0, 1)])
    return LongRun(profits=profits, delta=delta, cycle=tuple(cyc), transient=tuple(path[:start]))


def long_run(
    game: RepeatedGame,
    policy0: np.ndarray,
    policy1: np.ndarray,
    s0: int,
    *,
    abel: float = 1e-8,
) -> LongRun:
    """Long-run (Cesàro) average profits of a possibly mixed policy pair from ``s0``.

    Deterministic pairs use exact cycle detection. Otherwise the Cesàro limit is
    computed as the Abel limit ``(1 − α)(I − αT)⁻¹ r`` with ``α = 1 − abel``,
    which equals it for finite chains up to an error of order ``abel`` times the
    chain's bias.
    """
    p0 = np.asarray(policy0)
    p1 = np.asarray(policy1)
    if p0.ndim == 1 and p1.ndim == 1:
        return limit_cycle(game, p0, p1, s0)
    m0, m1 = game.n_actions
    f0 = as_mixed(p0, m0)
    f1 = as_mixed(p1, m1)
    S = game.n_states
    joint = f0[:, :, None] * f1[:, None, :]  # (S, m0, m1)
    r = np.einsum("sab,iab->is", joint, game.payoffs)  # (2, S)
    ns = (np.arange(m0)[:, None] * m1 + np.arange(m1)[None, :]).ravel()
    flat = (np.arange(S)[:, None] * S + ns[None, :]).ravel()
    T = np.bincount(flat, weights=joint.reshape(S, -1).ravel(), minlength=S * S).reshape(S, S)
    alpha = 1.0 - abel
    sol = np.linalg.solve(np.eye(S) - alpha * T, r.T)  # (S, 2)
    profits = (1.0 - alpha) * sol[int(s0)]
    delta = np.array([game.delta_units(profits[i], i) for i in (0, 1)])
    return LongRun(profits=profits, delta=delta)
