"""Contextual EXP3: one exponential-weights bandit per state (Auer et al., 2002).

The executed policy is ``(1 − γ) softmax(w_s) + γ/m``, so every action keeps
probability at least ``γ/m`` (0.0067 at the paper's γ = 0.10 and 15 prices).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..games.base import RepeatedGame
from ._kernels import get_kernel

__all__ = ["Exp3Config", "exp3_policy", "train_exp3_vs_fixed"]


@dataclass(frozen=True)
class Exp3Config:
    eta: float = 0.02
    gamma: float = 0.10

    def __post_init__(self) -> None:
        if not 0 < self.gamma <= 1:
            raise ValueError("gamma must lie in (0, 1]")
        if self.eta <= 0:
            raise ValueError("eta must be positive")


def exp3_policy(logw: np.ndarray, gamma: float) -> np.ndarray:
    """Executed policy ``(1 − γ) softmax(logw) + γ/m`` for every state."""
    z = logw - logw.max(axis=1, keepdims=True)
    e = np.exp(z)
    m = logw.shape[1]
    return (1.0 - gamma) * e / e.sum(axis=1, keepdims=True) + gamma / m


def train_exp3_vs_fixed(
    game: RepeatedGame,
    learner: int,
    opponent_policy: np.ndarray,
    config: Exp3Config | None = None,
    *,
    periods: int,
    seed: int | np.random.SeedSequence,
    s0: int | None = None,
    chunk: int = 100_000,
    use_numba: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Train an EXP3 learner against a fixed deterministic opponent.

    Returns ``(executed_policy, log_weights)``, both of shape ``(S, m_learner)``.
    """
    if config is None:
        config = Exp3Config()
    kernel = get_kernel("exp3", use_numba=use_numba)
    rng = np.random.default_rng(seed)
    S = game.n_states
    m0, m1 = game.n_actions
    w = [np.zeros((S, m0)), np.zeros((S, m1))]
    fixed = [np.zeros(S, dtype=np.int64), np.zeros(S, dtype=np.int64)]
    opponent = 1 - learner
    fixed[opponent] = np.ascontiguousarray(opponent_policy, dtype=np.int64)
    learn = [0, 0]
    learn[learner] = 1
    pmin = game.payoffs.reshape(2, -1).min(axis=1)
    pspan = game.payoffs.reshape(2, -1).max(axis=1) - pmin
    pspan = np.where(pspan > 0, pspan, 1.0)
    eta = np.array([config.eta, config.eta])
    gamma = np.array([config.gamma, config.gamma])
    s = int(rng.integers(S)) if s0 is None else int(s0)
    rec = np.zeros(2)
    t = 0
    remaining = periods
    while remaining > 0:
        n = min(chunk, remaining)
        u = rng.random((n, 2))
        s, _ = kernel(
            np.ascontiguousarray(game.payoffs[0]), np.ascontiguousarray(game.payoffs[1]), w[0], w[1],
            learn[0], learn[1], fixed[0], fixed[1], eta, gamma, pmin, pspan, u, int(s), int(t),
            np.iinfo(np.int64).max, rec, 0,
        )  # fmt: skip
        # Shift log-weights per state; softmax is invariant and this prevents overflow.
        w[learner] -= w[learner].max(axis=1, keepdims=True)
        t += n
        remaining -= n
    logw = w[learner]
    return exp3_policy(logw, config.gamma), logw
