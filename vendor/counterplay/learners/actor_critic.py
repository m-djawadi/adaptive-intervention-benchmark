"""Tabular softmax actor-critic with a decaying temperature τ_t = τ₀ e^{−βt}.

This follows the description in the paper (critic and actor steps 0.15,
temperature schedule exp(−βt), optional exact 1/τ score). Implementation
details of the original baseline are not public here, so numbers from this
learner are comparable in kind, not digit for digit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..games.base import RepeatedGame
from ..policies import softmax_policy
from ._kernels import get_kernel
from .qlearning import initial_q

__all__ = ["ActorCriticConfig", "ActorCriticResult", "train_actor_critic_pair"]


@dataclass(frozen=True)
class ActorCriticConfig:
    alpha_critic: float = 0.15
    alpha_actor: float = 0.15
    tau0: float = 1.0
    beta: float = 4e-6
    tau_min: float = 1e-6
    exact_score: bool = False
    init: str = "default"

    def __post_init__(self) -> None:
        if self.init not in ("default", "flat"):
            raise ValueError("init must be 'default' or 'flat'")
        if self.tau0 <= 0 or self.tau_min <= 0:
            raise ValueError("temperatures must be positive")


@dataclass
class ActorCriticResult:
    preferences: list[np.ndarray]
    values: list[np.ndarray]
    state: int
    periods: int
    final_temperature: tuple[float, float]

    def policy(self, player: int) -> np.ndarray:
        """Executed policy at the final temperature."""
        return softmax_policy(self.preferences[player], self.final_temperature[player])

    def greedy(self, player: int) -> np.ndarray:
        return np.argmax(self.preferences[player], axis=1).astype(np.int64)


def _initial(
    game: RepeatedGame, player: int, cfg: ActorCriticConfig
) -> tuple[np.ndarray, np.ndarray]:
    q = initial_q(game, player, "calvano")
    v = q.mean(axis=1)
    if cfg.init == "flat":
        return np.zeros_like(q), v
    # "default": preferences tilted toward the better replies to a uniform rival, in profit units.
    h = (q - q.mean(axis=1, keepdims=True)) * (1.0 - game.discount)
    return h, v


def train_actor_critic_pair(
    game: RepeatedGame,
    configs: tuple[ActorCriticConfig, ActorCriticConfig] | None = None,
    *,
    periods: int,
    seed: int | np.random.SeedSequence,
    s0: int | None = None,
    chunk: int = 100_000,
    use_numba: bool | None = None,
) -> ActorCriticResult:
    """Train two actor-critic learners together for ``periods`` periods."""
    if configs is None:
        configs = (ActorCriticConfig(), ActorCriticConfig())
    kernel = get_kernel("actor_critic", use_numba=use_numba)
    rng = np.random.default_rng(seed)
    S = game.n_states
    h, v = zip(*(_initial(game, i, configs[i]) for i in (0, 1)), strict=True)
    h = [np.array(x) for x in h]
    v = [np.array(x) for x in v]
    s = int(rng.integers(S)) if s0 is None else int(s0)
    alpha_c = np.array([c.alpha_critic for c in configs])
    alpha_a = np.array([c.alpha_actor for c in configs])
    tau0 = np.array([c.tau0 for c in configs])
    beta = np.array([c.beta for c in configs])
    tau_min = np.array([c.tau_min for c in configs])
    exact = np.array([int(c.exact_score) for c in configs], dtype=np.int64)
    zeros = np.zeros(S, dtype=np.int64)
    rec = np.zeros(2)
    t = 0
    while t < periods:
        n = min(chunk, periods - t)
        u = rng.random((n, 2))
        s, _ = kernel(
            np.ascontiguousarray(game.payoffs[0]), np.ascontiguousarray(game.payoffs[1]),
            h[0], h[1], v[0], v[1], 1, 1, zeros, zeros,
            alpha_c, alpha_a, tau0, beta, tau_min, exact, u, game.discount,
            int(s), int(t), np.iinfo(np.int64).max, rec, 0,
        )  # fmt: skip
        t += n
    final_tau = tuple(float(max(c.tau0 * np.exp(-c.beta * periods), c.tau_min)) for c in configs)
    return ActorCriticResult(
        preferences=h, values=v, state=int(s), periods=t, final_temperature=final_tau
    )
