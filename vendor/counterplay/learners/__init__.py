"""Learning agents: Calvano Q-learning, contextual EXP3 and a softmax actor-critic."""

from __future__ import annotations

from ._kernels import NUMBA_AVAILABLE, get_kernel
from .actor_critic import ActorCriticConfig, ActorCriticResult, train_actor_critic_pair
from .exp3 import Exp3Config, exp3_policy, train_exp3_vs_fixed
from .qlearning import (
    LiveResult,
    QLearningConfig,
    QLearningState,
    RunStats,
    initial_q,
    live_gain,
    new_state,
    run_qlearning,
    train_pair,
)

__all__ = [
    "NUMBA_AVAILABLE",
    "ActorCriticConfig",
    "ActorCriticResult",
    "Exp3Config",
    "LiveResult",
    "QLearningConfig",
    "QLearningState",
    "RunStats",
    "exp3_policy",
    "get_kernel",
    "initial_q",
    "live_gain",
    "new_state",
    "run_qlearning",
    "train_actor_critic_pair",
    "train_exp3_vs_fixed",
    "train_pair",
]
