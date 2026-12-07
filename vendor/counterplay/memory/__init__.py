"""Longer memory and neural learners in the paper's market, audited exactly.

A state that remembers ``k`` periods of both firms' prices has ``m^(2k)`` values: 225 at
``k = 1`` and 50,625 at ``k = 2`` with 15 prices. Both are small enough for exact best
responses, so the paper's audits (frozen, follower, live rival) stay exact for tabular
Q-learners with longer memory and for neural (DQN) learners whose greedy policy is read out
on every state. :mod:`counterplay.memory.market` defines the state, :mod:`.exact` the oracle,
:mod:`.tabular` and :mod:`.dqn` the learners and :mod:`.audit` the paper's follower audit.
"""

from .audit import audit_predictions, audit_rows, rival_at_best_response
from .dqn import DQNConfig, dqn_rows, train_dqn_pair
from .exact import (
    best_response,
    cycle_gain,
    cycle_outcome,
    deviation_gain,
    equilibrium_check,
    limit_cycle,
    policy_value,
)
from .market import MemoryMarket, memory_market
from .tabular import BETA_SAME_PER_CELL, TabularSession, initial_q_k, tabular_rows, train_tabular

__all__ = [
    "MemoryMarket",
    "memory_market",
    "best_response",
    "policy_value",
    "deviation_gain",
    "limit_cycle",
    "cycle_gain",
    "cycle_outcome",
    "equilibrium_check",
    "audit_predictions",
    "audit_rows",
    "rival_at_best_response",
    "TabularSession",
    "initial_q_k",
    "train_tabular",
    "tabular_rows",
    "BETA_SAME_PER_CELL",
    "DQNConfig",
    "train_dqn_pair",
    "dqn_rows",
]
