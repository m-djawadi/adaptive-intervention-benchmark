"""Exact reproduction of the paper's code paths (audit-opponent-models).

Javadi (2026), *Opponent-Model Misspecification in Audits of Learning Pricing Agents*,
ships its code as audit-opponent-models. This subpackage rebuilds the paper's market,
learning sessions, rival bank (Claim 3) and follower audit (Claim 1, Table 2) so that
Counterplay reproduces the paper's sessions bit for bit when the paper's code runs with the C
library's ``exp`` (:mod:`counterplay.paper.market` says when that is), and its per-session
results to round-off. The rest of Counterplay uses its own, independently seeded learners; use
this subpackage when a result must be the paper's.

>>> from counterplay.paper import paper_market, train_session
>>> sess = train_session(paper_market(15), seed=0)        # the paper's session 0
>>> sess.periods, sess.converged
(1572805, True)
"""

from .claim1 import ARMS, TABLE2_ARMS, follower_session, table2_row
from .claim3 import (
    FAMILIES,
    RivalPair,
    calibrate,
    exp3_rival,
    grim_pair,
    polish,
    rival_pair,
    soften,
)
from .core import (
    PaperSession,
    br_stochastic,
    cycle_gain,
    deviation_gain_delta,
    eps_policy,
    exp3_policy,
    greedy,
    initial_q,
    limit_cycle,
    onehot,
    policy_value,
    softmax_policy,
    train_session,
)
from .market import PAPER_DEFAULTS, paper_market

__all__ = [
    "ARMS",
    "FAMILIES",
    "PAPER_DEFAULTS",
    "TABLE2_ARMS",
    "PaperSession",
    "RivalPair",
    "br_stochastic",
    "calibrate",
    "cycle_gain",
    "deviation_gain_delta",
    "eps_policy",
    "exp3_policy",
    "exp3_rival",
    "follower_session",
    "greedy",
    "grim_pair",
    "initial_q",
    "limit_cycle",
    "onehot",
    "paper_market",
    "policy_value",
    "polish",
    "rival_pair",
    "soften",
    "softmax_policy",
    "table2_row",
    "train_session",
]
