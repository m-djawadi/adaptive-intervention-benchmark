"""Exact oracles: best responses, deviation gains and every response model.

Main entry points
-----------------
- :func:`exact_audit` / :func:`exploitability` — the frozen and executed audits.
- :func:`predict_gain` — frozen, follower, soft-follower and myopic-follower predictions.
- :func:`tie_range` — Proposition 2's bounds over every tie-break rule, with witness rules.
- :func:`robust_bounds` — valid separate-value bounds over a box of rival policies.
- :func:`shared_bounds` / :func:`shared_rival_range` — tighter bounds that keep one rival
  on both sides of the gain, and a branch-and-bound range with witnesses.
- :mod:`counterplay.oracle.finite_query` — Propositions 3 and 4.
- :func:`sflat_closed_form` — Proposition 5.
"""

from __future__ import annotations

from .closed_form import SFlatClosedForm, sflat_closed_form
from .core import (
    BestResponse,
    ExactAudit,
    bellman_q,
    best_response,
    continuation,
    deviation_gain,
    evaluate,
    exact_audit,
    exploitability,
    rival_matrix,
    transition_matrix,
)
from .cycles import LongRun, limit_cycle, long_run
from .follower import (
    RESPONSE_MODELS,
    PredictedGain,
    follower_response,
    myopic_response,
    predict_gain,
    soft_best_response,
)
from .robust import box_support, clopper_pearson_box, hoeffding_box, robust_bounds, robust_values
from .shared_rival import (
    SharedRange,
    classify,
    enumerate_rules,
    local_witness,
    shared_bounds,
    shared_rival_range,
)
from .tie_range import TieRange, tie_range

__all__ = [
    "BestResponse",
    "ExactAudit",
    "LongRun",
    "PredictedGain",
    "RESPONSE_MODELS",
    "SFlatClosedForm",
    "SharedRange",
    "TieRange",
    "bellman_q",
    "best_response",
    "box_support",
    "classify",
    "clopper_pearson_box",
    "continuation",
    "deviation_gain",
    "enumerate_rules",
    "evaluate",
    "exact_audit",
    "exploitability",
    "follower_response",
    "hoeffding_box",
    "limit_cycle",
    "local_witness",
    "long_run",
    "myopic_response",
    "predict_gain",
    "rival_matrix",
    "robust_bounds",
    "robust_values",
    "sflat_closed_form",
    "shared_bounds",
    "shared_rival_range",
    "soft_best_response",
    "tie_range",
    "transition_matrix",
]
