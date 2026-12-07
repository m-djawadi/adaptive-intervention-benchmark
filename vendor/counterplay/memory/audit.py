"""The paper's follower audit (Table 2) for any learner whose policy can be read out on all states.

:func:`audit_rows` takes the two firms' greedy policies at the end of training, the state
they stopped in, and a function that lets firm 2 keep learning against a fixed policy of
firm 1. It returns the rows of :func:`counterplay.paper.claim1.follower_session`: the frozen
and follower predictions of the long-run gain from firm 1's audited deviation, and the gain
realized against the live rival in a deviation leg and a control leg, for each rule. It
adds the market outcome at the end of training and whether the pair is an equilibrium.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .exact import best_response, cycle_gain, cycle_outcome, deviation_gain, equilibrium_check
from .market import MemoryMarket

__all__ = ["audit_predictions", "audit_rows", "rival_at_best_response"]


def rival_at_best_response(mm: MemoryMarket, g_rival, h, s_final: int, tol: float = 1e-6) -> bool:
    """Firm 2's greedy policy is optimal against ``h`` on the cycle it ends on (paper's test)."""
    _, _, cyc = cycle_gain(mm, h, g_rival, s_final)
    eta = deviation_gain(mm, 1, g_rival, h)
    return bool(eta[cyc].max() <= tol)


def audit_predictions(mm: MemoryMarket, g1, g2, s: int) -> dict:
    """Firm 1's audited deviation and the frozen and follower predictions of its long-run gain."""
    h1, _, _, _ = best_response(mm, 0, g2)
    legs = {}
    for name, h in (("dev", h1), ("ctl", np.asarray(g1, dtype=np.int64))):
        b, _, _, _ = best_response(mm, 1, h)
        legs[name] = dict(
            h=h,
            frozen=cycle_gain(mm, h, g2, s)[0],
            follower=cycle_gain(mm, h, b, s)[0],
        )
    return dict(
        h1=h1,
        legs=legs,
        frozen_pred=legs["dev"]["frozen"] - legs["ctl"]["frozen"],
        follower_pred=legs["dev"]["follower"] - legs["ctl"]["follower"],
        deviation_changes_policy=bool(np.any(h1 != np.asarray(g1))),
    )


def audit_rows(
    mm: MemoryMarket,
    seed: int,
    g1,
    g2,
    s: int,
    live: Callable[[str, int, np.ndarray], tuple[float, float, int, np.ndarray]],
    arms,
    base: dict | None = None,
    outcomes: bool = True,
) -> list[dict]:
    """One row per rule (arm), with the columns of the paper's Table 2 and the market outcome.

    ``live(arm, leg, h)`` runs firm 2's continued learning against firm 1's fixed policy
    ``h`` (leg 0: the audited deviation, leg 1: firm 1's own policy) and returns firm 1's and
    firm 2's average profit over the tail window, the final state and firm 2's greedy policy
    at the end.
    """
    g1 = np.asarray(g1, dtype=np.int64)
    g2 = np.asarray(g2, dtype=np.int64)
    pred = audit_predictions(mm, g1, g2, s)
    row0 = dict(base or {})
    row0.update(
        seed=int(seed),
        k=mm.k,
        frozen_pred=pred["frozen_pred"],
        follower_pred=pred["follower_pred"],
        deviation_changes_policy=pred["deviation_changes_policy"],
    )
    if outcomes:
        row0.update({f"out_{key}": v for key, v in cycle_outcome(mm, g1, g2, s).items()})
        row0.update({f"eq_{key}": v for key, v in equilibrium_check(mm, g1, g2, s).items()})
    bench = mm.game.benchmarks
    rows = []
    for arm in arms:
        r = dict(row0, arm=arm)
        for leg_i, leg in enumerate(("dev", "ctl")):
            h = pred["legs"][leg]["h"]
            u1, _u2, s_final, g_final = live(arm, leg_i, h)
            r[f"tail_{leg}"] = float(
                (u1 - bench.nash_profit[0]) / (bench.collusive_profit[0] - bench.nash_profit[0])
            )
            if leg == "dev":
                r["rival_br_dev"] = float(rival_at_best_response(mm, g_final, h, int(s_final)))
        r["realized"] = r["tail_dev"] - r["tail_ctl"]
        rows.append(r)
    return rows
