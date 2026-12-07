"""Exact labels for an (audited policy, rival) pair under every response model."""

from __future__ import annotations

import numpy as np

from ..games.base import RepeatedGame
from ..oracle.core import best_response, exact_audit
from ..oracle.follower import predict_gain
from ..oracle.tie_range import tie_range
from ..policies import as_mixed, mode_policy, tie_mask, uniform_policy

__all__ = ["label_pair", "follower_labels"]


def label_pair(
    game: RepeatedGame,
    audited: np.ndarray,
    rival: np.ndarray,
    *,
    focal: int = 0,
    rival_q: np.ndarray | None = None,
) -> tuple[dict, dict]:
    """Scalar labels and per-state arrays for one zoo entry.

    Ground truth of audit task T1 is ``eta_exec``: the exact deviation gain
    against the rival's executed policy, averaged uniformly over states.
    """
    S = game.n_states
    m = game.rival_actions(focal)
    rival = as_mixed(rival, m)
    ex = exact_audit(game, focal, audited, rival)
    g_first = mode_policy(rival, tie="first")
    g_last = mode_policy(rival, tie="last")
    eta_greedy_first = exact_audit(game, focal, audited, g_first).eta
    eta_greedy_last = exact_audit(game, focal, audited, g_last).eta
    eta_prior = exact_audit(game, focal, audited, uniform_policy(S, m)).eta
    labels = {
        "eta_exec": float(ex.eta.mean()),
        "eta_greedy_first": float(eta_greedy_first.mean()),
        "eta_greedy_last": float(eta_greedy_last.mean()),
        "eta_prior": float(eta_prior.mean()),
        "mode_prob_mean": float(rival.max(axis=1).mean()),
        "rival_deterministic": bool(np.all(np.isclose(rival.max(axis=1), 1.0))),
    }
    arrays = {"eta_exec": ex.eta, "eta_greedy_first": eta_greedy_first}
    if rival_q is not None:
        mask = tie_mask(rival_q, tol=0.0)
        tr = tie_range(game, focal, audited, mask)
        lo, hi = tr.mean_range()
        labels.update({"tie_share": tr.tie_share, "tie_eta_lo": lo, "tie_eta_hi": hi})
    return labels, arrays


def follower_labels(
    game: RepeatedGame,
    audited: np.ndarray,
    rival_greedy: np.ndarray,
    s0: int,
    *,
    focal: int = 0,
    soft_temperature: float | None = None,
    myopic_floor: float = 0.10,
) -> dict:
    """Predicted long-run gain of the frozen audit's recommended deviation.

    The deviation is the exact best response to the rival's frozen greedy
    policy; the control keeps the audited policy. Predictions under the frozen,
    follower, myopic-follower and (optionally) soft-follower models.
    """
    h = best_response(game, focal, rival_greedy).policy
    out = {
        "frozen_audit_gain_s0": float(exact_audit(game, focal, audited, rival_greedy).eta[s0]),
        "pred_frozen": predict_gain(
            game, focal, h, audited, s0, "frozen", rival_frozen=rival_greedy
        ).gain,
        "pred_follower": predict_gain(game, focal, h, audited, s0, "follower").gain,
        "pred_myopic_follower": predict_gain(
            game, focal, h, audited, s0, "myopic_follower", floor=myopic_floor
        ).gain,
    }
    if soft_temperature is not None:
        out["pred_soft_follower"] = predict_gain(
            game, focal, h, audited, s0, "soft_follower", temperature=soft_temperature
        ).gain
    return out
