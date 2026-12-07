"""Valid audit bounds from box uncertainty sets (Iyengar 2005; Nilim and El Ghaoui 2005).

Each state's rival distribution is only known to lie in a box
``lo ≤ σ_s ≤ hi`` intersected with the simplex. Four robust Bellman
operators bound the optimal value and the audited policy's value over every
rival in the (rectangular) set, which bounds the deviation gain.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta

from ..games.base import RepeatedGame
from ._fixedpoint import solve_fixed_point
from .core import continuation

__all__ = [
    "hoeffding_box",
    "clopper_pearson_box",
    "box_support",
    "robust_values",
    "robust_bounds",
]


def hoeffding_box(counts: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Simultaneous two-sided Hoeffding intervals on every probability.

    A union bound over all ``S · m`` probabilities gives coverage ≥ 1 − α.
    States with no draws get the trivial box [0, 1].
    """
    counts = np.asarray(counts, dtype=float)
    S, m = counts.shape
    q = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        phat = np.where(q > 0, counts / np.maximum(q, 1.0), 1.0 / m)
        radius = np.where(
            q > 0, np.sqrt(np.log(2.0 * S * m / alpha) / (2.0 * np.maximum(q, 1.0))), 1.0
        )
    lo = np.clip(phat - radius, 0.0, 1.0)
    hi = np.clip(phat + radius, 0.0, 1.0)
    return lo, hi


def clopper_pearson_box(counts: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Simultaneous exact binomial (Clopper–Pearson) intervals on every probability.

    Each count is Binomial(q, p), so its exact two-sided interval at level
    ``α / (S · m)`` covers ``p`` with at least that probability; a union bound over
    all ``S · m`` probabilities gives coverage ≥ 1 − α, as for :func:`hoeffding_box`.
    The intervals are never wider than Hoeffding's and are much narrower for
    probabilities near 0 or 1. States with no draws get the trivial box [0, 1].
    """
    counts = np.asarray(counts, dtype=float)
    S, m = counts.shape
    q = np.broadcast_to(counts.sum(axis=1, keepdims=True), counts.shape)
    a = alpha / (S * m)
    with np.errstate(invalid="ignore"):
        lo = np.where(counts > 0, beta.ppf(a / 2, counts, q - counts + 1), 0.0)
        hi = np.where(counts < q, beta.ppf(1 - a / 2, counts + 1, q - counts), 1.0)
    lo = np.where(q > 0, np.nan_to_num(lo, nan=0.0), 0.0)
    hi = np.where(q > 0, np.nan_to_num(hi, nan=1.0), 1.0)
    return np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)


def box_support(
    lo: np.ndarray, hi: np.ndarray, values: np.ndarray, maximize: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Extreme value of ``Σ_b p_b v_b`` over ``{lo ≤ p ≤ hi, Σ p = 1}``.

    ``lo`` and ``hi`` have shape ``(S, m)``; ``values`` has shape ``(k, m)`` and
    is shared by all states. Returns ``(best (S, k), argdist (S, k, m))`` via the
    greedy rule: start at ``lo`` and pour the remaining mass into the best
    actions first.
    """
    order = np.argsort(-values if maximize else values, axis=1)  # (k, m)
    lo_o = lo[:, order]  # (S, k, m)
    cap_o = (hi - lo)[:, order]
    rem = (1.0 - lo.sum(axis=1))[:, None, None]
    before = np.cumsum(cap_o, axis=2) - cap_o
    alloc = np.clip(rem - before, 0.0, cap_o)
    p_o = lo_o + alloc
    v_o = np.take_along_axis(values, order, axis=1)  # (k, m)
    best = (p_o * v_o[None, :, :]).sum(axis=2)
    p = np.empty_like(p_o)
    np.put_along_axis(p, np.broadcast_to(order[None], p_o.shape).copy(), p_o, axis=2)
    return best, p


def robust_values(
    game: RepeatedGame,
    focal: int,
    audited_policy: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(v_opt, v_pess, u_opt, u_pess)``: extreme optimal and audited-policy values over the box.

    For every rival σ in the box, ``v_pess ≤ V*(σ) ≤ v_opt`` and ``u_pess ≤ V^g(σ) ≤ u_opt``.
    Each bound is attained by some rival in the box, but not all by the same one.
    """
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    if np.any(lo.sum(axis=1) > 1 + 1e-12) or np.any(hi.sum(axis=1) < 1 - 1e-12):
        raise ValueError("box does not intersect the simplex in some state")
    g = np.asarray(audited_policy, dtype=np.int64)
    rows = np.arange(game.n_states)

    def optimal(maximize_nature: bool):
        def op(V):
            W = continuation(game, focal, V)
            best, dist = box_support(lo, hi, W, maximize_nature)  # (S, m_f)
            a = best.argmax(axis=1)
            return best[rows, a], a, dist[rows, a]

        return op

    def policy(maximize_nature: bool):
        def op(V):
            W = continuation(game, focal, V)
            best, dist = box_support(lo, hi, W, maximize_nature)
            return best[rows, g], g, dist[rows, g]

        return op

    v_opt, _, _ = solve_fixed_point(game, focal, optimal(True), tol=tol)
    v_pess, _, _ = solve_fixed_point(game, focal, optimal(False), tol=tol)
    u_opt, _, _ = solve_fixed_point(game, focal, policy(True), tol=tol)
    u_pess, _, _ = solve_fixed_point(game, focal, policy(False), tol=tol)
    return v_opt, v_pess, u_opt, u_pess


def robust_bounds(
    game: RepeatedGame,
    focal: int,
    audited_policy: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-state bounds ``(η_lo, η_hi)`` on the deviation gain over every rival in the box.

    These are the *separate-value* bounds: the upper bound pairs the best optimal value
    with the worst audited-policy value, which two different rivals may attain. The
    interval always contains the truth but can be wider than the set of gains any single
    rival produces; :func:`counterplay.oracle.shared_rival.shared_bounds` is tighter.
    """
    v_opt, v_pess, u_opt, u_pess = robust_values(game, focal, audited_policy, lo, hi, tol=tol)
    scale = (1.0 - game.discount) / game.gap(focal)
    eta_hi = np.maximum(0.0, v_opt - u_pess) * scale
    eta_lo = np.maximum(0.0, v_pess - u_opt) * scale
    return eta_lo, eta_hi
