"""Bounds on the deviation gain that keep one rival on both sides of the difference.

The deviation gain against a rival σ is ``η(σ) = (1 − δ)(V*(σ) − V^g(σ)) / Δ``.
Over a set of rivals (a tie set, or a confidence box around query data) the
separate-value bounds of :mod:`.robust` and :mod:`.tie_range` pair the largest
``V*`` with the smallest ``V^g``. Two different rivals may attain those, so the
resulting interval can contain gains that no single rival produces.

This module keeps the rival shared in two steps.

**Advantage form** (:func:`shared_bounds`). Write ``D = V* − V^g``. For one rival,

    D(s) = max_a Σ_b σ(b|s) [ P[a,b] − P[g(s),b] + δ(V^g(x) − V^g(y)) + δ D(x) ],

with ``x = NS[a,b]`` and ``y = NS[g(s),b]``. The same ``σ(·|s)`` multiplies the
deviation's payoff and the audited policy's payoff, so the stage-payoff
difference is evaluated against one rival. Only the continuation difference
``V^g(x) − V^g(y)`` is relaxed, to ``u_opt(x) − u_pess(y)`` (and to zero when
``x = y``). The resulting operator is monotone and a δ-contraction; its fixed
point bounds ``D`` for every rival in the set. A mirrored operator gives the
lower bound. The result is intersected with the separate-value bounds, so it is
never wider. Cost: the four robust value iterations plus two more.

**Branch and bound** (:func:`shared_rival_range`). Split the rival set into
sub-boxes, bound each with the advantage form, and evaluate one feasible rival
per sub-box exactly. The outer interval shrinks toward the range of gains that
single rivals attain, and the evaluated rivals are witnesses. The search stops
as soon as the verdict at a threshold is settled. It is exponential in the
number of uncertain probabilities, so it is meant for small games and for
tie sets with few tied states; on a node limit it returns the valid outer
interval and the verdict ``"unresolved"``.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np

from ..games.base import RepeatedGame
from .core import (
    best_response,
    continuation,
    evaluate,
    exploitability,
    rival_matrix,
    transition_matrix,
)
from .robust import robust_bounds, robust_values

__all__ = [
    "VERDICTS",
    "SharedRange",
    "box_support_states",
    "shared_bounds",
    "shared_rival_range",
    "local_witness",
    "enumerate_rules",
    "classify",
]

#: Possible verdicts of a range against a threshold τ (a rival is flagged when its gain is ≥ τ).
VERDICTS = ("always_below", "always_above", "depends_on_rival", "unresolved")


def classify(
    outer_lo: float, outer_hi: float, witness_lo: float | None, witness_hi: float | None, tau: float
) -> str:
    """Verdict of a gain range at threshold ``tau``.

    ``always_below`` and ``always_above`` follow from the outer (valid) interval.
    ``depends_on_rival`` needs two evaluated rivals on opposite sides of ``tau``.
    Anything else is ``unresolved``: the outer interval straddles ``tau`` but no
    pair of rivals has been found that does.
    """
    if outer_hi < tau:
        return "always_below"
    if outer_lo >= tau:
        return "always_above"
    if witness_lo is not None and witness_hi is not None and witness_lo < tau <= witness_hi:
        return "depends_on_rival"
    return "unresolved"


def box_support_states(
    lo: np.ndarray, hi: np.ndarray, values: np.ndarray, maximize: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Extreme value of ``Σ_b p_b v[s, k, b]`` over ``{lo_s ≤ p ≤ hi_s, Σ p = 1}`` per state.

    Like :func:`.robust.box_support` but with values that differ by state:
    ``values`` has shape ``(S, k, m)``. Returns ``(best (S, k), argdist (S, k, m))``.
    """
    order = np.argsort(-values if maximize else values, axis=2, kind="stable")  # (S, k, m)
    lo_o = np.take_along_axis(np.broadcast_to(lo[:, None, :], values.shape), order, axis=2)
    cap_o = np.take_along_axis(np.broadcast_to((hi - lo)[:, None, :], values.shape), order, axis=2)
    rem = (1.0 - lo.sum(axis=1))[:, None, None]
    before = np.cumsum(cap_o, axis=2) - cap_o
    p_o = lo_o + np.clip(rem - before, 0.0, cap_o)
    v_o = np.take_along_axis(values, order, axis=2)
    best = (p_o * v_o).sum(axis=2)
    p = np.empty_like(p_o)
    np.put_along_axis(p, order, p_o, axis=2)
    return best, p


def _solve_difference(game, focal, coef_fn, lo, hi, maximize_nature, tol, max_iter=20_000):
    """Fixed point of ``D(s) = max_a ext_σ Σ_b σ_b c_D[s, a, b]`` with ``c_D = coef_fn(D)``.

    ``coef_fn(D)`` returns ``(c, slope)``: the coefficients and the 0/1 array saying
    where ``c`` moves one-for-one (times δ) with ``D`` at the next state. Evaluation
    steps (exact solves for the current maximizers) are accepted only when they
    reduce the residual, as in :func:`._fixedpoint.solve_fixed_point`.
    """
    S = game.n_states
    _, NS = game.focal_view(focal)
    rows = np.arange(S)
    eye = np.eye(S)
    delta = game.discount

    def sweep(D):
        c, slope = coef_fn(D)
        best, dist = box_support_states(lo, hi, c, maximize_nature)
        a = best.argmax(axis=1)
        return best[rows, a], a, dist[rows, a], c, slope

    D = np.zeros(S)
    for _ in range(max_iter):
        TD, a, nu, c, slope = sweep(D)
        res = float(np.abs(TD - D).max())
        if res <= tol * max(1.0, float(np.abs(TD).max())):
            return TD, nu
        # Linearize at the maximizers: D = r + δ T D on the terms that still move with D.
        w = nu * slope[rows, a]  # (S, m_r)
        cols = NS[a]  # (S, m_r)
        T = np.bincount(
            (rows[:, None] * S + cols).ravel(), weights=w.ravel(), minlength=S * S
        ).reshape(S, S)
        r = (nu * c[rows, a]).sum(axis=1) - delta * (w * D[cols]).sum(axis=1)
        try:
            D_eval = np.linalg.solve(eye - delta * T, r)
        except np.linalg.LinAlgError:  # pragma: no cover - I − δT is always invertible
            D_eval = TD
        TD2, *_ = sweep(D_eval)
        res2 = float(np.abs(TD2 - D_eval).max())
        D = D_eval if res2 < res else TD
    raise RuntimeError("difference iteration did not converge")  # pragma: no cover


def shared_bounds(
    game: RepeatedGame,
    focal: int,
    audited_policy: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-10,
    return_rivals: bool = False,
    values: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
):
    """Per-state bounds ``(η_lo, η_hi)`` on the deviation gain over every rival in the box.

    Valid like :func:`.robust.robust_bounds` and never wider. With
    ``return_rivals=True`` also returns the two rivals (row-stochastic matrices
    in the box) that the upper and lower operators select; evaluating them
    exactly gives witnesses. ``values`` takes the output of
    :func:`.robust.robust_values` for the same box, to avoid solving it twice.
    """
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    g = np.asarray(audited_policy, dtype=np.int64)
    if values is None:
        values = robust_values(game, focal, g, lo, hi, tol=tol)
    v_opt, v_pess, u_opt, u_pess = values
    P, NS = game.focal_view(focal)
    delta = game.discount
    same = NS[None, :, :] == NS[g][:, None, :]  # (S, m_f, m_r): x == y
    stage = P[None, :, :] - P[g][:, None, :]  # P[a, b] − P[g(s), b]
    x = np.broadcast_to(NS[None, :, :], same.shape)
    y = np.broadcast_to(NS[g][:, None, :], same.shape)

    # Upper operator. V*(x) − V^g(y) ≤ u_opt(x) − u_pess(y) + min(D(x), v_opt(x) − u_opt(x)),
    # and when x = y it equals D(x) ≤ v_opt(x) − u_pess(x).
    base_hi = stage + delta * np.where(same, 0.0, u_opt[x] - u_pess[y])
    cap_hi = np.where(same, (v_opt - u_pess)[x], (v_opt - u_opt)[x])

    def coef_hi(D):
        Dx = D[x]
        return base_hi + delta * np.minimum(Dx, cap_hi), (Dx < cap_hi).astype(float)

    # Lower operator. V*(x) − V^g(y) ≥ u_pess(x) − u_opt(y) + max(D(x), v_pess(x) − u_pess(x)),
    # and when x = y it equals D(x) ≥ max(0, v_pess(x) − u_opt(x)).
    base_lo = stage + delta * np.where(same, 0.0, u_pess[x] - u_opt[y])
    floor_lo = np.where(same, np.maximum(0.0, v_pess - u_opt)[x], (v_pess - u_pess)[x])

    def coef_lo(D):
        Dx = D[x]
        return base_lo + delta * np.maximum(Dx, floor_lo), (Dx > floor_lo).astype(float)

    d_hi, nu_hi = _solve_difference(game, focal, coef_hi, lo, hi, True, tol)
    d_lo, nu_lo = _solve_difference(game, focal, coef_lo, lo, hi, False, tol)
    scale = (1.0 - delta) / game.gap(focal)
    eta_hi = np.maximum(0.0, np.minimum(d_hi, v_opt - u_pess)) * scale
    eta_lo = np.maximum(0.0, np.maximum(d_lo, v_pess - u_opt)) * scale
    eta_lo = np.minimum(eta_lo, eta_hi)  # guard against rounding at a zero-width set
    if return_rivals:
        return eta_lo, eta_hi, nu_hi, nu_lo
    return eta_lo, eta_hi


def local_witness(
    game: RepeatedGame,
    focal: int,
    audited_policy: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    start: np.ndarray,
    *,
    maximize: bool = True,
    weights: np.ndarray | None = None,
    max_iter: int = 40,
) -> tuple[float, np.ndarray]:
    """Improve a rival inside the box toward a larger (or smaller) state-averaged gain.

    Frank–Wolfe steps on ``D(σ) = wᵀ(V*(σ) − V^g(σ))``: with ``h`` the best
    response to σ, the gradient with respect to ``σ(·|s)`` is
    ``occ_h(s) W_{V*}[h(s), ·] − occ_g(s) W_{V^g}[g(s), ·]``, where ``occ`` is the
    discounted occupancy from ``w``. The problem is not concave, so the result is
    a local optimum: a *witness*, whose exact gain is attained by a rival in the
    box, not a bound. Returns ``(gain, rival)``.
    """
    g = np.asarray(audited_policy, dtype=np.int64)
    S = game.n_states
    w = np.full(S, 1.0 / S) if weights is None else np.asarray(weights, float) / np.sum(weights)
    sign = 1.0 if maximize else -1.0
    eye = np.eye(S)
    scale = (1.0 - game.discount) / game.gap(focal)

    def value_and_grad(sigma):
        br = best_response(game, focal, sigma)
        v_g = evaluate(game, focal, g, sigma)
        val = float(w @ (br.value - v_g)) * scale
        grad = np.zeros_like(sigma)
        for pol, V, sgn in ((br.policy, br.value, 1.0), (g, v_g, -1.0)):
            T, _ = transition_matrix(game, focal, pol, sigma)
            occ = np.linalg.solve((eye - game.discount * T).T, w)
            grad += sgn * occ[:, None] * continuation(game, focal, V)[pol]
        return val, grad

    sigma = rival_matrix(game, focal, start).copy()
    val, grad = value_and_grad(sigma)
    for _ in range(max_iter):
        _, vertex = box_support_states(lo, hi, (sign * grad)[:, None, :], True)
        direction = vertex[:, 0, :] - sigma
        improved = False
        for step in (1.0, 0.5, 0.2, 0.05):
            cand = sigma + step * direction
            c_val, c_grad = value_and_grad(cand)
            if sign * (c_val - val) > 1e-10:
                sigma, val, grad, improved = cand, c_val, c_grad, True
                break
        if not improved:
            break
    return val, sigma


@dataclass(frozen=True)
class SharedRange:
    """Result of :func:`shared_rival_range`.

    ``outer`` always contains the gain of every rival in the set. ``attained``
    is the range of gains of the rivals actually evaluated (``witness_lo`` and
    ``witness_hi`` attain its ends), so the true range lies between the two.
    ``gap`` is the largest distance between an end of ``outer`` and the matching
    end of ``attained``; ``complete`` says the search closed it to the tolerance.
    """

    outer: tuple[float, float]
    attained: tuple[float, float]
    witness_lo: np.ndarray
    witness_hi: np.ndarray
    nodes: int
    complete: bool
    root_outer: tuple[float, float]
    root_separate: tuple[float, float]
    tau: float | None = None
    verdict: str | None = None
    info: dict = field(default_factory=dict)

    @property
    def gap(self) -> float:
        return max(self.outer[1] - self.attained[1], self.attained[0] - self.outer[0])


def _tighten(lo, hi):
    """Shrink a box to the part that meets the simplex in every state."""
    slo = lo.sum(axis=1, keepdims=True)
    shi = hi.sum(axis=1, keepdims=True)
    new_hi = np.minimum(hi, 1.0 - (slo - lo))
    new_lo = np.maximum(lo, 1.0 - (shi - hi))
    return np.clip(new_lo, 0.0, 1.0), np.clip(new_hi, 0.0, 1.0)


def _center(lo, hi):
    width = hi - lo
    tot = width.sum(axis=1, keepdims=True)
    rem = 1.0 - lo.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(tot > 0, rem / np.where(tot > 0, tot, 1.0), 0.0)
    p = lo + width * np.clip(frac, 0.0, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def shared_rival_range(
    game: RepeatedGame,
    focal: int,
    audited_policy: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    tau: float | None = None,
    tol: float = 1e-3,
    max_nodes: int = 400,
    bound_tol: float = 1e-9,
    local_search: bool = True,
) -> SharedRange:
    """Range of the state-averaged deviation gain over every rival in a box, by branch and bound.

    ``lo`` and ``hi`` are ``(S, m)`` bounds on the rival's probabilities; a tie
    mask is the box ``[0, mask]``. With ``tau`` the search stops as soon as the
    verdict is settled. ``tol`` is the target distance between the outer
    interval and the attained range, in Δ units.
    """
    g = np.asarray(audited_policy, dtype=np.int64)
    S = game.n_states
    w = np.full(S, 1.0 / S) if weights is None else np.asarray(weights, float) / np.sum(weights)
    lo0, hi0 = _tighten(np.asarray(lo, float), np.asarray(hi, float))

    wit = {"lo": (np.inf, None), "hi": (-np.inf, None)}

    def gain(sigma):
        val = exploitability(game, focal, g, sigma, w)
        if val < wit["lo"][0]:
            wit["lo"] = (val, sigma)
        if val > wit["hi"][0]:
            wit["hi"] = (val, sigma)
        return val

    def bound(blo, bhi):
        e_lo, e_hi, nu_hi, nu_lo = shared_bounds(
            game, focal, g, blo, bhi, tol=bound_tol, return_rivals=True
        )
        for sigma in (_center(blo, bhi), nu_hi, nu_lo):
            gain(sigma)
        return float(w @ e_lo), float(w @ e_hi)

    s_lo, s_hi = robust_bounds(game, focal, g, lo0, hi0, tol=bound_tol)
    root_separate = (float(w @ s_lo), float(w @ s_hi))
    L0, U0 = bound(lo0, hi0)
    if local_search:
        # Push the root's witnesses to local optima: this often closes the gap without branching.
        for maximize, key in ((True, "hi"), (False, "lo")):
            val, sigma = local_witness(
                game, focal, g, lo0, hi0, wit[key][1], maximize=maximize, weights=w
            )
            gain(sigma)
    leaves = {0: (L0, U0, lo0, hi0)}
    by_hi = [(-U0, 0)]
    by_lo = [(L0, 0)]
    counter = itertools.count(1)
    nodes = 1

    def outer():
        return min(v[0] for v in leaves.values()), max(v[1] for v in leaves.values())

    def settled():
        o_lo, o_hi = outer()
        if (
            tau is not None
            and classify(o_lo, o_hi, wit["lo"][0], wit["hi"][0], tau) != "unresolved"
        ):
            return True
        return o_hi - wit["hi"][0] <= tol and wit["lo"][0] - o_lo <= tol

    turn = 0
    while nodes < max_nodes and not settled():
        o_lo, o_hi = outer()
        need_hi = o_hi - wit["hi"][0] > tol
        need_lo = wit["lo"][0] - o_lo > tol
        if tau is not None:
            # Only the side that still matters for the verdict needs work.
            need_hi = need_hi and o_hi >= tau and not wit["hi"][0] >= tau
            need_lo = need_lo and o_lo < tau and not wit["lo"][0] < tau
            if not (need_hi or need_lo):
                break
        pick_hi = need_hi and (not need_lo or turn % 2 == 0)
        turn += 1
        heap = by_hi if pick_hi else by_lo
        key = None
        while heap:
            _, key = heapq.heappop(heap)
            if key in leaves:
                break
            key = None
        if key is None:
            break
        _, _, blo, bhi = leaves.pop(key)
        width = bhi - blo
        s, b = np.unravel_index(int(np.argmax(width)), width.shape)
        if width[s, b] <= 1e-12:
            leaves[key] = (*bound(blo, bhi), blo, bhi)  # a point: nothing left to split
            break
        mid = 0.5 * (blo[s, b] + bhi[s, b])
        for side in (0, 1):
            clo, chi = blo.copy(), bhi.copy()
            if side == 0:
                chi[s, b] = mid
            else:
                clo[s, b] = mid
            clo, chi = _tighten(clo, chi)
            if np.any(clo > chi + 1e-12):
                continue
            Lc, Uc = bound(clo, chi)
            k = next(counter)
            leaves[k] = (Lc, Uc, clo, chi)
            heapq.heappush(by_hi, (-Uc, k))
            heapq.heappush(by_lo, (Lc, k))
            nodes += 1

    o_lo, o_hi = outer()
    # A rival's exact gain is itself a bound on the range's ends.
    o_lo, o_hi = min(o_lo, wit["lo"][0]), max(o_hi, wit["hi"][0])
    complete = o_hi - wit["hi"][0] <= tol and wit["lo"][0] - o_lo <= tol
    verdict = None if tau is None else classify(o_lo, o_hi, wit["lo"][0], wit["hi"][0], float(tau))
    return SharedRange(
        outer=(o_lo, o_hi),
        attained=(float(wit["lo"][0]), float(wit["hi"][0])),
        witness_lo=wit["lo"][1],
        witness_hi=wit["hi"][1],
        nodes=nodes,
        complete=bool(complete),
        root_outer=(L0, U0),
        root_separate=root_separate,
        tau=None if tau is None else float(tau),
        verdict=verdict,
    )


def enumerate_rules(
    game: RepeatedGame,
    focal: int,
    audited_policy: np.ndarray,
    mask: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    limit: int = 4096,
) -> tuple[float, float, np.ndarray, np.ndarray] | None:
    """Exact range of the gain over every *deterministic* rule supported on ``mask``.

    Returns ``(min, max, argmin_rule, argmax_rule)``, or ``None`` when there are
    more than ``limit`` rules. Randomized rules are not covered: their gains can
    fall outside this range, so use :func:`shared_rival_range` for those.
    """
    mask = np.asarray(mask, dtype=bool)
    sets = [np.flatnonzero(row) for row in mask]
    total = 1
    for x in sets:
        total *= len(x)
        if total > limit:
            return None
    g = np.asarray(audited_policy, dtype=np.int64)
    best = (np.inf, None, -np.inf, None)
    for rule in itertools.product(*sets):
        r = np.array(rule, dtype=np.int64)
        val = exploitability(game, focal, g, r, weights)
        if val < best[0]:
            best = (val, r, best[2], best[3])
        if val > best[2]:
            best = (best[0], best[1], val, r)
    return float(best[0]), float(best[2]), best[1], best[3]
