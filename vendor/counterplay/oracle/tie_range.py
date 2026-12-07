"""Proposition 2: bounds on the audit over every tie-break rule, and a verdict with witnesses.

The rival (the learner whose greedy table has ties) may play any action in its
tie set ``A(s)``. For the focal (audited) player with policy ``g`` define, with
``W_V[a, b] = P[a, b] + δ V(NS[a, b])`` (``a`` focal, ``b`` rival),

    (L⁺V)(s) = max_a max_{b∈A(s)} W_V[a, b]     (L⁻V)(s) = max_a min_{b∈A(s)} W_V[a, b]
    (U⁺V)(s) = max_{b∈A(s)} W_V[g(s), b]        (U⁻V)(s) = min_{b∈A(s)} W_V[g(s), b]

with fixed points v⁺, v⁻, u⁺, u⁻. For every rule σ supported on the tie sets,
v⁻ ≤ V*(σ) ≤ v⁺ and u⁻ ≤ V^g(σ) ≤ u⁺, so the deviation gain lies in
``[max{0, v⁻ − u⁺}, v⁺ − u⁻] · (1 − δ)/γ``; v⁺, u⁺ and u⁻ are attained by
deterministic rules.

That interval is an *enclosure*, not the range of gains. Its upper end pairs the
rule that maximizes ``V*`` with the rule that minimizes ``V^g``; when those are
different rules, no single rule need produce a gain near the end. (In a
prisoner's dilemma with δ = 0.05 and an always-defect audited policy the
enclosure is [0, 2] and every rule's gain is 0.) So the enclosure can prove that
a verdict is the same for every rule, but it cannot prove that the verdict
depends on the rule. :class:`TieRange` therefore also carries

* ``shared_lo`` / ``shared_hi``: the tighter advantage-form enclosure of
  :func:`.shared_rival.shared_bounds`, which evaluates the stage payoffs of the
  deviation and of the audited policy against the same rule; and
* witnesses: deterministic rules whose gains were computed exactly (the rules
  attaining the four bounds, the rules the shared operators select, first- and
  last-index tie-breaking, and every deterministic rule when there are at most
  ``enumerate_limit`` of them).

:meth:`TieRange.verdict` reports ``depends_on_rule`` only when two witnesses lie
on opposite sides of the threshold.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from ..games.base import RepeatedGame
from ._fixedpoint import solve_fixed_point
from .core import best_response, continuation, deviation_gain, evaluate
from .shared_rival import shared_bounds

__all__ = ["TieRange", "tie_range"]

_VERDICT_NAMES = {"depends_on_rival": "depends_on_rule"}


@dataclass(frozen=True)
class TieRange:
    """Bounds and witnesses for the deviation gain over a rival's tie-break rules.

    ``eta_lo`` / ``eta_hi`` are Proposition 2's per-state enclosure and
    ``shared_lo`` / ``shared_hi`` the tighter advantage-form enclosure; both
    contain the gain of every rule, deterministic or randomized.
    ``witness_rules[k]`` is a deterministic rule and ``witness_eta[k]`` its exact
    per-state gain. ``exhaustive`` says the witnesses are *all* deterministic
    rules, in which case :meth:`attained_range` is exact for deterministic rules
    (randomized rules can still fall outside it, but inside the enclosure).
    """

    v_plus: np.ndarray
    v_minus: np.ndarray
    u_plus: np.ndarray
    u_minus: np.ndarray
    eta_lo: np.ndarray
    eta_hi: np.ndarray
    rule_v_plus: np.ndarray
    rule_u_plus: np.ndarray
    rule_u_minus: np.ndarray
    tie_share: float
    shared_lo: np.ndarray
    shared_hi: np.ndarray
    witness_rules: np.ndarray
    witness_eta: np.ndarray
    exhaustive: bool

    @staticmethod
    def _w(weights, n):
        if weights is None:
            return np.full(n, 1.0 / n)
        w = np.asarray(weights, dtype=float)
        return w / w.sum()

    def mean_range(self, weights: np.ndarray | None = None) -> tuple[float, float]:
        """Proposition 2's enclosure of the state-averaged gain (valid, possibly loose)."""
        w = self._w(weights, self.eta_lo.shape[0])
        return float(w @ self.eta_lo), float(w @ self.eta_hi)

    def enclosure(self, weights: np.ndarray | None = None) -> tuple[float, float]:
        """The tightest valid enclosure available: the advantage-form bounds."""
        w = self._w(weights, self.eta_lo.shape[0])
        return float(w @ self.shared_lo), float(w @ self.shared_hi)

    def attained_range(self, weights: np.ndarray | None = None) -> tuple[float, float]:
        """Smallest and largest state-averaged gain among the witness rules."""
        vals = self.witness_eta @ self._w(weights, self.eta_lo.shape[0])
        return float(vals.min()), float(vals.max())

    def witnesses(
        self, tau: float, weights: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Two rules with gains below and at-or-above ``tau``, or ``None`` if none were found."""
        vals = self.witness_eta @ self._w(weights, self.eta_lo.shape[0])
        lo, hi = int(vals.argmin()), int(vals.argmax())
        if vals[lo] < tau <= vals[hi]:
            return self.witness_rules[lo], self.witness_rules[hi]
        return None

    def verdict(self, tau: float, weights: np.ndarray | None = None) -> str:
        """``always_below``, ``always_above``, ``depends_on_rule`` or ``unresolved``.

        The first two follow from the enclosure and hold for every rule, randomized
        ones included. ``depends_on_rule`` needs two witness rules on opposite sides
        of ``tau``. ``unresolved`` means the enclosure straddles ``tau`` and no such
        pair was found; :func:`.shared_rival.shared_rival_range` can then search further.
        """
        from .shared_rival import classify

        lo, hi = self.enclosure(weights)
        a_lo, a_hi = self.attained_range(weights)
        v = classify(lo, hi, a_lo, a_hi, tau)
        return _VERDICT_NAMES.get(v, v)

    def verdict_depends_on_rule(self, tau: float, weights: np.ndarray | None = None) -> bool:
        """True only when two witness rules give opposite verdicts at ``tau``.

        Proposition 2's enclosure can straddle ``tau`` even when every rule gives the
        same verdict, so the enclosure alone does not decide this.
        """
        return self.verdict(tau, weights) == "depends_on_rule"


def _onehot(idx: np.ndarray, m: int) -> np.ndarray:
    out = np.zeros((idx.shape[0], m))
    out[np.arange(idx.shape[0]), idx] = 1.0
    return out


def tie_range(
    game: RepeatedGame,
    focal: int,
    audited_policy: np.ndarray,
    rival_tie_mask: np.ndarray,
    *,
    tol: float = 1e-11,
    enumerate_limit: int = 256,
) -> TieRange:
    """Bounds on the focal player's deviation gain over all of the rival's tie-break rules.

    When the tie sets admit at most ``enumerate_limit`` deterministic rules, all of
    them are evaluated exactly and kept as witnesses.
    """
    mask = np.asarray(rival_tie_mask, dtype=bool)
    S = game.n_states
    m_r = game.rival_actions(focal)
    if mask.shape != (S, m_r):
        raise ValueError(f"tie mask must have shape {(S, m_r)}")
    if not mask.any(axis=1).all():
        raise ValueError("every state needs a non-empty tie set")
    g = np.asarray(audited_policy, dtype=np.int64)
    rows = np.arange(S)

    def l_plus(V):
        W = continuation(game, focal, V)  # (m_f, m_r)
        colmax = W.max(axis=0)
        cand = np.where(mask, colmax[None, :], -np.inf)
        b = cand.argmax(axis=1)
        a = W[:, b].argmax(axis=0)
        return cand[rows, b], a, _onehot(b, m_r)

    def l_minus(V):
        W = continuation(game, focal, V)
        cand = np.where(mask[:, None, :], W[None, :, :], np.inf)  # (S, m_f, m_r)
        inner_b = cand.argmin(axis=2)  # (S, m_f)
        inner = np.take_along_axis(cand, inner_b[:, :, None], axis=2)[:, :, 0]
        a = inner.argmax(axis=1)
        b = inner_b[rows, a]
        return inner[rows, a], a, _onehot(b, m_r)

    def u_op(sign):
        def op(V):
            Wg = continuation(game, focal, V)[g]  # (S, m_r)
            if sign > 0:
                cand = np.where(mask, Wg, -np.inf)
                b = cand.argmax(axis=1)
            else:
                cand = np.where(mask, Wg, np.inf)
                b = cand.argmin(axis=1)
            return cand[rows, b], g, _onehot(b, m_r)

        return op

    v_plus, _, nu_vp = solve_fixed_point(game, focal, l_plus, tol=tol)
    v_minus, _, nu_vm = solve_fixed_point(game, focal, l_minus, tol=tol)
    u_plus, _, nu_up = solve_fixed_point(game, focal, u_op(+1), tol=tol)
    u_minus, _, nu_um = solve_fixed_point(game, focal, u_op(-1), tol=tol)

    rule_vp = nu_vp.argmax(axis=1)
    rule_up = nu_up.argmax(axis=1)
    rule_um = nu_um.argmax(axis=1)
    # Polish the attained bounds with exact solves (Proposition 2(iii)).
    v_plus = best_response(game, focal, rule_vp).value
    u_plus = evaluate(game, focal, g, rule_up)
    u_minus = evaluate(game, focal, g, rule_um)

    scale = (1.0 - game.discount) / game.gap(focal)
    eta_lo = np.maximum(0.0, v_minus - u_plus) * scale
    eta_hi = np.maximum(0.0, v_plus - u_minus) * scale

    # The tighter enclosure, and witness rules with their exact gains.
    box_lo, box_hi = np.zeros(mask.shape), mask.astype(float)
    shared_lo, shared_hi, nu_sh, nu_sl = shared_bounds(
        game, focal, g, box_lo, box_hi, tol=max(tol, 1e-11), return_rivals=True
    )
    shared_lo = np.maximum(shared_lo, eta_lo)
    shared_hi = np.minimum(shared_hi, eta_hi)
    first = mask.argmax(axis=1)
    last = m_r - 1 - mask[:, ::-1].argmax(axis=1)
    cands = [rule_vp, rule_up, rule_um, nu_vm.argmax(axis=1), first, last]
    cands += [
        np.where(mask[rows, r], r, first) for r in (nu_sh.argmax(axis=1), nu_sl.argmax(axis=1))
    ]
    sizes = mask.sum(axis=1)
    n_rules = 1
    for k in sizes:
        n_rules *= int(k)
        if n_rules > enumerate_limit:
            break
    exhaustive = n_rules <= enumerate_limit
    if exhaustive:
        sets = [np.flatnonzero(row) for row in mask]
        cands = [np.array(r, dtype=np.int64) for r in itertools.product(*sets)]
    rules = np.unique(np.array(cands, dtype=np.int64), axis=0)
    wit_eta = np.array([deviation_gain(game, focal, g, r) for r in rules])
    return TieRange(
        shared_lo=shared_lo,
        shared_hi=shared_hi,
        witness_rules=rules,
        witness_eta=wit_eta,
        exhaustive=bool(exhaustive),
        v_plus=v_plus,
        v_minus=v_minus,
        u_plus=u_plus,
        u_minus=u_minus,
        eta_lo=eta_lo,
        eta_hi=eta_hi,
        rule_v_plus=rule_vp,
        rule_u_plus=rule_up,
        rule_u_minus=rule_um,
        tie_share=float((mask.sum(axis=1) > 1).mean()),
    )
