"""The paper's Calvano market, built with the paper's numerics.

:func:`counterplay.games.calvano_game` solves the Nash and joint-profit prices to
machine precision. The paper's code (``calvano.build_market`` and ``common.market``)
finds the joint-profit price with SciPy's bounded scalar minimizer at ``xatol = 1e-12``,
so its grid sits about 2·10⁻¹⁰ away. That is far below anything an audit reports, but a
learning session that runs for millions of periods amplifies it. To reproduce the
paper's sessions bit for bit, :func:`paper_market` repeats the paper's construction step
for step: the fixed-point Nash iteration, the bounded minimizer, ``np.linspace`` and the
same logit expression.

The payoffs use the C library's ``exp`` (:func:`_exp`), not NumPy's. On x86-64 machines with
AVX-512 NumPy ships its own vectorized ``exp`` that differs from libm by one unit in the last
place on about 5 % of inputs, so the same call gives different payoffs, and hence different
Q tables, on different CPUs. With libm's ``exp`` the market, the learning sessions and the
EXP3 runs are the same bit for bit on an Intel/AMD Linux machine and on an Apple-silicon Mac
(checked on Python 3.15 against a Mac's printed hashes). The paper's own code calls NumPy's
``exp``, so it agrees with this module on every machine whose NumPy ``exp`` is libm's.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize, minimize_scalar, root

from ..games.base import Benchmarks, RepeatedGame

__all__ = ["paper_market", "PAPER_DEFAULTS"]

PAPER_DEFAULTS = dict(a=2.0, a0=0.0, c=1.0, alpha=0.15, beta=4e-6, conv_periods=100_000)


def _exp(x):
    """``exp`` from the C library, element by element, for scalars and arrays.

    ``math.exp`` is what NumPy's own ``exp`` calls where it has no vectorized loop of its
    own, so this is also what the paper's code computes on such machines.
    """
    a = np.asarray(x, dtype=float)
    out = np.empty(a.shape)
    flat = out.reshape(-1)
    for i, v in enumerate(a.reshape(-1).tolist()):
        try:
            flat[i] = math.exp(v)
        except OverflowError:
            flat[i] = math.inf
    return out[()] if a.ndim == 0 else out


def _demand(p1, p2, a1, a2, a0, mu):
    e1, e2, e0 = _exp((a1 - p1) / mu), _exp((a2 - p2) / mu), _exp(a0 / mu)
    tot = e1 + e2 + e0
    return e1 / tot, e2 / tot


def _profit(p1, p2, a1, a2, c1, c2, a0, mu):
    q1, q2 = _demand(p1, p2, a1, a2, a0, mu)
    return (p1 - c1) * q1, (p2 - c2) * q2


def _nash_price(a, c, a0, mu, tol=1e-14):
    """``calvano.nash_price``: iterate p = c + μ / (1 − q(p, p))."""
    p = c + mu
    for _ in range(10_000):
        p_new = c + mu / (1 - _demand(p, p, a, a, a0, mu)[0])
        if abs(p_new - p) < tol:
            return p_new
        p = p_new
    raise RuntimeError("Nash fixed point did not converge")


def _monopoly_price(a, c, a0, mu):
    """``calvano.monopoly_price``: bounded minimization of −2π(p, p) on [c, c + 5]."""
    res = minimize_scalar(
        lambda p: -2 * _profit(p, p, a, a, c, c, a0, mu)[0],
        bounds=(c, c + 5),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return res.x


def paper_market(
    m: int = 15,
    mu: float = 0.25,
    delta: float = 0.95,
    xi: float = 0.1,
    c2: float | None = None,
    a2: float | None = None,
) -> RepeatedGame:
    """The market of ``common.market(m, mu, delta, xi, c2, a2)`` as a :class:`RepeatedGame`.

    With ``c2`` and ``a2`` unset (or equal to firm 1's) the payoffs equal the paper's
    ``calvano.build_market`` bit for bit whenever the paper's code runs with the C library's
    ``exp`` (see the module docstring), and to about 10⁻¹¹ (relative) where it does not. The
    asymmetric branch repeats the paper's root finder, Nelder–Mead search and common grid; its
    search path depends on round-off, so its payoffs agree across machines to about 5·10⁻⁹.
    """
    a, a0, c = PAPER_DEFAULTS["a"], PAPER_DEFAULTS["a0"], PAPER_DEFAULTS["c"]
    spec = {
        "name": "paper_calvano",
        "m": int(m),
        "mu": float(mu),
        "delta": float(delta),
        "xi": float(xi),
    }
    if (c2 is None or c2 == c) and (a2 is None or a2 == a):
        pN, pM = _nash_price(a, c, a0, mu), _monopoly_price(a, c, a0, mu)
        piN = _profit(pN, pN, a, a, c, c, a0, mu)[0]
        piM = _profit(pM, pM, a, a, c, c, a0, mu)[0]
        grid = np.linspace(pN - xi * (pM - pN), pM + xi * (pM - pN), m)
        P1, P2 = np.meshgrid(grid, grid, indexing="ij")
        PI1, PI2 = _profit(P1, P2, a, a, c, c, a0, mu)
        nash, coll = [piN, piN], [piM, piM]
        nash_a, coll_a = (float(pN), float(pN)), (float(pM), float(pM))
    else:
        c1, a1 = c, a
        cc2 = c if c2 is None else float(c2)
        aa2 = a if a2 is None else float(a2)
        spec.update(c2=cc2, a2=aa2)

        def prof(p1, p2):
            return _profit(p1, p2, a1, aa2, c1, cc2, a0, mu)

        def foc(p):
            q1, q2 = _demand(p[0], p[1], a1, aa2, a0, mu)
            return [p[0] - c1 - mu / (1 - q1), p[1] - cc2 - mu / (1 - q2)]

        sym = _nash_price(a1, c1, a0, mu)
        sol = root(foc, [sym + (c1 - c), sym + (cc2 - c)], tol=1e-13)
        pN1, pN2 = sol.x
        res = minimize(
            lambda x: -sum(prof(x[0], x[1])),
            [pN1 + 0.5, pN2 + 0.5],
            method="Nelder-Mead",
            options=dict(xatol=1e-12, fatol=1e-14, maxiter=20000),
        )
        pM1, pM2 = res.x
        fine = np.linspace(min(c1, cc2), max(pM1, pM2) + 2.0, 60_001)
        b1 = fine[np.argmax((fine - c1) * _demand(fine, pN2, a1, aa2, a0, mu)[0])]
        b2 = fine[np.argmax((fine - cc2) * _demand(pN1, fine, a1, aa2, a0, mu)[1])]
        if max(abs(b1 - pN1), abs(b2 - pN2)) > 2e-3:
            raise RuntimeError(
                "asymmetric Nash prices did not verify against a fine-grid best response"
            )
        lo, hi = min(pN1, pN2), max(pM1, pM2)
        grid = np.linspace(lo - xi * (hi - lo), hi + xi * (hi - lo), m)
        P1, P2 = np.meshgrid(grid, grid, indexing="ij")
        PI1, PI2 = prof(P1, P2)
        n1, n2 = prof(pN1, pN2)
        M1, M2 = prof(pM1, pM2)
        nash, coll = [n1, n2], [M1, M2]
        nash_a, coll_a = (float(pN1), float(pN2)), (float(pM1), float(pM2))
    bench = Benchmarks(
        nash_profit=np.array(nash, dtype=float),
        collusive_profit=np.array(coll, dtype=float),
        nash_action=nash_a,
        collusive_action=coll_a,
        source="paper",
    )
    return RepeatedGame(
        name="paper_calvano",
        payoffs=np.stack([np.ascontiguousarray(PI1), np.ascontiguousarray(PI2)]),
        discount=float(delta),
        benchmarks=bench,
        action_values=(np.ascontiguousarray(grid), np.ascontiguousarray(grid).copy()),
        spec=spec,
    )
