"""The paper's simulation loops, reproduced draw for draw.

These kernels port the compiled loops of the paper's code (audit-opponent-models:
``baseline/calvano.py`` ``run_session`` and ``_best_response_values``,
``experiments/learners.py`` ``exp3_chunk`` and ``experiments/exp_follower_audit.py``
``live_rival``) so that Counterplay reproduces the paper's learning sessions bit for
bit. They differ from :mod:`counterplay.learners` on purpose:

- randomness comes from the legacy Mersenne Twister seeded inside the loop
  (``np.random.seed(seed)``), drawn in the paper's order, instead of chunks drawn
  from a NumPy ``Generator``;
- the arithmetic is written as in the paper (``Q += α (target − Q)``, a multiplicative
  exploration decay), because a different rounding changes long trajectories.

Each loop is plain Python and is compiled with Numba when it is available. Numba's
``np.random`` stream equals NumPy's legacy global stream for ``random()`` and
``randint(n)``, and Numba's ``exp`` equals Python's ``math.exp`` bit for bit, so the
interpreted loops (``COUNTERPLAY_NO_NUMBA=1``) give the same results. The loops use
``math.exp`` rather than ``np.exp`` for that reason: NumPy's vectorized ``exp`` differs
from libm by one unit in the last place on a few percent of inputs. The interpreted
loops draw from NumPy's global legacy generator and restore its state afterwards.
"""

from __future__ import annotations

import math
import os

import numpy as np

__all__ = [
    "run_session",
    "live_rival",
    "exp3_chunk",
    "best_response_values",
    "get_paper_kernel",
    "NUMBA_AVAILABLE",
]

RM_N0 = 1000.0
RM_POW = 0.6


def _argmax_first(row, m):
    best = row[0]
    arg = 0
    for j in range(1, m):
        if row[j] > best:
            best = row[j]
            arg = j
    return arg


def run_session(seed, alpha, beta, delta, PI1, PI2, Q1, Q2, m, conv_periods, max_periods):
    """One Calvano et al. learning session (``calvano.run_session``). Q1 and Q2 change in place.

    The state is ``a1 * m + a2``. Returns ``(final state, periods, converged)``.
    """
    np.random.seed(seed)
    S = m * m
    g1 = np.empty(S, np.int64)
    g2 = np.empty(S, np.int64)
    for s in range(S):
        g1[s] = _argmax_first(Q1[s], m)
        g2[s] = _argmax_first(Q2[s], m)
    s = np.random.randint(S)
    decay = math.exp(-beta)
    eps = 1.0
    stable = 0
    t = 0
    while t < max_periods:
        a1 = np.random.randint(m) if np.random.random() < eps else g1[s]
        a2 = np.random.randint(m) if np.random.random() < eps else g2[s]
        s_next = a1 * m + a2
        Q1[s, a1] += alpha * (PI1[a1, a2] + delta * Q1[s_next, g1[s_next]] - Q1[s, a1])
        Q2[s, a2] += alpha * (PI2[a1, a2] + delta * Q2[s_next, g2[s_next]] - Q2[s, a2])
        n1 = _argmax_first(Q1[s], m)
        n2 = _argmax_first(Q2[s], m)
        if n1 != g1[s] or n2 != g2[s]:
            stable = 0
            g1[s] = n1
            g2[s] = n2
        else:
            stable += 1
        s = s_next
        t += 1
        eps *= decay
        if stable >= conv_periods:
            return s, t, True
    return s, t, False


def live_rival(
    seed, Q, g_fixed, alpha0, delta, eps0, beta, explore, step, pw, PI1, PI2, m, s, T, tail
):
    """Firm 1 plays ``g_fixed``; firm 2 keeps Q-learning (``exp_follower_audit.live_rival``).

    ``explore``: 0 ε₀e^{−βt}, 1 ε₀/(1+βt), 2 min(1, ε₀(1+N(s))^{−pw}).
    ``step``: 0 constant α₀, 1 Robbins–Monro α₀(1+n(s,a)/1000)^{−0.6}.
    Returns firm 1's and firm 2's average profit over the last ``tail`` periods, the final
    state, the number of exploration moves, the period of the last greedy change and the
    exploration moves in the tail window.
    """
    np.random.seed(seed)
    S = m * m
    g = np.empty(S, np.int64)
    for i in range(S):
        g[i] = _argmax_first(Q[i], m)
    Ns = np.zeros(S, np.int64)
    Nsa = np.zeros((S, m), np.int64)
    u1 = 0.0
    u2 = 0.0
    n_exp = 0
    n_exp_tail = 0
    last_change = -1
    for t in range(T):
        if explore == 0:
            eps = eps0 * math.exp(-beta * t)
        elif explore == 1:
            eps = eps0 / (1.0 + beta * t)
        else:
            eps = eps0 / (1.0 + Ns[s]) ** pw
            if eps > 1.0:
                eps = 1.0
        if eps > 0.0 and np.random.random() < eps:
            a2 = np.random.randint(m)
            n_exp += 1
            if t >= T - tail:
                n_exp_tail += 1
        else:
            a2 = g[s]
        a1 = g_fixed[s]
        s_next = a1 * m + a2
        if step == 0:
            al = alpha0
        else:
            al = alpha0 / (1.0 + Nsa[s, a2] / RM_N0) ** RM_POW
        Ns[s] += 1
        Nsa[s, a2] += 1
        Q[s, a2] += al * (PI2[a1, a2] + delta * Q[s_next, g[s_next]] - Q[s, a2])
        n = _argmax_first(Q[s], m)
        if n != g[s]:
            g[s] = n
            last_change = t
        if t >= T - tail:
            u1 += PI1[a1, a2]
            u2 += PI2[a1, a2]
        s = s_next
    return u1 / tail, u2 / tail, s, n_exp, last_change, n_exp_tail


def exp3_chunk(seed, W, g1, g_rival, learner_is_row, eta, gamma, R, m, s, T, stable_in):
    """Contextual EXP3 against a fixed deterministic rival (``learners.exp3_chunk``).

    ``W`` holds log-weights (S, m) and changes in place; ``R`` is the learner's payoff
    rescaled to [0, 1], indexed [own action, rival action]. Returns
    ``(final state, stability counter of the argmax policy)``.
    """
    np.random.seed(seed)
    stable = stable_in
    p = np.empty(m)
    for _t in range(T):
        mx = W[s, 0]
        for j in range(1, m):
            if W[s, j] > mx:
                mx = W[s, j]
        tot = 0.0
        for j in range(m):
            p[j] = math.exp(W[s, j] - mx)
            tot += p[j]
        for j in range(m):
            p[j] = (1.0 - gamma) * p[j] / tot + gamma / m
        u = np.random.random()
        acc = 0.0
        a = m - 1
        for j in range(m):
            acc += p[j]
            if u <= acc:
                a = j
                break
        b = g_rival[s]
        s_next = (a * m + b) if learner_is_row else (b * m + a)
        r = R[a, b]
        W[s, a] += eta * r / p[a]
        if W[s, a] > 1e8:
            mxs = W[s, 0]
            for j in range(1, m):
                if W[s, j] > mxs:
                    mxs = W[s, j]
            for j in range(m):
                W[s, j] -= mxs
        n = _argmax_first(W[s], m)
        if n != g1[s]:
            stable = 0
            g1[s] = n
        else:
            stable += 1
        s = s_next
    return s, stable


def best_response_values(PIown, g_rival, delta, m, own_is_row, tol):
    """Optimal Q-function against a fixed deterministic rival by in-place value iteration.

    Port of ``calvano._best_response_values``, which the paper's polishing uses; the
    in-place sweep order decides near-ties exactly as the paper does.
    """
    S = m * m
    V = np.zeros(S)
    Qs = np.zeros((S, m))
    for _ in range(100_000):
        diff = 0.0
        for s in range(S):
            b = g_rival[s]
            best = -1e300
            for a in range(m):
                if own_is_row:
                    r = PIown[a, b]
                    s2 = a * m + b
                else:
                    r = PIown[b, a]
                    s2 = b * m + a
                q = r + delta * V[s2]
                Qs[s, a] = q
                if q > best:
                    best = q
            d = abs(best - V[s])
            if d > diff:
                diff = d
            V[s] = best
        if diff < tol:
            break
    return Qs


_PY = {
    "run_session": run_session,
    "live_rival": live_rival,
    "exp3_chunk": exp3_chunk,
    "best_response_values": best_response_values,
}
_USES_RNG = {"run_session", "live_rival", "exp3_chunk"}

try:  # pragma: no cover - depends on the environment
    if os.environ.get("COUNTERPLAY_NO_NUMBA", "0") == "1":
        raise ImportError
    import numba

    NUMBA_AVAILABLE = True
    _argmax_first_jit = numba.njit(cache=True)(_argmax_first)
    _JIT: dict | None = {}
except Exception:  # noqa: BLE001
    NUMBA_AVAILABLE = False
    _JIT = None


def _compile(name: str):  # pragma: no cover - requires numba
    import numba

    fn = _PY[name]
    g = dict(fn.__globals__)
    g["_argmax_first"] = _argmax_first_jit
    return numba.njit(cache=False)(type(fn)(fn.__code__, g, fn.__name__))


def _guard_global_rng(fn):
    """Run an interpreted kernel on NumPy's global legacy generator, then restore it."""

    def wrapper(*args):
        saved = np.random.get_state()
        try:
            return fn(*args)
        finally:
            np.random.set_state(saved)

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


def get_paper_kernel(name: str, *, use_numba: bool | None = None):
    """The compiled kernel when Numba is available (and allowed), else the interpreted one."""
    if name not in _PY:
        raise KeyError(name)
    want = NUMBA_AVAILABLE if use_numba is None else (use_numba and NUMBA_AVAILABLE)
    if not want:
        fn = _PY[name]
        return _guard_global_rng(fn) if name in _USES_RNG else fn
    if name not in _JIT:  # pragma: no cover - requires numba
        _JIT[name] = _compile(name)
    return _JIT[name]
