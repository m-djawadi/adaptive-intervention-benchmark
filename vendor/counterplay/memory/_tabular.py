"""The paper's two Q-learning loops for ``k`` periods of memory.

:func:`run_session_k` and :func:`live_rival_k` are :func:`counterplay.paper._kernels.run_session`
and ``live_rival`` with the state ``a1 * m + a2`` replaced by ``(a1 * m + a2) * P + s // m²``
(see :mod:`counterplay.memory.market`). Random numbers are drawn in the same order from the
same legacy Mersenne Twister, so at ``k = 1`` (``P = 1``, ``S = m²``) both loops are the
paper's, draw for draw and bit for bit.
"""

from __future__ import annotations

import math
import os

import numpy as np

from ..paper._kernels import RM_N0, RM_POW

__all__ = ["run_session_k", "live_rival_k", "live_rival_kx", "co_learn_k", "get_memory_kernel"]


def _argmax_first(row, m):
    best = row[0]
    arg = 0
    for j in range(1, m):
        if row[j] > best:
            best = row[j]
            arg = j
    return arg


def run_session_k(seed, alpha, beta, delta, PI1, PI2, Q1, Q2, m, P, S, conv_periods, max_periods):
    """One learning session with k-period memory. Q1 and Q2 change in place.

    Returns ``(final state, periods, converged)``.
    """
    np.random.seed(seed)
    m2 = m * m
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
        s_next = (a1 * m + a2) * P + s // m2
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


def live_rival_k(
    seed, Q, g_fixed, alpha0, delta, eps0, beta, explore, step, pw, PI1, PI2, m, P, S, s, T, tail
):
    """Firm 1 plays ``g_fixed``; firm 2 keeps Q-learning, with k-period memory.

    Arguments and returns as in the paper's ``live_rival``: firm 1's and firm 2's average
    profit over the last ``tail`` periods, the final state, the number of exploration
    moves, the period of the last greedy change and the exploration moves in the tail.
    """
    np.random.seed(seed)
    m2 = m * m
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
        s_next = (a1 * m + a2) * P + s // m2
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


def live_rival_kx(
    seed, Q, g_fixed, alpha0, delta, eps0, beta, explore, step, pw, PI1, PI2, m, P, S, s, T, tail,
    delay, refresh, edges, cum1,
):  # fmt: skip
    """:func:`live_rival_k` with two changes to the rival's timing and a record of firm 1's profit.

    For the first ``delay`` periods firm 2 plays its greedy policy without exploring or
    updating; afterwards it follows the rule with the rule's clock started at ``delay``.
    With ``refresh > 1`` it keeps updating its table every period but acts on a greedy policy
    refreshed from the table only every ``refresh`` periods (counted from ``delay``).
    ``cum1[j]`` receives firm 1's total profit over the first ``edges[j]`` periods, and the
    last return value is firm 1's discounted profit sum. With ``delay = 0`` and
    ``refresh <= 1`` the random numbers, the play and the first six returns are those of
    :func:`live_rival_k`, bit for bit.
    """
    np.random.seed(seed)
    m2 = m * m
    g = np.empty(S, np.int64)
    for i in range(S):
        g[i] = _argmax_first(Q[i], m)
    g_act = g.copy()
    Ns = np.zeros(S, np.int64)
    Nsa = np.zeros((S, m), np.int64)
    u1 = 0.0
    u2 = 0.0
    run1 = 0.0
    disc1 = 0.0
    dfac = 1.0
    j = 0
    n_edges = edges.shape[0]
    n_exp = 0
    n_exp_tail = 0
    last_change = -1
    for t in range(T):
        a1 = g_fixed[s]
        if t < delay:
            a2 = g_act[s]
            s_next = (a1 * m + a2) * P + s // m2
        else:
            tau = t - delay
            if refresh > 1 and tau % refresh == 0:
                for i in range(S):
                    g_act[i] = g[i]
            if explore == 0:
                eps = eps0 * math.exp(-beta * tau)
            elif explore == 1:
                eps = eps0 / (1.0 + beta * tau)
            else:
                eps = eps0 / (1.0 + Ns[s]) ** pw
                if eps > 1.0:
                    eps = 1.0
            if eps > 0.0 and np.random.random() < eps:
                a2 = np.random.randint(m)
                n_exp += 1
                if t >= T - tail:
                    n_exp_tail += 1
            elif refresh > 1:
                a2 = g_act[s]
            else:
                a2 = g[s]
            s_next = (a1 * m + a2) * P + s // m2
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
        p1 = PI1[a1, a2]
        if t >= T - tail:
            u1 += p1
            u2 += PI2[a1, a2]
        run1 += p1
        if (
            dfac > 1e-300
        ):  # below this the factor would stick at the smallest subnormal, which is slow
            disc1 += dfac * p1
            dfac *= delta
        while j < n_edges and edges[j] == t + 1:
            cum1[j] = run1
            j += 1
        s = s_next
    return u1 / tail, u2 / tail, s, n_exp, last_change, n_exp_tail, disc1


def co_learn_k(seed, Q1, Q2, alpha, delta, eps0, beta, PI1, PI2, m, P, S, s, T):
    """Both firms keep Q-learning from their tables for ``T`` periods; Q1 and Q2 change in place.

    Exploration ``eps0 * exp(-beta * t)`` for both firms, drawn in the order of
    :func:`run_session_k`. Returns the final state.
    """
    np.random.seed(seed)
    m2 = m * m
    g1 = np.empty(S, np.int64)
    g2 = np.empty(S, np.int64)
    for i in range(S):
        g1[i] = _argmax_first(Q1[i], m)
        g2[i] = _argmax_first(Q2[i], m)
    for t in range(T):
        eps = eps0 * math.exp(-beta * t)
        a1 = np.random.randint(m) if np.random.random() < eps else g1[s]
        a2 = np.random.randint(m) if np.random.random() < eps else g2[s]
        s_next = (a1 * m + a2) * P + s // m2
        Q1[s, a1] += alpha * (PI1[a1, a2] + delta * Q1[s_next, g1[s_next]] - Q1[s, a1])
        Q2[s, a2] += alpha * (PI2[a1, a2] + delta * Q2[s_next, g2[s_next]] - Q2[s, a2])
        g1[s] = _argmax_first(Q1[s], m)
        g2[s] = _argmax_first(Q2[s], m)
        s = s_next
    return s


_PY = {
    "run_session_k": run_session_k,
    "live_rival_k": live_rival_k,
    "live_rival_kx": live_rival_kx,
    "co_learn_k": co_learn_k,
}
_JIT: dict = {}


def _numba_ok() -> bool:
    if os.environ.get("COUNTERPLAY_NO_NUMBA", "0") == "1":
        return False
    try:
        import numba  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def _guard_global_rng(fn):
    def wrapper(*args):
        saved = np.random.get_state()
        try:
            return fn(*args)
        finally:
            np.random.set_state(saved)

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


def get_memory_kernel(name: str, *, use_numba: bool | None = None):
    """The compiled loop when Numba is available (and allowed), else the interpreted one."""
    if name not in _PY:
        raise KeyError(name)
    want = _numba_ok() if use_numba is None else (use_numba and _numba_ok())
    if not want:
        return _guard_global_rng(_PY[name])
    if name not in _JIT:  # pragma: no cover - requires numba
        import numba

        argmax = numba.njit(cache=False)(_argmax_first)
        fn = _PY[name]
        g = dict(fn.__globals__)
        g["_argmax_first"] = argmax
        _JIT[name] = numba.njit(cache=False)(type(fn)(fn.__code__, g, fn.__name__))
    return _JIT[name]
