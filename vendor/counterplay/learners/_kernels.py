"""Inner simulation loops, written once in plain Python and compiled with Numba when available.

All randomness is pre-drawn by the caller in chunks from a NumPy ``Generator``,
so the compiled and interpreted kernels consume identical random streams and
produce identical trajectories. Set ``COUNTERPLAY_NO_NUMBA=1`` to force the
interpreted kernels.

Conventions: ``p0[a0, a1]`` and ``p1[a0, a1]`` are stage payoffs; the next
state after ``(a0, a1)`` is ``a0 * m1 + a1``; greedy actions break ties toward
the lowest index.
"""

from __future__ import annotations

import math
import os

import numpy as np

__all__ = ["qlearning_run", "exp3_run", "actor_critic_run", "get_kernel", "NUMBA_AVAILABLE"]


def qlearning_run(
    p0, p1, q0, q1, g0, g1, learn0, learn1, fixed0, fixed1,
    explore_kind, eps0, beta, power, step_kind, alpha,
    visits, nupd0, nupd1, u_explore, u_action, delta,
    s, t0, stable, stable_target, rec_from, rec, rec_n,
):  # fmt: skip
    """Simultaneous Q-learning (or fixed play) for both players over one chunk.

    Returns ``(state, periods_run, stable, rec_n)``.
    """
    T = u_explore.shape[0]
    m0 = q0.shape[1]
    m1 = q1.shape[1]
    done = 0
    for k in range(T):
        t = t0 + k
        n_s = visits[s]
        # ---- actions
        if learn0 == 1:
            if explore_kind[0] == 0:
                eps = eps0[0] * math.exp(-beta[0] * t)
            else:
                eps = eps0[0] * (1.0 + n_s) ** (-power[0])
                if eps > 1.0:
                    eps = 1.0
            if u_explore[k, 0] < eps:
                a0 = u_action[k, 0]
            else:
                a0 = g0[s]
        else:
            a0 = fixed0[s]
        if learn1 == 1:
            if explore_kind[1] == 0:
                eps = eps0[1] * math.exp(-beta[1] * t)
            else:
                eps = eps0[1] * (1.0 + n_s) ** (-power[1])
                if eps > 1.0:
                    eps = 1.0
            if u_explore[k, 1] < eps:
                a1 = u_action[k, 1]
            else:
                a1 = g1[s]
        else:
            a1 = fixed1[s]
        visits[s] = n_s + 1
        s_next = a0 * m1 + a1
        r0 = p0[a0, a1]
        r1 = p1[a0, a1]
        changed = False
        # ---- updates
        if learn0 == 1:
            mx = q0[s_next, 0]
            for b in range(1, m0):
                if q0[s_next, b] > mx:
                    mx = q0[s_next, b]
            if step_kind[0] == 0:
                al = alpha[0]
            else:
                al = alpha[0] * (1.0 + nupd0[s, a0] / 1000.0) ** (-0.6)
            nupd0[s, a0] += 1
            q0[s, a0] = (1.0 - al) * q0[s, a0] + al * (r0 + delta * mx)
            best = 0
            bv = q0[s, 0]
            for b in range(1, m0):
                if q0[s, b] > bv:
                    bv = q0[s, b]
                    best = b
            if best != g0[s]:
                g0[s] = best
                changed = True
        if learn1 == 1:
            mx = q1[s_next, 0]
            for b in range(1, m1):
                if q1[s_next, b] > mx:
                    mx = q1[s_next, b]
            if step_kind[1] == 0:
                al = alpha[1]
            else:
                al = alpha[1] * (1.0 + nupd1[s, a1] / 1000.0) ** (-0.6)
            nupd1[s, a1] += 1
            q1[s, a1] = (1.0 - al) * q1[s, a1] + al * (r1 + delta * mx)
            best = 0
            bv = q1[s, 0]
            for b in range(1, m1):
                if q1[s, b] > bv:
                    bv = q1[s, b]
                    best = b
            if best != g1[s]:
                g1[s] = best
                changed = True
        if changed:
            stable = 0
        else:
            stable += 1
        if t >= rec_from:
            rec[0] += r0
            rec[1] += r1
            rec_n += 1
        s = s_next
        done = k + 1
        if stable_target > 0 and stable >= stable_target:
            break
    return s, done, stable, rec_n


def _sample_exp3(logw_row, gamma, u):
    """Sample from ``(1 − γ) softmax(logw) + γ/m``; returns ``(action, prob)``."""
    m = logw_row.shape[0]
    mx = logw_row[0]
    for b in range(1, m):
        if logw_row[b] > mx:
            mx = logw_row[b]
    z = 0.0
    for b in range(m):
        z += math.exp(logw_row[b] - mx)
    acc = 0.0
    chosen = m - 1
    prob = 0.0
    for b in range(m):
        pb = (1.0 - gamma) * math.exp(logw_row[b] - mx) / z + gamma / m
        acc += pb
        if u < acc:
            chosen = b
            prob = pb
            break
    if prob == 0.0:
        prob = (1.0 - gamma) * math.exp(logw_row[chosen] - mx) / z + gamma / m
    return chosen, prob


def exp3_run(
    p0, p1, w0, w1, learn0, learn1, fixed0, fixed1,
    eta, gamma, pmin, pspan, u_draw, s, t0, rec_from, rec, rec_n,
):  # fmt: skip
    """Contextual EXP3 (one bandit per state, stage-payoff feedback) or fixed play.

    ``w0``/``w1`` hold log-weights of shape ``(S, m)``. Rewards are rescaled to
    [0, 1] with ``(r − pmin) / pspan``. Returns ``(state, rec_n)``.
    """
    T = u_draw.shape[0]
    m1 = w1.shape[1]
    for k in range(T):
        t = t0 + k
        if learn0 == 1:
            a0, pr0 = _sample_exp3(w0[s], gamma[0], u_draw[k, 0])
        else:
            a0 = fixed0[s]
            pr0 = 1.0
        if learn1 == 1:
            a1, pr1 = _sample_exp3(w1[s], gamma[1], u_draw[k, 1])
        else:
            a1 = fixed1[s]
            pr1 = 1.0
        r0 = p0[a0, a1]
        r1 = p1[a0, a1]
        if learn0 == 1:
            w0[s, a0] += eta[0] * ((r0 - pmin[0]) / pspan[0]) / pr0
        if learn1 == 1:
            w1[s, a1] += eta[1] * ((r1 - pmin[1]) / pspan[1]) / pr1
        if t >= rec_from:
            rec[0] += r0
            rec[1] += r1
            rec_n += 1
        s = a0 * m1 + a1
    return s, rec_n


def actor_critic_run(
    p0, p1, h0, h1, v0, v1, learn0, learn1, fixed0, fixed1,
    alpha_c, alpha_a, tau0, beta, tau_min, exact_score, u_draw, delta,
    s, t0, rec_from, rec, rec_n,
):  # fmt: skip
    """Tabular softmax actor-critic with a state-value critic and decaying temperature.

    Policy ``π(·|s) = softmax(h[s] / τ_t)`` with ``τ_t = max(τ₀ e^{−βt}, τ_min)``.
    Critic: ``v[s] += α_c δ_t``. Actor: ``h[s, b] += α_a δ_t (1{b = a} − π_b)``,
    times ``1/τ_t`` when ``exact_score`` is set. Returns ``(state, rec_n)``.
    """
    T = u_draw.shape[0]
    m0 = h0.shape[1]
    m1 = h1.shape[1]
    for k in range(T):
        t = t0 + k
        # player 0
        if learn0 == 1:
            tau = tau0[0] * math.exp(-beta[0] * t)
            if tau < tau_min[0]:
                tau = tau_min[0]
            mx = h0[s, 0]
            for b in range(1, m0):
                if h0[s, b] > mx:
                    mx = h0[s, b]
            z = 0.0
            for b in range(m0):
                z += math.exp((h0[s, b] - mx) / tau)
            acc = 0.0
            a0 = m0 - 1
            for b in range(m0):
                acc += math.exp((h0[s, b] - mx) / tau) / z
                if u_draw[k, 0] < acc:
                    a0 = b
                    break
        else:
            a0 = fixed0[s]
            tau = 1.0
            z = 1.0
            mx = 0.0
        tau_p0 = tau
        z0 = z
        mx0 = mx
        # player 1
        if learn1 == 1:
            tau = tau0[1] * math.exp(-beta[1] * t)
            if tau < tau_min[1]:
                tau = tau_min[1]
            mx = h1[s, 0]
            for b in range(1, m1):
                if h1[s, b] > mx:
                    mx = h1[s, b]
            z = 0.0
            for b in range(m1):
                z += math.exp((h1[s, b] - mx) / tau)
            acc = 0.0
            a1 = m1 - 1
            for b in range(m1):
                acc += math.exp((h1[s, b] - mx) / tau) / z
                if u_draw[k, 1] < acc:
                    a1 = b
                    break
        else:
            a1 = fixed1[s]
            tau = 1.0
            z = 1.0
            mx = 0.0
        tau_p1 = tau
        z1 = z
        mx1 = mx
        s_next = a0 * m1 + a1
        r0 = p0[a0, a1]
        r1 = p1[a0, a1]
        if learn0 == 1:
            d = r0 + delta * v0[s_next] - v0[s]
            v0[s] += alpha_c[0] * d
            scale = 1.0 / tau_p0 if exact_score[0] == 1 else 1.0
            pis = np.empty(m0)
            for b in range(m0):
                pis[b] = math.exp((h0[s, b] - mx0) / tau_p0) / z0
            for b in range(m0):
                ind = 1.0 if b == a0 else 0.0
                h0[s, b] += alpha_a[0] * d * (ind - pis[b]) * scale
        if learn1 == 1:
            d = r1 + delta * v1[s_next] - v1[s]
            v1[s] += alpha_c[1] * d
            scale = 1.0 / tau_p1 if exact_score[1] == 1 else 1.0
            pis = np.empty(m1)
            for b in range(m1):
                pis[b] = math.exp((h1[s, b] - mx1) / tau_p1) / z1
            for b in range(m1):
                ind = 1.0 if b == a1 else 0.0
                h1[s, b] += alpha_a[1] * d * (ind - pis[b]) * scale
        if t >= rec_from:
            rec[0] += r0
            rec[1] += r1
            rec_n += 1
        s = s_next
    return s, rec_n


_PY_KERNELS = {
    "qlearning": qlearning_run,
    "exp3": exp3_run,
    "actor_critic": actor_critic_run,
}

try:  # pragma: no cover - depends on the environment
    if os.environ.get("COUNTERPLAY_NO_NUMBA", "0") == "1":
        raise ImportError
    import numba

    NUMBA_AVAILABLE = True
    _sample_exp3_jit = numba.njit(cache=True)(_sample_exp3)
    _JIT = {}
except Exception:  # noqa: BLE001
    NUMBA_AVAILABLE = False
    _JIT = None


def _compile(name: str):  # pragma: no cover - requires numba
    import numba

    if name == "exp3":
        g = dict(exp3_run.__globals__)
        g["_sample_exp3"] = _sample_exp3_jit
        fn = type(exp3_run)(exp3_run.__code__, g, "exp3_run")
        return numba.njit(cache=False)(fn)
    if name == "actor_critic":
        return numba.njit(cache=True)(actor_critic_run)
    return numba.njit(cache=True)(qlearning_run)


def get_kernel(name: str, *, use_numba: bool | None = None):
    """Return the compiled kernel when Numba is available (and allowed), else the Python one."""
    if name not in _PY_KERNELS:
        raise KeyError(name)
    want = NUMBA_AVAILABLE if use_numba is None else (use_numba and NUMBA_AVAILABLE)
    if not want:
        return _PY_KERNELS[name]
    if name not in _JIT:  # pragma: no cover - requires numba
        _JIT[name] = _compile(name)
    return _JIT[name]
