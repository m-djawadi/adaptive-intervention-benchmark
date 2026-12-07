#!/usr/bin/env python3
"""Decisive Head-to-Head Benchmark:
Distributionally Robust Mixture / Minimax Selection & Continuous Online Controllers
vs. Budgeted Probes Across Independent Opponent Families and Horizons H in {2k, 5k, 20k, 200k}.

Tests every baseline under equal information and interaction budgets:
  Strict Black-Box (zero g2, zero PI2):
    - always_keep                : status quo (0.000)
    - random_pick                : uniform random draw from M_firm
    - passive_log_frozen_br      : empirical rival fit from passive logs + DP BR (B = 0)
    - seq_halving_b1000          : Sequential Halving + 2nd-half Student-t LCB gate (B = 1,000)
    - online_sliding_ucb         : continuous 250-period sliding-window UCB over M_firm (never freezes)
    - online_exp3                : continuous adversarial EXP3 over M_firm (never freezes)
    - online_q_relearner         : continuous tabular Q-relearning from Q1 (never freezes)

  Structural-Demand (PI2 known, ZERO g2):
    - robust_mixture_50_50_b0    : 50/50 mixture of passive-frozen and follower forecasts (B = 0)
    - robust_minimax_b0          : worst-case min(passive-frozen, follower) over M_firm (B = 0)
    - pi2_twostage_probe_b1000   : reference-free shift + empirical verification probe (B = 1,000)

Evaluated across 6 opponent families (including 4 independent non-Q-learning algorithms):
  1. stationary_eps005           : fixed g2 with 5% tremble
  2. fictitious_play             : smoothed empirical Fictitious Play (Brown 1951)
  3. logit_qre_inertia           : dynamic logit Quantal-Response Equilibrium with inertia
  4. wolf_phc                    : Win-or-Learn-Fast Policy Hill Climbing (Bowling & Veloso 2002)
  5. reinforce_pg                : tabular REINFORCE policy gradient with baseline (Williams 1992)
  6. delayed_q_d2000             : D = 2,000 delayed Q-learner (adversarial blind-spot stress test)

Outputs:
  - counterplay/results/benchmark/decisive_robust_vs_probe.json
  - counterplay/results/benchmark/decisive_robust_vs_probe.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np

HERE = Path(__file__).resolve().parent
BENCH_ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import candidate_sources as cs  # noqa: E402
from counterplay.paper.market import PAPER_DEFAULTS  # noqa: E402
from stats_utils import boot_ci, parse_seed_range  # noqa: E402


def _build_firm_menu_only(mk, PI1: np.ndarray, m: int, S: int, g1: np.ndarray, Q1: np.ndarray, seed: int):
    """Strictly black-box menu construction (ZERO g2 access)."""
    opp_last = mk.last_rival.copy()
    own_myopic = np.argmax(PI1[:, opp_last], axis=0).astype(np.int64)
    h_match = opp_last.copy()
    h_u1 = np.maximum(opp_last - 1, 0).astype(np.int64)
    h_u2 = np.maximum(opp_last - 2, 0).astype(np.int64)
    h_clow = np.full(S, mk.const_low, dtype=np.int64)
    h_chigh = np.full(S, mk.const_high, dtype=np.int64)
    q1_soft_noise = np.argmax(Q1 + np.random.default_rng(seed + 91).normal(0.0, 0.02, Q1.shape), axis=1).astype(np.int64)
    return [g1, own_myopic, h_match, h_u1, h_u2, h_clow, h_chigh, q1_soft_noise]


def _build_firm_menu_and_passive_est(mk, PI1: np.ndarray, m: int, S: int, g1: np.ndarray, g2: np.ndarray, Q1: np.ndarray, s0: int, seed: int):
    menu_list = _build_firm_menu_only(mk, PI1, m, S, g1, Q1, seed)
    opp_last = mk.last_rival.copy()
    rng_log = np.random.default_rng(seed + 404)
    hat_g2 = opp_last.copy()
    cur_s = s0
    for _ in range(2_000):
        a1_p = int(g1[cur_s])
        a2_p = int(rng_log.integers(m)) if rng_log.random() < 0.02 else int(g2[cur_s])
        hat_g2[cur_s] = a2_p
        cur_s = a1_p * m + a2_p
    h_passive_br = np.ascontiguousarray(mk.br(0, hat_g2), dtype=np.int64)
    return menu_list, hat_g2, h_passive_br

OUT_JSON = BENCH_ROOT / "results" / "decisive_robust_vs_probe.json"
OUT_MD = BENCH_ROOT / "results" / "decisive_robust_vs_probe.md"

HORIZONS = (2_000, 5_000, 20_000, 200_000)
RIVAL_TYPES = (
    (0, "stationary_eps005"),
    (1, "fictitious_play"),
    (2, "logit_qre_inertia"),
    (3, "wolf_phc"),
    (4, "reinforce_pg"),
    (5, "delayed_q_d2000"),
)


@nb.njit(cache=True)
def _argmax_1d(arr: np.ndarray) -> int:
    best = 0
    bv = arr[0]
    for i in range(1, arr.shape[0]):
        if arr[i] > bv:
            bv = arr[i]
            best = i
    return best


@nb.njit(cache=True)
def _sample_probs(probs: np.ndarray) -> int:
    u = np.random.random()
    acc = 0.0
    for i in range(probs.shape[0]):
        acc += probs[i]
        if u <= acc:
            return i
    return probs.shape[0] - 1


@nb.njit(cache=True)
def _init_rival_state(Q2_init: np.ndarray, g2_ref: np.ndarray, m: int, S: int, rtype: int):
    # rtype: 0=stationary, 1=fictitious_play, 2=logit_qre, 3=wolf_phc, 4=reinforce, 5=delayed_q
    Q = Q2_init.copy()
    pi_r = np.zeros((S, m), dtype=np.float64)
    pi_avg = np.zeros((S, m), dtype=np.float64)
    opp_counts = np.ones((S, m), dtype=np.float64)
    logits = np.zeros((S, m), dtype=np.float64)
    for s in range(S):
        g = int(g2_ref[s])
        for a in range(m):
            pi_r[s, a] = 0.95 if a == g else 0.05 / (m - 1)
            pi_avg[s, a] = pi_r[s, a]
            logits[s, a] = 3.0 if a == g else 0.0
    baseline = np.zeros(S, dtype=np.float64)
    return Q, pi_r, pi_avg, opp_counts, logits, baseline


@nb.njit(cache=True)
def _step_independent_rival(
    rtype: int,
    t: int,
    st: int,
    a1: int,
    m: int,
    PI2: np.ndarray,
    delta: float,
    g2_ref: np.ndarray,
    Q: np.ndarray,
    pi_r: np.ndarray,
    pi_avg: np.ndarray,
    opp_counts: np.ndarray,
    logits: np.ndarray,
    baseline: np.ndarray,
    delay_D: int,
) -> int:
    # Select rival action
    if rtype == 0:  # stationary_eps005
        if np.random.random() < 0.05:
            a2 = np.random.randint(0, m)
        else:
            a2 = int(g2_ref[st])
    elif rtype == 1:  # fictitious_play (smoothed empirical best response)
        if t < 50:
            a2 = int(g2_ref[st]) if np.random.random() >= 0.05 else np.random.randint(0, m)
        else:
            row_c = opp_counts[st]
            tot_c = 0.0
            for j in range(m):
                tot_c += row_c[j]
            ev = np.empty(m, dtype=np.float64)
            mx = -1e18
            for a2_cand in range(m):
                s_val = 0.0
                for a1_opp in range(m):
                    s_val += (row_c[a1_opp] / tot_c) * PI2[a1_opp, a2_cand]
                ev[a2_cand] = s_val
                if s_val > mx:
                    mx = s_val
            probs = np.empty(m, dtype=np.float64)
            ps = 0.0
            for j in range(m):
                probs[j] = math.exp((ev[j] - mx) / 0.02)
                ps += probs[j]
            for j in range(m):
                probs[j] /= ps
            a2 = _sample_probs(probs)
        for j in range(m):
            opp_counts[st, j] *= 0.99
        opp_counts[st, a1] += 1.0
    elif rtype == 2:  # logit_qre_inertia
        a2 = _sample_probs(pi_r[st])
        # Update toward myopic logit QRE given firm 1's realized action a1
        mx = -1e18
        for j in range(m):
            if PI2[a1, j] > mx:
                mx = PI2[a1, j]
        qre = np.empty(m, dtype=np.float64)
        qs = 0.0
        for j in range(m):
            qre[j] = math.exp((PI2[a1, j] - mx) / 0.025)
            qs += qre[j]
        for j in range(m):
            qre[j] /= qs
            pi_r[st, j] = 0.85 * pi_r[st, j] + 0.15 * qre[j]
    elif rtype == 3:  # wolf_phc
        a2 = _sample_probs(pi_r[st])
        r2 = PI2[a1, a2]
        nxt = a1 * m + a2
        bnq = Q[nxt, _argmax_1d(Q[nxt])]
        Q[st, a2] += 0.15 * (r2 + delta * bnq - Q[st, a2])
        for j in range(m):
            pi_avg[st, j] += (pi_r[st, j] - pi_avg[st, j]) / (t + 2.0)
        v_cur = 0.0
        v_avg = 0.0
        for j in range(m):
            v_cur += pi_r[st, j] * Q[st, j]
            v_avg += pi_avg[st, j] * Q[st, j]
        step_p = 0.002 if v_cur >= v_avg else 0.008
        best_a = _argmax_1d(Q[st])
        for j in range(m):
            targ = 1.0 if j == best_a else 0.0
            pi_r[st, j] += step_p * (targ - pi_r[st, j])
            if pi_r[st, j] < 0.005:
                pi_r[st, j] = 0.005
        ps = 0.0
        for j in range(m):
            ps += pi_r[st, j]
        for j in range(m):
            pi_r[st, j] /= ps
    elif rtype == 4:  # reinforce_pg
        row_l = logits[st]
        mx = row_l[_argmax_1d(row_l)]
        probs = np.empty(m, dtype=np.float64)
        ps = 0.0
        for j in range(m):
            probs[j] = math.exp(row_l[j] - mx)
            ps += probs[j]
        for j in range(m):
            probs[j] = 0.98 * (probs[j] / ps) + 0.02 / m
        a2 = _sample_probs(probs)
        r2 = PI2[a1, a2]
        adv = r2 - baseline[st]
        baseline[st] += 0.05 * adv
        for j in range(m):
            grad = (1.0 if j == a2 else 0.0) - probs[j]
            logits[st, j] += 0.08 * adv * grad
    else:  # delayed_q_d2000
        if t < delay_D:
            a2 = np.random.randint(0, m) if np.random.random() < 0.05 else int(g2_ref[st])
        else:
            if np.random.random() < 0.05:
                a2 = np.random.randint(0, m)
            else:
                a2 = _argmax_1d(Q[st])
            r2 = PI2[a1, a2]
            nxt = a1 * m + a2
            bnq = Q[nxt, _argmax_1d(Q[nxt])]
            Q[st, a2] += 0.15 * (r2 + delta * bnq - Q[st, a2])
    return a2


@nb.njit(cache=True)
def _eval_fixed_policy_horizons(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    pol1: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    edges: np.ndarray,
    seed: int,
    delay_D: int = 2000,
) -> np.ndarray:
    np.random.seed(seed)
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    n_edges = edges.shape[0]
    out = np.zeros(n_edges, dtype=np.float64)
    e_idx = 0
    max_H = int(edges[n_edges - 1])
    for t in range(max_H):
        a1 = int(pol1[st])
        a2 = _step_independent_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        tot1 += PI1[a1, a2]
        st = a1 * m + a2
        if t + 1 == int(edges[e_idx]):
            out[e_idx] = tot1 / float(t + 1)
            e_idx += 1
    return out


@nb.njit(cache=True)
def _eval_seq_halving_horizons(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    menu: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    edges: np.ndarray,
    seed: int,
    delay_D: int = 2000,
) -> np.ndarray:
    np.random.seed(seed)
    K = menu.shape[0]
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    n_edges = edges.shape[0]
    out = np.zeros(n_edges, dtype=np.float64)
    e_idx = 0
    max_H = int(edges[n_edges - 1])

    # 200p incumbent baseline + 800p Sequential Halving over K=8 arms (rounds: 8->4->2->1)
    inc_vals = np.zeros(200, dtype=np.float64)
    for t in range(200):
        a1 = int(menu[0, st])
        a2 = _step_independent_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        r1 = PI1[a1, a2]
        inc_vals[t] = r1
        tot1 += r1
        st = a1 * m + a2

    inc_mean = np.mean(inc_vals)
    active = np.arange(K)
    t_cur = 200
    per_round = 266  # 3 rounds * ~266 = 798 -> total ~998 steps
    best_arm = 0
    best_second_vals = np.zeros(200, dtype=np.float64)
    best_second_n = 0

    for _rnd in range(3):
        n_a = active.shape[0]
        per_arm = max(1, per_round // n_a)
        scores = np.zeros(n_a, dtype=np.float64)
        for i_a in range(n_a):
            arm = active[i_a]
            acc = 0.0
            for j_s in range(per_arm):
                a1 = int(menu[arm, st])
                a2 = _step_independent_rival(
                    rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
                )
                r1 = PI1[a1, a2]
                acc += r1
                tot1 += r1
                if _rnd == 2 and i_a == 0 and j_s < 200:
                    best_second_vals[j_s] = r1
                    best_second_n = j_s + 1
                st = a1 * m + a2
                t_cur += 1
            scores[i_a] = acc / float(per_arm)
        order = np.argsort(scores)[::-1]
        keep_n = max(1, n_a // 2)
        active = active[order[:keep_n]]

    best_arm = int(active[0])
    # Conservative Student-t LCB check vs incumbent
    if best_arm != 0 and best_second_n >= 20:
        b_mean = np.mean(best_second_vals[:best_second_n])
        b_std = np.std(best_second_vals[:best_second_n])
        se = b_std / math.sqrt(float(best_second_n))
        deploy_arm = best_arm if (b_mean - 1.65 * se > inc_mean + 0.005) else 0
    else:
        deploy_arm = 0

    for t in range(t_cur, max_H):
        a1 = int(menu[deploy_arm, st])
        a2 = _step_independent_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        tot1 += PI1[a1, a2]
        st = a1 * m + a2
        if t + 1 == int(edges[e_idx]):
            out[e_idx] = tot1 / float(t + 1)
            e_idx += 1
    return out


@nb.njit(cache=True)
def _eval_online_ucb_horizons(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    menu: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    edges: np.ndarray,
    seed: int,
    delay_D: int = 2000,
) -> np.ndarray:
    np.random.seed(seed)
    K = menu.shape[0]
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    n_edges = edges.shape[0]
    out = np.zeros(n_edges, dtype=np.float64)
    e_idx = 0
    max_H = int(edges[n_edges - 1])

    ep_len = 250
    win = 20
    hist = np.zeros((K, win), dtype=np.float64)
    counts = np.zeros(K, dtype=np.int64)
    r_min = float(np.min(PI1))
    r_span = max(float(np.max(PI1)) - r_min, 1e-6)

    n_eps = max_H // ep_len
    t_glob = 0
    for ep in range(n_eps):
        if ep < K:
            arm = ep
        else:
            best_ucb = -1e18
            arm = 0
            log_n = math.log(float(min(ep, K * win)))
            for k in range(K):
                n_k = min(counts[k], win)
                mu_k = np.mean(hist[k, :n_k])
                ucb = mu_k + 0.35 * math.sqrt(2.0 * log_n / float(n_k))
                if ucb > best_ucb:
                    best_ucb = ucb
                    arm = k
        acc = 0.0
        for _ in range(ep_len):
            a1 = int(menu[arm, st])
            a2 = _step_independent_rival(
                rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_glob += 1
            if e_idx < n_edges and t_glob == int(edges[e_idx]):
                out[e_idx] = tot1 / float(t_glob)
                e_idx += 1
        idx = counts[arm] % win
        hist[arm, idx] = acc / float(ep_len)
        counts[arm] += 1
    return out


@nb.njit(cache=True)
def _eval_online_exp3_horizons(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    menu: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    edges: np.ndarray,
    seed: int,
    delay_D: int = 2000,
) -> np.ndarray:
    np.random.seed(seed)
    K = menu.shape[0]
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    n_edges = edges.shape[0]
    out = np.zeros(n_edges, dtype=np.float64)
    e_idx = 0
    max_H = int(edges[n_edges - 1])

    ep_len = 250
    gamma = 0.08
    w = np.ones(K, dtype=np.float64)
    r_min = float(np.min(PI1))
    r_span = max(float(np.max(PI1)) - r_min, 1e-6)

    n_eps = max_H // ep_len
    t_glob = 0
    for _ep in range(n_eps):
        ws = np.sum(w)
        probs = np.empty(K, dtype=np.float64)
        for k in range(K):
            probs[k] = (1.0 - gamma) * (w[k] / ws) + gamma / float(K)
        arm = _sample_probs(probs)
        acc = 0.0
        for _ in range(ep_len):
            a1 = int(menu[arm, st])
            a2 = _step_independent_rival(
                rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_glob += 1
            if e_idx < n_edges and t_glob == int(edges[e_idx]):
                out[e_idx] = tot1 / float(t_glob)
                e_idx += 1
        rew = acc / float(ep_len)
        est = rew / probs[arm]
        w[arm] *= math.exp(gamma * est / float(K))
        mxw = np.max(w)
        if mxw > 1e6:
            w /= mxw
    return out


@nb.njit(cache=True)
def _eval_online_q_relearn_horizons(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    Q1_init: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    edges: np.ndarray,
    seed: int,
    delay_D: int = 2000,
) -> np.ndarray:
    np.random.seed(seed)
    Q1 = Q1_init.copy()
    Q2, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    n_edges = edges.shape[0]
    out = np.zeros(n_edges, dtype=np.float64)
    e_idx = 0
    max_H = int(edges[n_edges - 1])
    for t in range(max_H):
        eps1 = 0.05 * math.exp(-1e-5 * float(t))
        a1 = np.random.randint(0, m) if np.random.random() < eps1 else _argmax_1d(Q1[st])
        a2 = _step_independent_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q2, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        r1 = PI1[a1, a2]
        tot1 += r1
        nxt = a1 * m + a2
        Q1[st, a1] += 0.15 * (r1 + delta * Q1[nxt, _argmax_1d(Q1[nxt])] - Q1[st, a1])
        st = nxt
        if t + 1 == int(edges[e_idx]):
            out[e_idx] = tot1 / float(t + 1)
            e_idx += 1
    return out


@nb.njit(cache=True)
def _eval_pi2_twostage_probe_horizons(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    menu: np.ndarray,
    idx_fz: int,
    idx_fl: int,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    edges: np.ndarray,
    seed: int,
    delay_D: int = 2000,
) -> np.ndarray:
    """Probes passive-frozen pick vs. follower/mixture pick (B=1,000 total, ZERO g2!)."""
    np.random.seed(seed)
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    n_edges = edges.shape[0]
    out = np.zeros(n_edges, dtype=np.float64)
    e_idx = 0
    max_H = int(edges[n_edges - 1])

    # Stage 0 (200p): measure incumbent
    u_inc = 0.0
    for t in range(200):
        a1 = int(menu[0, st])
        a2 = _step_independent_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        r1 = PI1[a1, a2]
        u_inc += r1
        tot1 += r1
        st = a1 * m + a2
    u_inc /= 200.0

    # Stage 1 (400p): probe idx_fz, split early/late rival action shift
    first_act = np.full(S, -1, dtype=np.int64)
    shifts = 0
    u_fz_late = 0.0
    for t in range(400):
        a1 = int(menu[idx_fz, st])
        a2 = _step_independent_rival(
            rtype, 200 + t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        if t < 150 and first_act[st] == -1:
            first_act[st] = a2
        elif t >= 150 and first_act[st] != -1 and a2 != first_act[st]:
            shifts += 1
        r1 = PI1[a1, a2]
        if t >= 200:
            u_fz_late += r1
        tot1 += r1
        st = a1 * m + a2
    u_fz_late /= 200.0

    if shifts < 4 and u_fz_late >= u_inc + 0.01:
        deploy_arm = idx_fz
        t_cur = 600
    else:
        # Stage 2 (400p): probe idx_fl and verify 2nd-half empirical gain
        u_fl_late = 0.0
        for t in range(400):
            a1 = int(menu[idx_fl, st])
            a2 = _step_independent_rival(
                rtype, 600 + t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
            )
            r1 = PI1[a1, a2]
            if t >= 200:
                u_fl_late += r1
            tot1 += r1
            st = a1 * m + a2
        u_fl_late /= 200.0
        deploy_arm = idx_fl if u_fl_late >= u_inc + 0.015 else 0
        t_cur = 1000

    for t in range(t_cur, max_H):
        a1 = int(menu[deploy_arm, st])
        a2 = _step_independent_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        tot1 += PI1[a1, a2]
        st = a1 * m + a2
        if t + 1 == int(edges[e_idx]):
            out[e_idx] = tot1 / float(t + 1)
            e_idx += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="700-749", help="Held-out session seeds (default: 700-749)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test on 4 seeds")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    seeds = parse_seed_range("700-703" if args.smoke else args.seeds)
    mk = cs.TabularMarket(15)
    mm = mk.mm
    PI1, PI2 = mm.PI1, mm.PI2
    m, S, delta = mk.m, mk.S, float(mm.delta)
    edges = np.array(HORIZONS, dtype=np.int64)

    methods = [
        "always_keep",
        "random_pick",
        "passive_log_frozen_br",
        "seq_halving_b1000",
        "online_sliding_ucb",
        "online_exp3",
        "online_q_relearner",
        "robust_mixture_50_50_b0",
        "robust_minimax_b0",
        "pi2_twostage_probe_b1000",
    ]
    # Store gains over always_keep: gains[method][rtype_name][h_idx] -> list of (seed, val)
    gains = {m_name: {rt_name: [[] for _ in HORIZONS] for _, rt_name in RIVAL_TYPES} for m_name in methods}

    for idx_s, seed in enumerate(seeds):
        sess = mk.train(seed)
        if not sess.converged:
            continue
        g1 = np.ascontiguousarray(sess.g1, dtype=np.int64)
        g2 = np.ascontiguousarray(sess.g2, dtype=np.int64)
        Q1 = np.ascontiguousarray(sess.q[0], dtype=np.float64)
        Q2 = np.ascontiguousarray(sess.q[1], dtype=np.float64)
        s0 = int(sess.s0)

        # Build zero-g2 / zero-PI2 passive-log menu M_firm (8 policies)
        menu_list, hat_g2, h_passive_br = _build_firm_menu_and_passive_est(mk, PI1, m, S, g1, g2, Q1, s0, seed)
        menu_arr = np.ascontiguousarray(np.stack(menu_list), dtype=np.int64)

        # Zero-g2 passive frozen scores (uses PI1 + hat_g2 only)
        fc_hat = cs.Forecaster(mk, g1, hat_g2, s0)
        fz_hat_scores = np.array([float(fc_hat(pol)[0]) for pol in menu_list])

        # Structural PI2-aware scores (ZERO g2!): follower + mixture + minimax
        fl_scores = np.array([float(fc_hat(pol)[1]) for pol in menu_list])
        mix_scores = 0.5 * fz_hat_scores + 0.5 * fl_scores
        mmx_scores = np.minimum(fz_hat_scores, fl_scores)
        idx_fz_in_menu = int(np.argmax(fz_hat_scores)) if np.max(fz_hat_scores) > 0.01 else 0
        idx_mix = int(np.argmax(mix_scores)) if np.max(mix_scores) > 0.01 else 0
        idx_mmx = int(np.argmax(mmx_scores)) if np.max(mmx_scores) > 0.01 else 0
        idx_fl = int(np.argmax(fl_scores)) if np.max(fl_scores) > 0.01 else 0

        rng_rand = np.random.default_rng(seed * 97 + 11)
        idx_rand = int(rng_rand.integers(0, len(menu_list)))

        for rt_id, rt_name in RIVAL_TYPES:
            bseed = 97_000_000 + seed * 101 + rt_id * 17
            u_keep = _eval_fixed_policy_horizons(PI1, PI2, m, S, delta, rt_id, menu_arr[0], Q2, g2, s0, edges, bseed)

            u_map = {
                "always_keep": u_keep,
                "random_pick": _eval_fixed_policy_horizons(PI1, PI2, m, S, delta, rt_id, menu_arr[idx_rand], Q2, g2, s0, edges, bseed),
                "passive_log_frozen_br": _eval_fixed_policy_horizons(PI1, PI2, m, S, delta, rt_id, h_passive_br, Q2, g2, s0, edges, bseed),
                "seq_halving_b1000": _eval_seq_halving_horizons(PI1, PI2, m, S, delta, rt_id, menu_arr, Q2, g2, s0, edges, bseed),
                "online_sliding_ucb": _eval_online_ucb_horizons(PI1, PI2, m, S, delta, rt_id, menu_arr, Q2, g2, s0, edges, bseed),
                "online_exp3": _eval_online_exp3_horizons(PI1, PI2, m, S, delta, rt_id, menu_arr, Q2, g2, s0, edges, bseed),
                "online_q_relearner": _eval_online_q_relearn_horizons(PI1, PI2, m, S, delta, rt_id, Q1, Q2, g2, s0, edges, bseed),
                "robust_mixture_50_50_b0": _eval_fixed_policy_horizons(PI1, PI2, m, S, delta, rt_id, menu_arr[idx_mix], Q2, g2, s0, edges, bseed),
                "robust_minimax_b0": _eval_fixed_policy_horizons(PI1, PI2, m, S, delta, rt_id, menu_arr[idx_mmx], Q2, g2, s0, edges, bseed),
                "pi2_twostage_probe_b1000": _eval_pi2_twostage_probe_horizons(PI1, PI2, m, S, delta, rt_id, menu_arr, idx_fz_in_menu, idx_fl, Q2, g2, s0, edges, bseed),
            }
            for m_name, u_vec in u_map.items():
                d_vec = (u_vec - u_keep) / float(mk.gap0)
                for h_i in range(len(HORIZONS)):
                    gains[m_name][rt_name][h_i].append((seed, float(d_vec[h_i])))

        if (idx_s + 1) % 10 == 0 or idx_s + 1 == len(seeds):
            print(f"[decisive_benchmark] {idx_s + 1}/{len(seeds)} seeds done ({time.time() - t0:.1f}s)", flush=True)

    # Summarize across horizons & balanced 50/50 (stationary vs mean of 5 adaptive families)
    summary = {"n_seeds": len(seeds), "horizons": list(HORIZONS), "by_horizon": {}}
    md_lines = [
        "# Decisive Benchmark: Robust Mixture/Minimax & Online Controllers vs. Probes",
        "",
        f"- **Sessions:** {len(seeds)} | **Opponents:** 1 stationary + 5 adaptive (incl. Fictitious Play, Logit QRE, WoLF-PHC, REINFORCE, Delayed-Q D=2,000)",
        "",
    ]
    for h_i, H in enumerate(HORIZONS):
        h_key = f"H={H:,}"
        h_out = {}
        md_lines.append(f"## Horizon {h_key}")
        md_lines.append("")
        md_lines.append("| Method | Info | Stationary | Adaptive (mean of 5) | Balanced 50/50 [95% CI] |")
        md_lines.append("|---|---|---:|---:|---:|")
        for m_name in methods:
            s_arr = np.array([x[0] for x in gains[m_name]["stationary_eps005"][h_i]], dtype=np.int64)
            stat_v = np.array([x[1] for x in gains[m_name]["stationary_eps005"][h_i]], dtype=np.float64)
            adap_vecs = [
                np.array([x[1] for x in gains[m_name][rt_name][h_i]], dtype=np.float64)
                for _, rt_name in RIVAL_TYPES[1:]
            ]
            adap_mean = np.mean(np.stack(adap_vecs, axis=0), axis=0)
            bal = 0.5 * (stat_v + adap_mean)
            ci_bal = boot_ci(bal, s_arr)
            info = "PI2, no g2" if m_name.startswith(("robust_", "pi2_")) else "Strict black-box"
            h_out[m_name] = {
                "info": info,
                "stationary": boot_ci(stat_v, s_arr),
                "adaptive_mean": boot_ci(adap_mean, s_arr),
                "balanced_50_50": ci_bal,
                "by_rival": {
                    rt_name: boot_ci(np.array([x[1] for x in gains[m_name][rt_name][h_i]], dtype=np.float64), s_arr)
                    for _, rt_name in RIVAL_TYPES
                },
            }
            md_lines.append(
                f"| `{m_name}` | {info} | {h_out[m_name]['stationary'][0]:+.3f} | "
                f"{h_out[m_name]['adaptive_mean'][0]:+.3f} | {ci_bal[0]:+.3f} [{ci_bal[1]:+.3f}, {ci_bal[2]:+.3f}] |"
            )
        summary["by_horizon"][h_key] = h_out
        md_lines.append("")

    summary["elapsed_s"] = round(time.time() - t0, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    if not args.smoke:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text("\n".join(md_lines) + "\n")
    print(f"\n[decisive_benchmark] Saved -> {out_p} ({summary['elapsed_s']}s)")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
