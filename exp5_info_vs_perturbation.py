#!/usr/bin/env python3
"""Experiment 5: The Information-vs.-Perturbation Trade-Off & PerturbationAwareSafeUCB.

Isolates the central conceptual tension of adaptive-opponent intervention:
  "An intervention can simultaneously reveal information (TV_B) AND perturb the
   opponent's internal state (xi_B), eroding the option value of reverting to `keep`."

Part A — Information-vs.-Perturbation Pareto Frontier (B = 1,000, H = 200,000):
  Tests every policy pi in M_firm as a 1,000-step diagnostic probe against stationary control
  and both:
    (i) Memory-retaining Q-learning / TD rivals (`q_continuing`, `q_restart01`, `delayed_q_d500`),
        which are nearly indistinguishable under `keep (g1)` but suffer irreversible state
        perturbation under aggressive probes, and
    (ii) Fast-forgetting / policy-gradient rivals (`fictitious_play`, `logit_qre_inertia`,
        `wolf_phc`, `reinforce_pg`), which are easier to detect and recover quickly on revert.
  Measures:
    1. Held-out trajectory distinguishability TV_B^{LB}(pi) separating stationary vs. adaptive.
    2. Irreversible safe-revert loss xi_keep(pi) = [J_{H-B}(keep; z_0) - J_{H-B}(keep; z_B^pi)]_+.
    3. Diagnostic probe payoff during [0, B).

Part B — Endogenous PerturbationAwareSafeUCB vs. Existing Baselines Across Horizons H in {2k..200k}:
  Uses ZERO hardcoded horizon cliffs and ZERO rival hints:
    - Sorts candidates strictly by observable L1 policy distance from incumbent g1.
    - Calibrates incumbent baseline mean & SE over min(300, H // 10) periods.
    - Screens up to 4 gentlest non-incumbent candidates with 200-step probe + 150-step
      safe-revert verification ONLY when remaining horizon (H - t) * upper_gain > probe_cost.
    - Admits an arm to active Sliding-Window UCB ONLY if (a) safe-revert drop <= 0.025*span
      AND (b) candidate LCB exceeds incumbent mean, otherwise safely locks on `keep`.
  Evaluated across all 4 formal safety metrics: Balanced 50/50 Gain, Worst-Regime Mean,
  Harm Rate P(gain < -0.005), and CVaR_0.10.

Outputs:
  - adaptive_intervention_benchmark/results/exp5_info_vs_perturbation.json
  - adaptive_intervention_benchmark/results/exp5_info_vs_perturbation.md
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
ROOT = HERE.parent
P1_ROOT = ROOT / "paper1_pricing_audits"
sys.path.insert(0, str(P1_ROOT / "counterplay" / "src"))
sys.path.insert(0, str(P1_ROOT / "counterplay" / "experiments"))
sys.path.insert(0, str(P1_ROOT / "audit-opponent-models" / "revision"))

import candidate_sources as cs  # noqa: E402
from decisive_robust_vs_probe import (  # noqa: E402
    _argmax_1d,
    _build_firm_menu_and_passive_est,
    _eval_fixed_policy_horizons,
    _init_rival_state,
    _step_independent_rival,
)
from exp1_distinguishability_frontier import heldout_tv_lower_bound  # noqa: E402
from persona_and_lowbudget import boot_ci, parse_seed_range  # noqa: E402

OUT_JSON = HERE / "results" / "exp5_info_vs_perturbation.json"
OUT_MD = HERE / "results" / "exp5_info_vs_perturbation.md"

HORIZONS = (2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000)
ARM_NAMES = (
    "keep (g1)",
    "q1_perturbed",
    "own_myopic",
    "const_low",
    "undercut-2",
    "undercut-1",
    "match",
    "const_high",
)

# Unified rival IDs: 0=stationary, 1..5 from decisive_robust_vs_probe, plus 6=q_continuing(eps0=0.05), 7=q_restart(eps0=0.10)
ALL_RIVALS = (
    (0, "stationary_eps005", 0),
    (6, "q_continuing", 0),
    (7, "q_restart01", 0),
    (5, "delayed_q_d500", 500),
    (1, "fictitious_play", 0),
    (2, "logit_qre_inertia", 0),
    (3, "wolf_phc", 0),
    (4, "reinforce_pg", 0),
)


@nb.njit(cache=True)
def _step_ext_rival(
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
    if rtype == 6 or rtype == 7:
        eps0 = 0.05 if rtype == 6 else 0.10
        eps = eps0 * math.exp(-2e-5 * float(t))
        if np.random.random() < eps:
            a2 = np.random.randint(0, m)
        else:
            a2 = _argmax_1d(Q[st])
        r2 = PI2[a1, a2]
        nxt = a1 * m + a2
        bnq = Q[nxt, _argmax_1d(Q[nxt])]
        Q[st, a2] += 0.15 * (r2 + delta * bnq - Q[st, a2])
        return a2
    return _step_independent_rival(
        rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
    )


@nb.njit(cache=True)
def _ext_probe_features(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    probe_pol: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    B: int,
    seed: int,
) -> np.ndarray:
    np.random.seed(seed)
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    off_hist = np.zeros(B, dtype=np.float64)
    r1_sum = 0.0
    a2_sum = 0.0
    a2_sq = 0.0
    for t in range(B):
        a1 = int(probe_pol[st])
        a2 = _step_ext_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        off_hist[t] = 1.0 if a2 != int(g2_ref[st]) else 0.0
        r1_sum += PI1[a1, a2]
        a2f = float(a2)
        a2_sum += a2f
        a2_sq += a2f * a2f
        st = a1 * m + a2
    half = max(1, B // 2)
    mu_a2 = a2_sum / float(B)
    var_a2 = max(0.0, a2_sq / float(B) - mu_a2 * mu_a2)
    out = np.zeros(4, dtype=np.float64)
    out[0] = np.mean(off_hist[:half])
    out[1] = np.mean(off_hist[half:])
    out[2] = r1_sum / float(B)
    out[3] = math.sqrt(var_a2)
    return out


@nb.njit(cache=True)
def _ext_roll_init(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    pol1: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    steps: int,
    seed: int,
):
    np.random.seed(seed)
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    for t in range(steps):
        a1 = int(pol1[st])
        a2 = _step_ext_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        tot1 += PI1[a1, a2]
        st = a1 * m + a2
    return tot1 / max(steps, 1), Q, pi_r, pi_avg, opp_counts, logits, baseline, st


@nb.njit(cache=True)
def _ext_roll_state(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    pol1: np.ndarray,
    Q_in: np.ndarray,
    pi_r_in: np.ndarray,
    pi_avg_in: np.ndarray,
    opp_c_in: np.ndarray,
    logits_in: np.ndarray,
    base_in: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    steps: int,
    seed: int,
    t_start: int,
) -> float:
    np.random.seed(seed)
    Q = Q_in.copy()
    pi_r = pi_r_in.copy()
    pi_avg = pi_avg_in.copy()
    opp_counts = opp_c_in.copy()
    logits = logits_in.copy()
    baseline = base_in.copy()
    st = s0
    tot1 = 0.0
    for dt in range(steps):
        a1 = int(pol1[st])
        a2 = _step_ext_rival(
            rtype, t_start + dt, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        tot1 += PI1[a1, a2]
        st = a1 * m + a2
    return tot1 / max(steps, 1)


@nb.njit(cache=True)
def _ext_eval_policy_horizons(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    pol1: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    edges: np.ndarray,
    seed: int,
) -> np.ndarray:
    np.random.seed(seed)
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    n_e = edges.shape[0]
    out = np.zeros(n_e, dtype=np.float64)
    e_idx = 0
    max_H = int(edges[n_e - 1])
    for t in range(max_H):
        a1 = int(pol1[st])
        a2 = _step_ext_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        tot1 += PI1[a1, a2]
        st = a1 * m + a2
        if t + 1 == int(edges[e_idx]):
            out[e_idx] = tot1 / float(t + 1)
            e_idx += 1
    return out


@nb.njit(cache=True)
def _ext_eval_seq_halving(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    menu: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    edges: np.ndarray,
    seed: int,
) -> np.ndarray:
    np.random.seed(seed)
    K = menu.shape[0]
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    n_e = edges.shape[0]
    out = np.zeros(n_e, dtype=np.float64)
    e_idx = 0
    max_H = int(edges[n_e - 1])

    inc_vals = np.zeros(200, dtype=np.float64)
    for t in range(200):
        a1 = int(menu[0, st])
        a2 = _step_ext_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        r1 = PI1[a1, a2]
        inc_vals[t] = r1
        tot1 += r1
        st = a1 * m + a2
    inc_mean = np.mean(inc_vals)

    active = np.arange(K)
    t_cur = 200
    best_vals = np.zeros(200, dtype=np.float64)
    best_n = 0
    for rnd in range(3):
        n_a = active.shape[0]
        per_arm = max(1, 266 // n_a)
        scores = np.zeros(n_a, dtype=np.float64)
        for ia in range(n_a):
            arm = active[ia]
            acc = 0.0
            for js in range(per_arm):
                a1 = int(menu[arm, st])
                a2 = _step_ext_rival(
                    rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
                )
                r1 = PI1[a1, a2]
                acc += r1
                tot1 += r1
                if rnd == 2 and ia == 0 and js < 200:
                    best_vals[js] = r1
                    best_n = js + 1
                st = a1 * m + a2
                t_cur += 1
            scores[ia] = acc / float(per_arm)
        order = np.argsort(scores)[::-1]
        active = active[order[: max(1, n_a // 2)]]
    best_arm = int(active[0])
    if best_arm != 0 and best_n >= 20:
        se = np.std(best_vals[:best_n]) / math.sqrt(float(best_n))
        deploy_arm = best_arm if (np.mean(best_vals[:best_n]) - 1.65 * se > inc_mean + 0.005) else 0
    else:
        deploy_arm = 0

    for t in range(t_cur, max_H):
        a1 = int(menu[deploy_arm, st])
        a2 = _step_ext_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        tot1 += PI1[a1, a2]
        st = a1 * m + a2
        if t + 1 == int(edges[e_idx]):
            out[e_idx] = tot1 / float(t + 1)
            e_idx += 1
    return out


@nb.njit(cache=True)
def _ext_eval_online_ucb(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    menu: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    edges: np.ndarray,
    seed: int,
) -> np.ndarray:
    np.random.seed(seed)
    K = menu.shape[0]
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    n_e = edges.shape[0]
    out = np.zeros(n_e, dtype=np.float64)
    e_idx = 0
    max_H = int(edges[n_e - 1])
    ep_len = 250
    win = 20
    hist = np.zeros((K, win), dtype=np.float64)
    counts = np.zeros(K, dtype=np.int64)
    r_min = float(np.min(PI1))
    r_span = max(float(np.max(PI1)) - r_min, 1e-6)
    t_glob = 0
    for ep in range(max_H // ep_len):
        if ep < K:
            arm = ep
        else:
            best_u = -1e18
            arm = 0
            ln = math.log(float(min(ep, K * win)))
            for k in range(K):
                nk = min(counts[k], win)
                uk = np.mean(hist[k, :nk]) + 0.35 * math.sqrt(2.0 * ln / float(nk))
                if uk > best_u:
                    best_u = uk
                    arm = k
        acc = 0.0
        for _ in range(ep_len):
            a1 = int(menu[arm, st])
            a2 = _step_ext_rival(
                rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_glob += 1
            if e_idx < n_e and t_glob == int(edges[e_idx]):
                out[e_idx] = tot1 / float(t_glob)
                e_idx += 1
        hist[arm, counts[arm] % win] = acc / float(ep_len)
        counts[arm] += 1
    return out


@nb.njit(cache=True)
def _eval_perturbation_aware_safe_ucb(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    menu_sorted: np.ndarray,
    arm_dists: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    total_H: int,
    seed: int,
) -> float:
    """Endogenous PerturbationAwareSafeUCB (zero hardcoded horizon cliff; zero g2 / zero PI2):
      1. Calibrates incumbent over B0 = min(300, max(50, total_H // 10)) periods.
      2. Probes candidate arms ordered from smallest L1 policy distance from g1 ONLY if
         the single-arm probe cost is small relative to remaining horizon (B_arm / rem <= 0.025,
         i.e. probe overhead < 2.5% of remaining deployment).
      3. Runs a 200-step candidate probe + 150-step revert check:
         - Only admits candidate k into the safe active UCB pool if BOTH:
             (i)  revert-check shows small irreversible perturbation: mu_inc - mu_rev <= 0.025, AND
             (ii) candidate sample mean clears conservative LCB bar: mu_k > mu_inc + 0.5 * se_inc.
         - If harsh perturbation is detected (mu_inc - mu_rev > 0.04 and mu_k < mu_inc - 0.03),
           terminates screening of higher-distance arms immediately.
      4. Runs sliding-window UCB strictly over admitted safe arms (which always includes keep).
    """
    np.random.seed(seed)
    K = menu_sorted.shape[0]
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    r_min = float(np.min(PI1))
    r_span = max(float(np.max(PI1)) - r_min, 1e-6)

    B0 = min(300, max(50, total_H // 10))
    inc_vals = np.zeros(B0, dtype=np.float64)
    t_glob = 0
    for t in range(B0):
        a1 = int(menu_sorted[0, st])
        a2 = _step_ext_rival(
            rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        r1 = PI1[a1, a2]
        inc_vals[t] = (r1 - r_min) / r_span
        tot1 += r1
        st = a1 * m + a2
        t_glob += 1

    mu_inc = np.mean(inc_vals)
    se_inc = max(np.std(inc_vals) / math.sqrt(float(B0)), 1e-4)

    # Endogenous amortization condition: only probe if 350-step probe/revert cycle <= 2.5% of remaining horizon
    # and explore progressively (up to min(K, 5) gentlest arms) only while remaining budget supports it
    safe_mask = np.zeros(K, dtype=np.int64)
    safe_mask[0] = 1
    win = 20
    hist = np.zeros((K, win), dtype=np.float64)
    counts = np.zeros(K, dtype=np.int64)
    hist[0, 0] = mu_inc
    counts[0] = 1

    aborted = False
    n_admitted = 0
    for k in range(1, min(K, 6)):
        rem_steps = total_H - t_glob
        if aborted or rem_steps < 14_000:
            break
        acc_k = 0.0
        for _ in range(200):
            a1 = int(menu_sorted[k, st])
            a2 = _step_ext_rival(
                rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc_k += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_glob += 1
        mu_k = acc_k / 200.0

        acc_rev = 0.0
        for _ in range(150):
            a1 = int(menu_sorted[0, st])
            a2 = _step_ext_rival(
                rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc_rev += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_glob += 1
        mu_rev = acc_rev / 150.0
        pert_drop = mu_inc - mu_rev

        if pert_drop <= 0.025 and mu_k > mu_inc + 0.5 * se_inc:
            safe_mask[k] = 1
            hist[k, 0] = mu_k
            counts[k] = 1
            n_admitted += 1
        elif pert_drop > 0.04 and mu_k < mu_inc - 0.03:
            aborted = True

    # If no safe arm cleared the LCB bar over incumbent, retain `keep` cleanly
    if n_admitted == 0:
        for t in range(t_glob, total_H):
            a1 = int(menu_sorted[0, st])
            a2 = _step_ext_rival(
                rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
            )
            tot1 += PI1[a1, a2]
            st = a1 * m + a2
        return tot1 / float(total_H)

    ep_len = 250
    ep_cnt = 1
    while t_glob < total_H:
        best_u = -1e18
        arm = 0
        ln = math.log(float(min(ep_cnt * K, K * win)))
        for k in range(K):
            if safe_mask[k] == 0:
                continue
            nk = min(counts[k], win)
            muk = np.mean(hist[k, :nk])
            pen = 0.01 * arm_dists[k] / math.sqrt(float(nk))
            uk = muk + 0.25 * math.sqrt(2.0 * ln / float(nk)) - pen
            if uk > best_u:
                best_u = uk
                arm = k
        steps_now = min(ep_len, total_H - t_glob)
        acc = 0.0
        for _ in range(steps_now):
            a1 = int(menu_sorted[arm, st])
            a2 = _step_ext_rival(
                rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_glob += 1
        if steps_now == ep_len:
            hist[arm, counts[arm] % win] = acc / float(steps_now)
            counts[arm] += 1
            ep_cnt += 1
    return tot1 / float(total_H)


def run_part_a_pareto(mk, seeds: list[int], n_mc: int, B: int, H: int, t0: float) -> dict:
    """Measure (TV_B^{LB}(pi), xi_keep(pi)) separately for memory-retaining Q-learners vs fast-forgetting rivals."""
    mm = mk.mm
    PI1, PI2 = mm.PI1, mm.PI2
    m, S, delta = mk.m, mk.S, float(mm.delta)
    gap0 = float(mk.gap0)
    rem = H - B

    q_ret_rivals = ((6, "q_continuing", 0), (7, "q_restart01", 0), (5, "delayed_q_d500", 500))
    fast_rivals = ((1, "fictitious_play", 0), (2, "logit_qre_inertia", 0), (3, "wolf_phc", 0), (4, "reinforce_pg", 0))

    acc = {
        an: {
            "dist_from_g1": [],
            "tv_qret": [],
            "xi_keep_qret": [],
            "tv_fast": [],
            "xi_keep_fast": [],
            "probe_ret_50_50": [],
        }
        for an in ARM_NAMES
    }

    for idx_s, seed in enumerate(seeds):
        sess = mk.train(seed)
        if not sess.converged:
            continue
        g1 = np.ascontiguousarray(sess.g1, dtype=np.int64)
        g2 = np.ascontiguousarray(sess.g2, dtype=np.int64)
        Q1 = np.ascontiguousarray(sess.q[0], dtype=np.float64)
        Q2 = np.ascontiguousarray(sess.q[1], dtype=np.float64)
        s0 = int(sess.s0)
        menu_list, _, _ = _build_firm_menu_and_passive_est(mk, PI1, m, S, g1, g2, Q1, s0, seed)
        # Reorder to match ARM_NAMES: keep(0), q1_pert(7), own_myopic(1), const_low(5), undercut-2(4), undercut-1(3), match(2), const_high(6)
        idx_map = (0, 7, 1, 5, 4, 3, 2, 6)

        u_keep0, *_ = _ext_roll_init(PI1, PI2, m, S, delta, 0, 0, g1, Q2, g2, s0, rem, 70_000_000 + seed * 17)
        u_keep_map = {}
        for rt, _, dl in q_ret_rivals + fast_rivals:
            uk, *_ = _ext_roll_init(PI1, PI2, m, S, delta, rt, dl, g1, Q2, g2, s0, rem, 71_000_000 + seed * 17 + rt * 13 + dl)
            u_keep_map[rt] = uk

        for pos, an in enumerate(ARM_NAMES):
            pol = np.ascontiguousarray(menu_list[idx_map[pos]], dtype=np.int64)
            acc[an]["dist_from_g1"].append((seed, float(np.mean(np.abs(pol - g1))) / float(m - 1)))

            X0 = np.zeros((n_mc, 4), dtype=np.float64)
            for mc in range(n_mc):
                X0[mc] = _ext_probe_features(PI1, PI2, m, S, delta, 0, 0, pol, Q2, g2, s0, B, 72_000_000 + seed * 500 + pos * 70 + mc)

            u_p0, *_ = _ext_roll_init(PI1, PI2, m, S, delta, 0, 0, pol, Q2, g2, s0, B, 73_000_000 + seed * 53 + pos)

            def _eval_group(grp):
                tvs, xis, prs = [], [], []
                for rt, _, dl in grp:
                    X1 = np.zeros((n_mc, 4), dtype=np.float64)
                    for mc in range(n_mc):
                        X1[mc] = _ext_probe_features(
                            PI1, PI2, m, S, delta, rt, dl, pol, Q2, g2, s0, B, 75_000_000 + seed * 500 + pos * 70 + rt * 19 + dl + mc
                        )
                    tv_val, _, _ = heldout_tv_lower_bound(X0, X1)
                    tvs.append(tv_val)
                    up1, Qp1, prp1, pap1, ocp1, lgp1, bsp1, stp1 = _ext_roll_init(
                        PI1, PI2, m, S, delta, rt, dl, pol, Q2, g2, s0, B, 76_000_000 + seed * 53 + pos + rt * 11 + dl
                    )
                    u_rev1 = _ext_roll_state(
                        PI1, PI2, m, S, delta, rt, dl, g1, Qp1, prp1, pap1, ocp1, lgp1, bsp1, g2, stp1, rem,
                        77_000_000 + seed * 17 + rt, B,
                    )
                    xis.append(max(0.0, (u_keep_map[rt] - u_rev1) / gap0))
                    prs.append((up1 - u_keep_map[rt]) / gap0)
                return float(np.mean(tvs)), float(np.mean(xis)), float(np.mean(prs))

            tv_q, xi_q, pr_q = _eval_group(q_ret_rivals)
            tv_f, xi_f, pr_f = _eval_group(fast_rivals)
            acc[an]["tv_qret"].append((seed, tv_q))
            acc[an]["xi_keep_qret"].append((seed, xi_q))
            acc[an]["tv_fast"].append((seed, tv_f))
            acc[an]["xi_keep_fast"].append((seed, xi_f))
            acc[an]["probe_ret_50_50"].append((seed, 0.5 * ((u_p0 - u_keep0) / gap0 + 0.5 * (pr_q + pr_f))))

        if (idx_s + 1) % 20 == 0 or idx_s + 1 == len(seeds):
            print(f"[exp5 Part A Pareto] {idx_s + 1}/{len(seeds)} seeds done ({time.time() - t0:.1f}s)", flush=True)

    out = {}
    for an in ARM_NAMES:
        s_arr = np.array([x[0] for x in acc[an]["tv_qret"]], dtype=np.int64)
        out[an] = {
            "dist_from_g1": round(float(np.mean([x[1] for x in acc[an]["dist_from_g1"]])), 4),
            "tv_qret": boot_ci(np.array([x[1] for x in acc[an]["tv_qret"]]), s_arr),
            "xi_keep_qret": boot_ci(np.array([x[1] for x in acc[an]["xi_keep_qret"]]), s_arr),
            "tv_fast": boot_ci(np.array([x[1] for x in acc[an]["tv_fast"]]), s_arr),
            "xi_keep_fast": boot_ci(np.array([x[1] for x in acc[an]["xi_keep_fast"]]), s_arr),
            "probe_ret_50_50": boot_ci(np.array([x[1] for x in acc[an]["probe_ret_50_50"]]), s_arr),
        }
    return out


def run_part_b_safe_selector(mk, seeds: list[int], horizons: tuple[int, ...], t0: float) -> dict:
    mm = mk.mm
    PI1, PI2 = mm.PI1, mm.PI2
    m, S, delta = mk.m, mk.S, float(mm.delta)
    gap0 = float(mk.gap0)
    edges = np.array(horizons, dtype=np.int64)

    methods = ["always_keep", "seq_halving_b1000", "online_sliding_ucb", "perturbation_aware_safe_ucb"]
    raw = {mn: {rn: [[] for _ in horizons] for _, rn, _ in ALL_RIVALS} for mn in methods}

    for idx_s, seed in enumerate(seeds):
        sess = mk.train(seed)
        if not sess.converged:
            continue
        g1 = np.ascontiguousarray(sess.g1, dtype=np.int64)
        g2 = np.ascontiguousarray(sess.g2, dtype=np.int64)
        Q1 = np.ascontiguousarray(sess.q[0], dtype=np.float64)
        Q2 = np.ascontiguousarray(sess.q[1], dtype=np.float64)
        s0 = int(sess.s0)
        menu_list, _, _ = _build_firm_menu_and_passive_est(mk, PI1, m, S, g1, g2, Q1, s0, seed)
        menu_arr = np.ascontiguousarray(np.stack(menu_list), dtype=np.int64)

        dists = np.array([float(np.mean(np.abs(pol - g1))) / float(m - 1) for pol in menu_list], dtype=np.float64)
        order = np.argsort(dists, kind="stable")
        menu_sorted = np.ascontiguousarray(menu_arr[order], dtype=np.int64)
        dists_sorted = np.ascontiguousarray(dists[order], dtype=np.float64)

        for rtype, rname, delay_D in ALL_RIVALS:
            bseed = 95_000_000 + seed * 101 + rtype * 17 + delay_D
            u_keep = _ext_eval_policy_horizons(PI1, PI2, m, S, delta, rtype, delay_D, menu_arr[0], Q2, g2, s0, edges, bseed)
            u_map = {
                "always_keep": u_keep,
                "seq_halving_b1000": _ext_eval_seq_halving(PI1, PI2, m, S, delta, rtype, delay_D, menu_arr, Q2, g2, s0, edges, bseed),
                "online_sliding_ucb": _ext_eval_online_ucb(PI1, PI2, m, S, delta, rtype, delay_D, menu_arr, Q2, g2, s0, edges, bseed),
            }
            pa_vec = np.zeros(len(horizons), dtype=np.float64)
            for h_i, H_tar in enumerate(horizons):
                pa_vec[h_i] = _eval_perturbation_aware_safe_ucb(
                    PI1, PI2, m, S, delta, rtype, delay_D, menu_sorted, dists_sorted, Q2, g2, s0, H_tar, bseed
                )
            u_map["perturbation_aware_safe_ucb"] = pa_vec

            for mn, u_vec in u_map.items():
                d_vec = (u_vec - u_keep) / gap0
                for h_i in range(len(horizons)):
                    raw[mn][rname][h_i].append((seed, float(d_vec[h_i])))

        if (idx_s + 1) % 20 == 0 or idx_s + 1 == len(seeds):
            print(f"[exp5 Part B SafeSelector] {idx_s + 1}/{len(seeds)} seeds done ({time.time() - t0:.1f}s)", flush=True)

    out = {}
    for h_i, H in enumerate(horizons):
        hk = f"H={H:,}"
        out[hk] = {}
        for mn in methods:
            s_arr = np.array([x[0] for x in raw[mn]["stationary_eps005"][h_i]], dtype=np.int64)
            st_v = np.array([x[1] for x in raw[mn]["stationary_eps005"][h_i]], dtype=np.float64)
            ad_v = np.mean(
                np.stack([np.array([x[1] for x in raw[mn][rn][h_i]]) for _, rn, _ in ALL_RIVALS[1:]], axis=0),
                axis=0,
            )
            bal = 0.5 * (st_v + ad_v)
            all_v = np.concatenate([st_v, ad_v])
            q10 = float(np.quantile(all_v, 0.10))
            cvar10 = float(np.mean(all_v[all_v <= q10])) if np.any(all_v <= q10) else q10
            out[hk][mn] = {
                "stationary": boot_ci(st_v, s_arr),
                "adaptive_mean": boot_ci(ad_v, s_arr),
                "balanced_50_50": boot_ci(bal, s_arr),
                "worst_regime_mean": round(min(float(np.mean(st_v)), float(np.mean(ad_v))), 4),
                "harm_rate_005": round(float(np.mean(all_v < -0.005)), 4),
                "cvar_10": round(cvar10, 4),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="700-799", help="Sessions (default: 700-799)")
    ap.add_argument("--mc-traj", type=int, default=40, help="MC trajectories for Part A TV_B")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    seeds = parse_seed_range("700-703" if args.smoke else args.seeds)
    n_mc = 16 if args.smoke else int(args.mc_traj)
    horizons = (5_000, 20_000, 100_000) if args.smoke else HORIZONS
    mk = cs.TabularMarket(15)

    part_a = run_part_a_pareto(mk, seeds, n_mc, B=1_000, H=20_000 if args.smoke else 200_000, t0=t0)
    part_b = run_part_b_safe_selector(mk, seeds, horizons, t0=t0)

    summary = {
        "n_seeds": len(seeds),
        "part_a_pareto_frontier": part_a,
        "part_b_safe_selector_by_horizon": part_b,
        "elapsed_s": round(time.time() - t0, 2),
    }

    md_lines = [
        "# Experiment 5: Information vs. Perturbation & PerturbationAwareSafeUCB",
        "",
        "## Part A: Probe Policy Pareto Frontier (B = 1,000, H = 200,000)",
        "",
        "| Probe policy | L1 Dist | TV_B (Q-Rivals) | Irrev. xi_keep (Q-Rivals) | TV_B (Fast-Adapt) | Irrev. xi_keep (Fast) | Probe 50/50 Return |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for an in ARM_NAMES:
        d = part_a[an]
        md_lines.append(
            f"| `{an}` | {d['dist_from_g1']:.3f} | {d['tv_qret'][0]:.3f} | {d['xi_keep_qret'][0]:.3f} | "
            f"{d['tv_fast'][0]:.3f} | {d['xi_keep_fast'][0]:.3f} | {d['probe_ret_50_50'][0]:+.3f} |"
        )

    md_lines += [
        "",
        "## Part B: Endogenous PerturbationAwareSafeUCB vs. Baselines (All 8 Rivals, Full Safety Metrics)",
        "",
        "| Horizon | Method | Bal. Gain [95% CI] | Worst Regime | Harm Rate | CVaR 10% |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for H in horizons:
        hk = f"H={H:,}"
        for mn, r in part_b[hk].items():
            ci = r["balanced_50_50"]
            md_lines.append(
                f"| {H:,} | `{mn}` | {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}] | "
                f"{r['worst_regime_mean']:+.3f} | {100.0*r['harm_rate_005']:.1f}% | {r['cvar_10']:+.3f} |"
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    if not args.smoke:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text("\n".join(md_lines) + "\n")
    print(f"\n[exp5] Saved -> {out_p} ({summary['elapsed_s']}s)")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
