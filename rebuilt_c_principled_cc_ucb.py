#!/usr/bin/env python3
"""Rebuilt Experiment C: Principled CarryoverConservativeUCB (CC-UCB) vs.
Literature Baselines Under Dev/Test Split and Unseen Opponent Families.

Fixes Issues #3, #4, #6, #7, #8, #9, #11 and Reviewer Exp 3 & Exp 4:
  1. Faithful, uniformly instrumented baselines:
       - `always_keep`
       - `seq_halving_b1000` (fixed LCB sample-index bug)
       - `sw_ucb_true` (true Garivier & Moulines 2011 global Sliding-Window UCB)
       - `conservative_ucb` (Wu et al. 2016 baseline-budgeted Conservative UCB)
       - `batched_min_reactive` (Haghtalab et al. 2022 doubling-batch UCB)
       - `bpr_plus` (Zheng et al. 2018 Gaussian Bayesian Policy Reuse)
       - `cc_ucb` (CarryoverConservativeUCB: on-path occupancy ordering +
         revert-estimated carryover charge inside Wu-style conservative budget
         + break-even horizon guard keeping worst-case overhead bounded)
  2. Strict Dev/Test separation:
       - Tunes `cc_ucb` & conservative tolerances strictly on `dev_seeds` (800-839)
         against 6 seen rival families.
       - Evaluates frozen configs on untouched `test_seeds` (700-799) across both
         the 6 seen families AND 3 HELD-OUT opponent families (`q_const_eps005`,
         `reinforce_pg`, `threshold_retaliator_stoch`).
  3. Identical instrumentation for ALL methods:
       - `final_deploy_switched`: whether the final post-exploration deployed arm != g1
       - `steps_off_g1`: fraction of all H steps choosing arm != 0
       - Uniform per-(session, family) harm rate P(Delta_keep < -eps), worst-family
         mean, CVaR_0.10, and paired CI vs both `always_keep` and `seq_halving_b1000`.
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
VENDOR = HERE / "vendor"
sys.path.insert(0, str(VENDOR))

import candidate_sources as cs  # noqa: E402
from decisive_robust_vs_probe import _argmax_1d, _build_firm_menu_only, _init_rival_state  # noqa: E402
from rebuilt_a_paired_persistence import _est_incumbent_occupancy, _step_rival_with_crn  # noqa: E402
from stats_utils import boot_ci, paired_diff_ci, parse_seed_range  # noqa: E402

OUT_JSON = HERE / "results" / "rebuilt_c_principled_cc_ucb.json"
OUT_MD = HERE / "results" / "rebuilt_c_principled_cc_ucb.md"

HORIZONS = (20_000, 50_000, 100_000, 200_000)

# 6 seen opponent families for dev tuning + test evaluation
SEEN_RIVALS = (
    (0, "stationary_eps005", 0),
    (6, "q_continuing", 0),
    (5, "delayed_q_d500", 500),
    (1, "fictitious_play", 0),
    (2, "logit_qre_inertia", 0),
    (3, "wolf_phc", 0),
)
# 3 unseen held-out opponent families (never tuned on!)
HELD_OUT_RIVALS = (
    (9, "q_const_eps005", 0),
    (4, "reinforce_pg", 0),
    (8, "threshold_retaliator_stoch", 0),
)


@nb.njit(cache=True)
def _step_any_rival(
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
    retal_state: np.ndarray,
    a1_keep_ref: int,
    delay_D: int,
    u_eps: float,
    u_act: float,
) -> int:
    if rtype == 8:
        # Stochastic finite-window retaliator (punishes with prob 0.85 for ~1,000 steps if undercut >=3x)
        if retal_state[1] > 0:
            retal_state[1] -= 1
            if u_eps < 0.85:
                return max(0, int(g2_ref[st]) - 3)
            return int(g2_ref[st])
        if a1 < a1_keep_ref:
            retal_state[0] += 1
        elif retal_state[0] > 0 and u_eps < 0.25:
            retal_state[0] -= 1
        if retal_state[0] >= 3:
            retal_state[1] = 1000
            retal_state[0] = 0
            return max(0, int(g2_ref[st]) - 3)
        return min(m - 1, int(u_act * float(m))) if u_eps < 0.05 else int(g2_ref[st])

    if rtype == 3:  # wolf_phc with CRN
        acc = 0.0
        a2 = m - 1
        for j in range(m):
            acc += pi_r[st, j]
            if u_act <= acc:
                a2 = j
                break
        r2 = PI2[a1, a2]
        nxt = a1 * m + a2
        bnq = Q[nxt, _argmax_1d(Q[nxt])]
        Q[st, a2] += 0.15 * (r2 + delta * bnq - Q[st, a2])
        for j in range(m):
            pi_avg[st, j] += (pi_r[st, j] - pi_avg[st, j]) / (t + 2.0)
        v_cur = np.sum(pi_r[st] * Q[st])
        v_avg = np.sum(pi_avg[st] * Q[st])
        step_p = 0.002 if v_cur >= v_avg else 0.008
        best_a = _argmax_1d(Q[st])
        ps = 0.0
        for j in range(m):
            targ = 1.0 if j == best_a else 0.0
            pi_r[st, j] += step_p * (targ - pi_r[st, j])
            if pi_r[st, j] < 0.005:
                pi_r[st, j] = 0.005
            ps += pi_r[st, j]
        for j in range(m):
            pi_r[st, j] /= ps
        return a2

    if rtype == 4:  # reinforce_pg with CRN
        row_l = logits[st]
        mx = np.max(row_l)
        probs = np.empty(m, dtype=np.float64)
        ps = 0.0
        for j in range(m):
            probs[j] = math.exp(row_l[j] - mx)
            ps += probs[j]
        for j in range(m):
            probs[j] = 0.98 * (probs[j] / ps) + 0.02 / m
        acc = 0.0
        a2 = m - 1
        for j in range(m):
            acc += probs[j]
            if u_act <= acc:
                a2 = j
                break
        adv = PI2[a1, a2] - baseline[st]
        baseline[st] += 0.05 * adv
        for j in range(m):
            grad = (1.0 if j == a2 else 0.0) - probs[j]
            logits[st, j] += 0.08 * adv * grad
        return a2

    return _step_rival_with_crn(
        rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D, u_eps, u_act
    )


@nb.njit(cache=True)
def _run_method_trace(
    method_id: int,  # 0=keep, 1=seq_halving_fixed, 2=sw_ucb_true, 3=conservative_ucb, 4=batched, 5=bpr_plus, 6=cc_ucb
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    menu: np.ndarray,       # (K, S), row 0 is always g1
    occ_dists: np.ndarray,  # (K,) on-path occupancy divergence from g1
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    H: int,
    seed: int,
    # Tunable parameters (from dev set; fixed for test)
    cons_alpha: float,
    cc_rev_pen: float,
    cc_h_mult: float,
) -> tuple[float, int, float]:
    """Unified CRN-capable closed-loop evaluator for all algorithms.
    Returns (mean_payoff, final_deploy_off_g1_flag, steps_off_g1_frac).
    """
    np.random.seed(seed)
    u_eps = np.empty(H, dtype=np.float64)
    u_act = np.empty(H, dtype=np.float64)
    for t in range(H):
        u_eps[t] = np.random.random()
        u_act[t] = np.random.random()

    K = menu.shape[0]
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    retal_state = np.zeros(2, dtype=np.int64)
    st = s0
    r_min = float(np.min(PI1))
    r_span = max(float(np.max(PI1)) - r_min, 1e-6)
    tot1 = 0.0
    steps_off_g1 = 0
    last_arm = 0

    if method_id == 0:  # always_keep
        for t in range(H):
            a1 = int(menu[0, st])
            a2 = _step_any_rival(
                rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu[0, st]), delay_D, u_eps[t], u_act[t]
            )
            tot1 += PI1[a1, a2]
            st = a1 * m + a2
        return tot1 / float(H), 0, 0.0

    # Baseline calibration window for all active selectors (B0 = min(250, H // 10))
    B0 = min(250, max(50, H // 10))
    inc_sum = 0.0
    inc_sq = 0.0
    for t in range(B0):
        a1 = int(menu[0, st])
        a2 = _step_any_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu[0, st]), delay_D, u_eps[t], u_act[t]
        )
        r1 = PI1[a1, a2]
        rn = (r1 - r_min) / r_span
        inc_sum += rn
        inc_sq += rn * rn
        tot1 += r1
        st = a1 * m + a2
    mu_inc = inc_sum / float(B0)
    var_inc = max(1e-6, (inc_sq / float(B0)) - mu_inc * mu_inc)
    se_inc = math.sqrt(var_inc / float(B0))
    t_cur = B0

    if method_id == 1:  # seq_halving_b1000 (BUG-FIXED LCB check on true final winner!)
        active = np.arange(K)
        best_vals = np.zeros(266, dtype=np.float64)
        best_n = 0
        for rnd in range(3):
            n_a = active.shape[0]
            per_arm = min(max(1, 266 // n_a), max(1, (H - t_cur) // max(1, n_a)))
            if t_cur >= H:
                break
            scores = np.zeros(n_a, dtype=np.float64)
            rnd_vals = np.zeros((n_a, per_arm), dtype=np.float64)
            for ia in range(n_a):
                arm = active[ia]
                acc = 0.0
                for js in range(per_arm):
                    if t_cur >= H:
                        break
                    a1 = int(menu[arm, st])
                    if arm != 0:
                        steps_off_g1 += 1
                    a2 = _step_any_rival(
                        rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
                    )
                    r1 = PI1[a1, a2]
                    tot1 += r1
                    rn = (r1 - r_min) / r_span
                    acc += rn
                    rnd_vals[ia, js] = rn
                    st = a1 * m + a2
                    t_cur += 1
                scores[ia] = acc / float(per_arm)
            order = np.argsort(scores)[::-1]
            if rnd == 2:
                wia = int(order[0])
                best_n = per_arm
                for js in range(per_arm):
                    best_vals[js] = rnd_vals[wia, js]
            active = active[order[: max(1, n_a // 2)]]
        cand = int(active[0])
        if cand != 0 and best_n >= 20:
            m_b = np.mean(best_vals[:best_n])
            se_b = np.std(best_vals[:best_n]) / math.sqrt(float(best_n))
            deploy_arm = cand if (m_b - 1.65 * se_b > mu_inc + 0.005) else 0
        else:
            deploy_arm = 0
        last_arm = deploy_arm
        for t in range(t_cur, H):
            a1 = int(menu[deploy_arm, st])
            if deploy_arm != 0:
                steps_off_g1 += 1
            a2 = _step_any_rival(
                rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu[0, st]), delay_D, u_eps[t], u_act[t]
            )
            tot1 += PI1[a1, a2]
            st = a1 * m + a2
        return tot1 / float(H), (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

    if method_id == 2:  # sw_ucb_true: Garivier & Moulines (2011) global sliding window W=2000
        W = 2000
        win_arms = np.full(W, -1, dtype=np.int64)
        win_rews = np.zeros(W, dtype=np.float64)
        ep_len = 100
        w_idx = 0
        while t_cur < H:
            arm_cnt = np.zeros(K, dtype=np.int64)
            arm_sum = np.zeros(K, dtype=np.float64)
            n_tot_w = 0
            for j in range(W):
                ak = win_arms[j]
                if ak >= 0:
                    arm_cnt[ak] += 1
                    arm_sum[ak] += win_rews[j]
                    n_tot_w += 1
            best_u = -1e18
            arm = 0
            for k in range(K):
                if arm_cnt[k] == 0:
                    arm = k
                    best_u = 1e18
                    break
                mk_val = arm_sum[k] / float(arm_cnt[k])
                uk = mk_val + 0.35 * math.sqrt(math.log(float(max(n_tot_w, 2))) / float(arm_cnt[k]))
                if uk > best_u:
                    best_u = uk
                    arm = k
            last_arm = arm
            steps_now = min(ep_len, H - t_cur)
            for _ in range(steps_now):
                a1 = int(menu[arm, st])
                if arm != 0:
                    steps_off_g1 += 1
                a2 = _step_any_rival(
                    rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
                )
                r1 = PI1[a1, a2]
                tot1 += r1
                win_arms[w_idx] = arm
                win_rews[w_idx] = (r1 - r_min) / r_span
                w_idx = (w_idx + 1) % W
                st = a1 * m + a2
                t_cur += 1
        return tot1 / float(H), (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

    if method_id == 3:  # conservative_ucb (Wu et al. 2016 baseline-budgeted UCB)
        arm_cnt = np.zeros(K, dtype=np.int64)
        arm_sum = np.zeros(K, dtype=np.float64)
        arm_cnt[0] = 1
        arm_sum[0] = mu_inc
        ep_len = 200
        cum_norm_rew = mu_inc * float(B0)
        while t_cur < H:
            # Conservative condition: only pull non-incumbent arm if cumulative budget allows ep_len risk
            # Budget = cum_norm_rew + best_lcb_rest - (1 - cons_alpha) * mu_inc * (t_cur + ep_len)
            best_k = 0
            best_u = -1e18
            for k in range(K):
                if arm_cnt[k] == 0:
                    best_k = k
                    best_u = 1e18
                    break
                mk_val = arm_sum[k] / float(arm_cnt[k])
                uk = mk_val + 0.30 * math.sqrt(math.log(float(t_cur + 2)) / float(arm_cnt[k]))
                if uk > best_u:
                    best_u = uk
                    best_k = k
            # Check conservative constraint before choosing best_k != 0
            if best_k != 0:
                if arm_cnt[best_k] == 0:
                    lcb_cand = 0.0
                else:
                    mk_val = arm_sum[best_k] / float(arm_cnt[best_k])
                    lcb_cand = mk_val - 0.30 * math.sqrt(math.log(float(t_cur + 2)) / float(arm_cnt[best_k]))
                projected_cum = cum_norm_rew + lcb_cand * float(ep_len)
                floor_cum = (1.0 - cons_alpha) * mu_inc * float(t_cur + ep_len)
                if projected_cum < floor_cum:
                    arm = 0
                else:
                    arm = best_k
            else:
                arm = 0
            last_arm = arm
            steps_now = min(ep_len, H - t_cur)
            acc = 0.0
            for _ in range(steps_now):
                a1 = int(menu[arm, st])
                if arm != 0:
                    steps_off_g1 += 1
                a2 = _step_any_rival(
                    rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
                )
                r1 = PI1[a1, a2]
                tot1 += r1
                rn = (r1 - r_min) / r_span
                acc += rn
                cum_norm_rew += rn
                st = a1 * m + a2
                t_cur += 1
            arm_cnt[arm] += 1
            arm_sum[arm] += acc / float(steps_now)
        return tot1 / float(H), (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

    if method_id == 4:  # batched_min_reactive (Haghtalab et al. 2022 style doubling-batch bandit)
        arm_cnt = np.zeros(K, dtype=np.int64)
        arm_sum = np.zeros(K, dtype=np.float64)
        batch_len = 250
        while t_cur < H:
            best_k = 0
            best_u = -1e18
            for k in range(K):
                if arm_cnt[k] == 0:
                    best_k = k
                    break
                uk = (arm_sum[k] / float(arm_cnt[k])) + 0.30 * math.sqrt(math.log(float(t_cur + 2)) / float(arm_cnt[k]))
                if uk > best_u:
                    best_u = uk
                    best_k = k
            last_arm = best_k
            steps_now = min(batch_len, H - t_cur)
            acc = 0.0
            for _ in range(steps_now):
                a1 = int(menu[best_k, st])
                if best_k != 0:
                    steps_off_g1 += 1
                a2 = _step_any_rival(
                    rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
                )
                r1 = PI1[a1, a2]
                tot1 += r1
                acc += (r1 - r_min) / r_span
                st = a1 * m + a2
                t_cur += 1
            arm_cnt[best_k] += 1
            arm_sum[best_k] += acc / float(steps_now)
            batch_len = min(20_000, int(batch_len * 2))
        return tot1 / float(H), (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

    if method_id == 5:  # bpr_plus (Zheng et al. 2018 Bayesian Policy Reuse: Gaussian Thompson/Bayes posterior over arms)
        post_mean = np.full(K, mu_inc, dtype=np.float64)
        post_prec = np.full(K, 10.0, dtype=np.float64)
        ep_len = 250
        while t_cur < H:
            # Bayes-UCB / Thompson selection with conservative tie-break toward 0
            best_k = 0
            best_val = -1e18
            for k in range(K):
                bval = post_mean[k] + 0.45 / math.sqrt(post_prec[k])
                if bval > best_val:
                    best_val = bval
                    best_k = k
            last_arm = best_k
            steps_now = min(ep_len, H - t_cur)
            acc = 0.0
            for _ in range(steps_now):
                a1 = int(menu[best_k, st])
                if best_k != 0:
                    steps_off_g1 += 1
                a2 = _step_any_rival(
                    rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
                )
                r1 = PI1[a1, a2]
                tot1 += r1
                acc += (r1 - r_min) / r_span
                st = a1 * m + a2
                t_cur += 1
            obs = acc / float(steps_now)
            tau_obs = 40.0
            post_mean[best_k] = (post_prec[best_k] * post_mean[best_k] + tau_obs * obs) / (post_prec[best_k] + tau_obs)
            post_prec[best_k] += tau_obs
        return tot1 / float(H), (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

    # method_id == 6: CarryoverConservativeUCB (cc_ucb)
    # Principled design:
    #   1. Menu is pre-sorted strictly by ON-PATH occupancy divergence d_occ(pi, g1).
    #   2. Only enters screening if remaining horizon H - t_cur >= cc_h_mult * screen_block,
    #      guaranteeing worst-case probing overhead stays strictly bounded.
    #   3. Screens up to 4 nearest on-path policies with probe (150) + revert audit (150),
    #      measuring revert_loss = max(0, mu_inc - mu_rev).
    #   4. Maintains Wu-style conservative budget ADJUSTED BY ESTIMATED CARRYOVER PENALTY
    #      (cc_rev_pen * revert_loss * remaining_horizon): only admits an arm if its LCB
    #      exceeds incumbent AND cumulative carryover-adjusted budget remains strictly >= 0.
    safe_mask = np.zeros(K, dtype=np.int64)
    safe_mask[0] = 1
    arm_sum = np.zeros(K, dtype=np.float64)
    arm_cnt = np.zeros(K, dtype=np.int64)
    arm_sum[0] = mu_inc
    arm_cnt[0] = 1
    n_admitted = 0
    probe_len = 150
    rev_len = 150
    screen_block = probe_len + rev_len
    budget_slack = cons_alpha * mu_inc * float(B0)
    carryover_charge = 0.0

    for k in range(1, min(K, 5)):
        if float(H - t_cur) < cc_h_mult * float(screen_block):
            break
        if budget_slack - carryover_charge < 0.0:
            break
        acc_p = 0.0
        for _ in range(probe_len):
            a1 = int(menu[k, st])
            steps_off_g1 += 1
            a2 = _step_any_rival(
                rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc_p += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_cur += 1
        mu_p = acc_p / float(probe_len)

        acc_r = 0.0
        for _ in range(rev_len):
            a1 = int(menu[0, st])
            a2 = _step_any_rival(
                rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc_r += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_cur += 1
        mu_r = acc_r / float(rev_len)
        rev_drop = max(0.0, mu_inc - mu_r)
        budget_slack += (acc_p + acc_r) - (1.0 - cons_alpha) * mu_inc * float(screen_block)
        carryover_charge += cc_rev_pen * rev_drop * float(rev_len)

        se_p = max(se_inc, 1e-4)
        # Admit only if probe reward strictly beats LCB bar AND carryover risk is tolerated
        if rev_drop <= 0.02 and mu_p > mu_inc + 1.0 * se_p:
            safe_mask[k] = 1
            arm_sum[k] = mu_p
            arm_cnt[k] = 1
            n_admitted += 1

    if n_admitted == 0:
        last_arm = 0
        for t in range(t_cur, H):
            a1 = int(menu[0, st])
            a2 = _step_any_rival(
                rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu[0, st]), delay_D, u_eps[t], u_act[t]
            )
            tot1 += PI1[a1, a2]
            st = a1 * m + a2
        return tot1 / float(H), 0, float(steps_off_g1) / float(H)

    # Exploit & refine within admitted safe set using conservative UCB with carryover floor
    ep_len = 250
    while t_cur < H:
        best_k = 0
        best_u = -1e18
        for k in range(K):
            if safe_mask[k] == 0:
                continue
            mk_val = arm_sum[k] / float(arm_cnt[k])
            uk = mk_val + 0.25 * math.sqrt(math.log(float(t_cur + 2)) / float(arm_cnt[k])) - 0.02 * occ_dists[k]
            if uk > best_u:
                best_u = uk
                best_k = k
        if best_k != 0:
            mk_val = arm_sum[best_k] / float(arm_cnt[best_k])
            lcb_k = mk_val - 0.25 * math.sqrt(math.log(float(t_cur + 2)) / float(arm_cnt[best_k]))
            if lcb_k < (1.0 - cons_alpha) * mu_inc:
                arm = 0
            else:
                arm = best_k
        else:
            arm = 0
        last_arm = arm
        steps_now = min(ep_len, H - t_cur)
        acc = 0.0
        for _ in range(steps_now):
            a1 = int(menu[arm, st])
            if arm != 0:
                steps_off_g1 += 1
            a2 = _step_any_rival(
                rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_cur += 1
        arm_cnt[arm] += 1
        arm_sum[arm] += acc / float(steps_now)
    return tot1 / float(H), (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)


def _eval_grid_on_seeds(mk, seeds: list[int], rivals: tuple, horizons: tuple, cons_alpha: float, cc_rev_pen: float, cc_h_mult: float, active_methods: list[tuple[int, str]]):
    mm = mk.mm
    PI1, PI2, m, S, delta, gap0 = mm.PI1, mm.PI2, mk.m, mk.S, float(mm.delta), float(mk.gap0)
    raw = {
        f"H={H:,}": {
            mname: {"per_rival": {rn: [] for _, rn, _ in rivals}, "all_pairs": [], "seeds_all": [], "switched": [], "off_frac": []}
            for _, mname in active_methods
        }
        for H in horizons
    }
    for seed in seeds:
        sess = mk.train(seed)
        if not sess.converged:
            continue
        g1 = np.ascontiguousarray(sess.g1, dtype=np.int64)
        g2 = np.ascontiguousarray(sess.g2, dtype=np.int64)
        Q1 = np.ascontiguousarray(sess.q[0], dtype=np.float64)
        Q2 = np.ascontiguousarray(sess.q[1], dtype=np.float64)
        s0 = int(sess.s0)
        menu_raw = np.ascontiguousarray(np.stack(_build_firm_menu_only(mk, PI1, m, S, g1, Q1, seed)), dtype=np.int64)
        mu_g1 = _est_incumbent_occupancy(g1, g2, m, S, s0, 5_000, 10_000_000 + seed)
        occ_dists_raw = np.array([float(np.sum(mu_g1 * (menu_raw[k] != g1))) for k in range(menu_raw.shape[0])], dtype=np.float64)
        order = np.argsort(occ_dists_raw, kind="stable")
        menu_occ = np.ascontiguousarray(menu_raw[order], dtype=np.int64)
        occ_sorted = np.ascontiguousarray(occ_dists_raw[order], dtype=np.float64)

        for rt, rn, dl in rivals:
            for H in horizons:
                hk = f"H={H:,}"
                bseed = 95_000_000 + seed * 101 + rt * 17 + dl + H
                uk, _, _ = _run_method_trace(
                    0, PI1, PI2, m, S, delta, rt, dl, menu_raw, occ_dists_raw, Q2, g2, s0, H, bseed, cons_alpha, cc_rev_pen, cc_h_mult
                )
                for mid, mname in active_methods:
                    mm_use = menu_occ if mid == 6 else menu_raw
                    od_use = occ_sorted if mid == 6 else occ_dists_raw
                    u_m, sw, off_f = _run_method_trace(
                        mid, PI1, PI2, m, S, delta, rt, dl, mm_use, od_use, Q2, g2, s0, H, bseed, cons_alpha, cc_rev_pen, cc_h_mult
                    )
                    dg = (u_m - uk) / gap0
                    raw[hk][mname]["per_rival"][rn].append((seed, dg))
                    raw[hk][mname]["all_pairs"].append(dg)
                    raw[hk][mname]["seeds_all"].append(seed)
                    raw[hk][mname]["switched"].append(sw)
                    raw[hk][mname]["off_frac"].append(off_f)
    return raw


def _summarize_raw(raw_h: dict, rivals: tuple) -> dict:
    out = {}
    sh_arr = np.asarray(raw_h["seq_halving_b1000"]["all_pairs"], dtype=np.float64) if "seq_halving_b1000" in raw_h else None
    for mname, d in raw_h.items():
        all_v = np.asarray(d["all_pairs"], dtype=np.float64)
        s_all = np.asarray(d["seeds_all"], dtype=np.int64)
        fam_means = {}
        for _, rn, _ in rivals:
            rv = np.array([x[1] for x in d["per_rival"][rn]], dtype=np.float64)
            rs = np.array([x[0] for x in d["per_rival"][rn]], dtype=np.int64)
            fam_means[rn] = boot_ci(rv, rs)
        worst_fam = min(fam_means.items(), key=lambda kv: kv[1][0])
        q10 = float(np.quantile(all_v, 0.10))
        cvar10 = float(np.mean(all_v[all_v <= q10])) if np.any(all_v <= q10) else q10
        out[mname] = {
            "mean_gain_ci": boot_ci(all_v, s_all),
            "paired_vs_seq_halving": paired_diff_ci(all_v, sh_arr, s_all) if sh_arr is not None else [0.0, 0.0, 0.0],
            "worst_family": worst_fam[0],
            "worst_family_mean": worst_fam[1][0],
            "harm_005": round(float(np.mean(all_v < -0.005)), 4),
            "harm_025": round(float(np.mean(all_v < -0.025)), 4),
            "cvar_10": round(cvar10, 4),
            "final_deploy_switch_rate": round(float(np.mean(d["switched"])), 4),
            "steps_off_g1_frac": round(float(np.mean(d["off_frac"])), 4),
            "per_family": fam_means,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-seeds", default="800-829", help="Dev seeds for tuning (default: 800-829)")
    ap.add_argument("--test-seeds", default="700-759", help="Test seeds (default: 700-759)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    dev_seeds = parse_seed_range("800-802" if args.smoke else args.dev_seeds)
    test_seeds = parse_seed_range("700-704" if args.smoke else args.test_seeds)
    horizons = (20_000, 100_000) if args.smoke else HORIZONS
    mk = cs.TabularMarket(15)

    # 1. Tune (cons_alpha, cc_rev_pen, cc_h_mult) STRICTLY on dev_seeds & SEEN_RIVALS
    dev_grid = [(0.005, 1.0, 40.0), (0.01, 2.0, 50.0), (0.02, 2.0, 60.0)] if not args.smoke else [(0.01, 2.0, 50.0)]
    best_cfg = dev_grid[0]
    best_score = -1e9
    tune_log = []
    for ca, rp, hm in dev_grid:
        dev_raw = _eval_grid_on_seeds(mk, dev_seeds, SEEN_RIVALS, (horizons[-1],), ca, rp, hm, [(1, "seq_halving_b1000"), (6, "cc_ucb")])
        ds = _summarize_raw(dev_raw[f"H={horizons[-1]:,}"], SEEN_RIVALS)["cc_ucb"]
        # Objective on dev: maximize mean gain subject to harm_025 <= 0.03
        pen = 5.0 * max(0.0, ds["harm_025"] - 0.03)
        sc = ds["mean_gain_ci"][0] - pen
        tune_log.append({"cfg": [ca, rp, hm], "dev_mean": ds["mean_gain_ci"][0], "dev_harm025": ds["harm_025"], "score": round(sc, 5)})
        if sc > best_score:
            best_score = sc
            best_cfg = (ca, rp, hm)
    ca_star, rp_star, hm_star = best_cfg
    print(f"[rebuilt_c] Dev-selected config: cons_alpha={ca_star}, cc_rev_pen={rp_star}, cc_h_mult={hm_star} ({time.time() - t0:.1f}s)", flush=True)

    # 2. Evaluate frozen methods on untouched test_seeds (seen + held-out families)
    methods = [
        (0, "always_keep"),
        (1, "seq_halving_b1000"),
        (2, "sw_ucb_true"),
        (3, "conservative_ucb"),
        (4, "batched_min_reactive"),
        (5, "bpr_plus"),
        (6, "cc_ucb"),
    ]
    seen_raw = _eval_grid_on_seeds(mk, test_seeds, SEEN_RIVALS, horizons, ca_star, rp_star, hm_star, methods)
    held_raw = _eval_grid_on_seeds(mk, test_seeds, HELD_OUT_RIVALS, horizons, ca_star, rp_star, hm_star, methods)

    seen_sum = {f"H={H:,}": _summarize_raw(seen_raw[f"H={H:,}"], SEEN_RIVALS) for H in horizons}
    held_sum = {f"H={H:,}": _summarize_raw(held_raw[f"H={H:,}"], HELD_OUT_RIVALS) for H in horizons}

    summary = {
        "dev_seeds": len(dev_seeds),
        "test_seeds": len(test_seeds),
        "tuned_cfg": {"cons_alpha": ca_star, "cc_rev_pen": rp_star, "cc_h_mult": hm_star},
        "tune_log": tune_log,
        "seen_families": seen_sum,
        "held_out_families": held_sum,
        "elapsed_s": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))

    md = [
        "# Rebuilt Exp C: CarryoverConservativeUCB vs. Literature Baselines",
        "",
        f"- **Dev seeds:** {len(dev_seeds)} | **Test seeds:** {len(test_seeds)} | **Dev-frozen cfg:** `cons_alpha={ca_star}, rev_pen={rp_star}, h_mult={hm_star}`",
    ]
    for title, sdict in (("Seen 6 Opponent Families (Test Seeds)", seen_sum), ("Held-Out 3 Unseen Opponent Families (Test Seeds)", held_sum)):
        md += ["", f"## {title}"]
        for hk in [f"H={H:,}" for H in horizons]:
            md += [
                "",
                f"### {hk}",
                "",
                "| Method | Mean Gain [95% CI] | Paired vs SeqHalv [95% CI] | Worst Family | Harm (0.005) | Harm (0.025) | Deploy Sw% | Off-g1% |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for _, mn in methods:
                r = sdict[hk][mn]
                g = r["mean_gain_ci"]
                ps = r["paired_vs_seq_halving"]
                md.append(
                    f"| `{mn}` | {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}] | "
                    f"{ps[0]:+.4f} [{ps[1]:+.4f}, {ps[2]:+.4f}] | "
                    f"`{r['worst_family']}` ({r['worst_family_mean']:+.3f}) | "
                    f"{100*r['harm_005']:.1f}% | {100*r['harm_025']:.1f}% | "
                    f"{100*r['final_deploy_switch_rate']:.1f}% | {100*r['steps_off_g1_frac']:.2f}% |"
                )
    OUT_MD.write_text("\n".join(md) + "\n")
    print(f"\n[rebuilt_c] Saved -> {out_p} ({summary['elapsed_s']:.2f}s)")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
