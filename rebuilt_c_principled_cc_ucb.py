#!/usr/bin/env python3
"""Rebuilt Experiment C (Round 3): Equal-Footing Tuned Literature Baselines,
True Rival-Type BPR+, Carryover-Charge Ablations, and Safety-Gated Probe-Then-Exploit
on Fresh Untouched Seeds (900-959).

Round 3 Upgrades (Resolving Round 2 Issues #1, #2, #7, #8, #9, #13, #14, #15):
  1. ZERO `g2_ref` in occupancy estimation: `cc_ucb` computes on-path occupancy
     strictly online from the observed states visited during the initial `B0` steps
     against the live evaluated opponent (`counts / B0`).
  2. Exact paper-code alignment on `cc_ucb` admission (`budget_slack - carryover_charge >= 0`
     checked directly inside the arm-admission condition) + built-in ablation
     `cc_ucb_no_charge` + diagnostic `probe_revert_only`.
  3. Equal-footing dev hyperparameter tuning (4-point grid each on `dev_seeds` 800-829
     across H in {20k, 200k} on the 6 seen families) for EVERY tunable method:
       - `seq_halving_tuned` (LCB margin)
       - `sw_ucb_tuned` (Garivier-Moulines global window W & exploration c)
       - `conservative_ucb_tuned` (Wu et al. alpha)
       - `batched_elim_tuned` (doubling batches WITH UCB-LCB arm elimination)
       - `gaussian_bayes_ucb` (accurately named arm-posterior Bayes-UCB)
       - `bpr_true` (Zheng et al. / Hernandez-Leal Bayesian Policy Reuse with dev-estimated
         (T x K) type-performance likelihood matrix & online Bayesian belief tracking)
       - `cc_ucb` & `cc_ucb_no_charge`
       - `gated_probe_exploit` (Option B: offline-trained Q-regime detector + trial/revert
         safety gate + horizon guard)
  4. Tracks three distinct switching indicators for all methods:
       - `any_post_screen_switch`: any post-exploration/post-screen deployment off g1
       - `final_deploy_switch`: final deployed arm != g1
       - `steps_off_g1_frac`: fraction of all H steps choosing arm != g1
  5. Evaluates frozen dev-selected configs on fresh untouched `test_seeds` (`900-959`)
     across all 4 horizons (20k, 50k, 100k, 200k) on both 6 seen and 3 held-out families.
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
from rebuilt_a_paired_persistence import _step_rival_with_crn  # noqa: E402
from stats_utils import boot_ci, paired_diff_ci, parse_seed_range  # noqa: E402

OUT_JSON = HERE / "results" / "rebuilt_c_principled_cc_ucb.json"
OUT_MD = HERE / "results" / "rebuilt_c_principled_cc_ucb.md"

HORIZONS = (20_000, 50_000, 100_000, 200_000)

SEEN_RIVALS = (
    (0, "stationary_eps005", 0),
    (6, "q_continuing", 0),
    (5, "delayed_q_d500", 500),
    (1, "fictitious_play", 0),
    (2, "logit_qre_inertia", 0),
    (3, "wolf_phc", 0),
)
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

    if rtype == 3:  # wolf_phc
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

    if rtype == 4:  # reinforce_pg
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
def _eval_episode_norm_return(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    pol: np.ndarray,
    g1_ref: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    ep_steps: int,
    seed: int,
) -> float:
    np.random.seed(seed)
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    retal_state = np.zeros(2, dtype=np.int64)
    r_min = float(np.min(PI1))
    r_span = max(float(np.max(PI1)) - r_min, 1e-6)
    st = s0
    acc = 0.0
    for t in range(ep_steps):
        a1 = int(pol[st])
        a2 = _step_any_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline,
            retal_state, int(g1_ref[st]), delay_D, np.random.random(), np.random.random()
        )
        acc += (PI1[a1, a2] - r_min) / r_span
        st = a1 * m + a2
    return acc / float(ep_steps)


def _fit_dev_bpr_and_gate_models(mk, dev_seeds: list[int], eval_long_steps: int = 100_000):
    """Fit offline priors STRICTLY on dev_seeds & SEEN_RIVALS:
      1. True BPR+ (T x K) type-performance mean/std matrices (relative to session mu_inc!)
      2. Gated Probe-Then-Exploit linear detector (w_q, thr_q) separating exploitable Q-rivals
         from non-exploitable seen rivals after a 500-step `const_low` probe, plus k_q_star.
    """
    mm = mk.mm
    PI1, PI2, m, S, delta = mm.PI1, mm.PI2, mk.m, mk.S, float(mm.delta)
    r_min = float(np.min(PI1))
    r_span = max(float(np.max(PI1)) - r_min, 1e-6)
    T = len(SEEN_RIVALS)
    K = 8
    bpr_diffs = [[[] for _ in range(K)] for _ in range(T)]

    Xq_pos, Xq_neg = [], []
    q_arm_gains = np.zeros(K, dtype=np.float64)

    for seed in dev_seeds:
        sess = mk.train(seed)
        if not sess.converged:
            continue
        g1 = np.ascontiguousarray(sess.g1, dtype=np.int64)
        g2 = np.ascontiguousarray(sess.g2, dtype=np.int64)
        Q1 = np.ascontiguousarray(sess.q[0], dtype=np.float64)
        Q2 = np.ascontiguousarray(sess.q[1], dtype=np.float64)
        s0 = int(sess.s0)
        menu = _build_firm_menu_only(mk, PI1, m, S, g1, Q1, seed)

        for t_idx, (rt, rn, dl) in enumerate(SEEN_RIVALS):
            base_ret = _eval_episode_norm_return(PI1, PI2, m, S, delta, rt, dl, g1, g1, Q2, g2, s0, 1_500, 71_000_000 + seed * 50 + t_idx)
            base_long = _eval_episode_norm_return(PI1, PI2, m, S, delta, rt, dl, g1, g1, Q2, g2, s0, eval_long_steps, 71_500_000 + seed * 50 + t_idx) if rt == 6 else 0.0
            for k in range(K):
                pol = np.ascontiguousarray(menu[k], dtype=np.int64)
                rk = _eval_episode_norm_return(PI1, PI2, m, S, delta, rt, dl, pol, g1, Q2, g2, s0, 1_500, 72_000_000 + seed * 50 + t_idx * 10 + k)
                bpr_diffs[t_idx][k].append(rk - base_ret)
                if rt == 6:  # long-horizon continuation value on seen Q-learner
                    rk_long = _eval_episode_norm_return(PI1, PI2, m, S, delta, rt, dl, pol, g1, Q2, g2, s0, eval_long_steps, 72_500_000 + seed * 50 + k)
                    q_arm_gains[k] += (rk_long - base_long)

            # Collect 500-step const_low probe observable features relative to B0=250 baseline
            for mc in range(3):
                np.random.seed(73_000_000 + seed * 100 + t_idx * 7 + mc)
                Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2, g2, m, S, rt)
                retal = np.zeros(2, dtype=np.int64)
                st = s0
                inc_r = np.empty(250, dtype=np.float64)
                inc_a2 = np.empty(250, dtype=np.float64)
                for t in range(250):
                    a1 = int(g1[st])
                    a2 = _step_any_rival(rt, t, st, a1, m, PI2, delta, g2, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal, int(g1[st]), dl, np.random.random(), np.random.random())
                    inc_r[t] = (PI1[a1, a2] - r_min) / r_span
                    inc_a2[t] = float(a2)
                    st = a1 * m + a2
                pr_r = np.empty(500, dtype=np.float64)
                pr_a2 = np.empty(500, dtype=np.float64)
                p_clow = menu[5]
                for off in range(500):
                    a1 = int(p_clow[st])
                    a2 = _step_any_rival(rt, 250 + off, st, a1, m, PI2, delta, g2, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal, int(g1[st]), dl, np.random.random(), np.random.random())
                    pr_r[off] = (PI1[a1, a2] - r_min) / r_span
                    pr_a2[off] = float(a2)
                    st = a1 * m + a2
                feat = np.array([
                    np.mean(pr_r) - np.mean(inc_r),
                    np.std(pr_r),
                    np.mean(pr_a2[:250]) - np.mean(inc_a2),
                    np.mean(pr_a2[250:]) - np.mean(pr_a2[:250]),
                    np.std(pr_a2),
                    np.mean(np.abs(pr_a2[1:] - pr_a2[:-1])),
                ], dtype=np.float64)
                # Exploitable Q-learners vs non-exploitable rivals
                if rt == 6:
                    Xq_pos.append(feat)
                else:
                    Xq_neg.append(feat)

    bpr_mu = np.zeros((T, K), dtype=np.float64)
    bpr_sd = np.zeros((T, K), dtype=np.float64)
    for t_idx in range(T):
        for k in range(K):
            arr = np.asarray(bpr_diffs[t_idx][k], dtype=np.float64)
            bpr_mu[t_idx, k] = float(np.mean(arr))
            bpr_sd[t_idx, k] = max(float(np.std(arr)), 0.015)

    Xp = np.asarray(Xq_pos, dtype=np.float64)
    Xn = np.asarray(Xq_neg, dtype=np.float64)
    cov = 0.5 * (np.cov(Xp, rowvar=False) + np.cov(Xn, rowvar=False)) + 1e-4 * np.eye(6)
    wq = np.linalg.solve(cov, np.mean(Xp, axis=0) - np.mean(Xn, axis=0))
    all_s = np.concatenate([Xp @ wq, Xn @ wq])
    s_sd = max(float(np.std(all_s)), 1e-6)
    wq = wq / s_sd
    sp = Xp @ wq
    sn = Xn @ wq
    best_thr, best_j = 0.0, -1e9
    for thr in np.quantile(np.concatenate([sp, sn]), np.linspace(0.1, 0.9, 33)):
        # Emphasize high specificity against non-Q rivals (FPR penalty 2x)
        j = float(np.mean(sp >= thr) - 2.0 * np.mean(sn >= thr))
        if j > best_j:
            best_j = j
            best_thr = float(thr)
    q_arm_gains[0] = -1e9
    kq_star = int(np.argmax(q_arm_gains))
    return bpr_mu, bpr_sd, np.ascontiguousarray(wq, dtype=np.float64), float(best_thr), kq_star


@nb.njit(cache=True)
def _run_method_trace(
    method_id: int,
    # 0=always_keep, 1=seq_halving, 2=sw_ucb, 3=conservative_ucb, 4=batched_elim,
    # 5=gaussian_bayes_ucb, 6=bpr_true, 7=cc_ucb, 8=cc_ucb_no_charge,
    # 9=probe_revert_only, 10=gated_probe_exploit
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    menu_raw: np.ndarray,  # (K, S), row 0 is g1
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    H: int,
    seed: int,
    param1: float,
    param2: float,
    param3: float,
    bpr_mu: np.ndarray,
    bpr_sd: np.ndarray,
    gate_w: np.ndarray,
    gate_thr: float,
    gate_k_star: int,
) -> tuple[float, int, int, float]:
    """Returns (mean_payoff, any_post_screen_switch_flag, final_deploy_switch_flag, steps_off_g1_frac)."""
    np.random.seed(seed)
    u_eps = np.empty(H, dtype=np.float64)
    u_act = np.empty(H, dtype=np.float64)
    for t in range(H):
        u_eps[t] = np.random.random()
        u_act[t] = np.random.random()

    K = menu_raw.shape[0]
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    retal_state = np.zeros(2, dtype=np.int64)
    st = s0
    r_min = float(np.min(PI1))
    r_span = max(float(np.max(PI1)) - r_min, 1e-6)
    tot1 = 0.0
    steps_off_g1 = 0
    any_post_sw = 0
    last_arm = 0

    if method_id == 0:  # always_keep
        for t in range(H):
            a1 = int(menu_raw[0, st])
            a2 = _step_any_rival(
                rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t], u_act[t]
            )
            tot1 += PI1[a1, a2]
            st = a1 * m + a2
        return tot1 / float(H), 0, 0, 0.0

    # Baseline calibration window B0 = min(250, H // 10) — ALSO collects strictly observed state occupancy!
    B0 = min(250, max(50, H // 10))
    inc_sum = 0.0
    inc_sq = 0.0
    inc_a2_sum = 0.0
    obs_state_counts = np.zeros(S, dtype=np.float64)
    for t in range(B0):
        obs_state_counts[st] += 1.0
        a1 = int(menu_raw[0, st])
        a2 = _step_any_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t], u_act[t]
        )
        r1 = PI1[a1, a2]
        rn = (r1 - r_min) / r_span
        inc_sum += rn
        inc_sq += rn * rn
        inc_a2_sum += float(a2)
        tot1 += r1
        st = a1 * m + a2
    mu_inc = inc_sum / float(B0)
    mu_inc_a2 = inc_a2_sum / float(B0)
    var_inc = max(1e-6, (inc_sq / float(B0)) - mu_inc * mu_inc)
    se_inc = math.sqrt(var_inc / float(B0))
    obs_occ = obs_state_counts / float(B0)
    t_cur = B0

    if method_id == 1:  # seq_halving_tuned (param1 = lcb_margin)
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
                    a1 = int(menu_raw[arm, st])
                    if arm != 0:
                        steps_off_g1 += 1
                    a2 = _step_any_rival(
                        rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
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
            deploy_arm = cand if (m_b - 1.65 * se_b > mu_inc + param1) else 0
        else:
            deploy_arm = 0
        last_arm = deploy_arm
        if deploy_arm != 0 and t_cur < H:
            any_post_sw = 1
        for t in range(t_cur, H):
            a1 = int(menu_raw[deploy_arm, st])
            if deploy_arm != 0:
                steps_off_g1 += 1
            a2 = _step_any_rival(
                rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t], u_act[t]
            )
            tot1 += PI1[a1, a2]
            st = a1 * m + a2
        return tot1 / float(H), any_post_sw, (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

    if method_id == 2:  # sw_ucb_tuned (param1 = W_steps, param2 = c_ucb)
        W = max(400, int(param1))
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
                    break
                mk_val = arm_sum[k] / float(arm_cnt[k])
                uk = mk_val + param2 * math.sqrt(math.log(float(max(n_tot_w, 2))) / float(arm_cnt[k]))
                if uk > best_u:
                    best_u = uk
                    arm = k
            last_arm = arm
            if arm != 0:
                any_post_sw = 1
            steps_now = min(ep_len, H - t_cur)
            for _ in range(steps_now):
                a1 = int(menu_raw[arm, st])
                if arm != 0:
                    steps_off_g1 += 1
                a2 = _step_any_rival(
                    rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
                )
                r1 = PI1[a1, a2]
                tot1 += r1
                win_arms[w_idx] = arm
                win_rews[w_idx] = (r1 - r_min) / r_span
                w_idx = (w_idx + 1) % W
                st = a1 * m + a2
                t_cur += 1
        return tot1 / float(H), any_post_sw, (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

    if method_id == 3:  # conservative_ucb_tuned (Wu et al. 2016, param1 = cons_alpha)
        arm_cnt = np.zeros(K, dtype=np.int64)
        arm_sum = np.zeros(K, dtype=np.float64)
        arm_cnt[0] = 1
        arm_sum[0] = mu_inc
        ep_len = 200
        cum_norm_rew = mu_inc * float(B0)
        while t_cur < H:
            best_k = 0
            best_u = -1e18
            for k in range(K):
                if arm_cnt[k] == 0:
                    best_k = k
                    break
                mk_val = arm_sum[k] / float(arm_cnt[k])
                uk = mk_val + 0.30 * math.sqrt(math.log(float(t_cur + 2)) / float(arm_cnt[k]))
                if uk > best_u:
                    best_u = uk
                    best_k = k
            if best_k != 0:
                lcb_cand = 0.0 if arm_cnt[best_k] == 0 else (arm_sum[best_k] / float(arm_cnt[best_k])) - 0.30 * math.sqrt(math.log(float(t_cur + 2)) / float(arm_cnt[best_k]))
                if cum_norm_rew + lcb_cand * float(ep_len) < (1.0 - param1) * mu_inc * float(t_cur + ep_len):
                    arm = 0
                else:
                    arm = best_k
            else:
                arm = 0
            last_arm = arm
            if arm != 0:
                any_post_sw = 1
            steps_now = min(ep_len, H - t_cur)
            acc = 0.0
            for _ in range(steps_now):
                a1 = int(menu_raw[arm, st])
                if arm != 0:
                    steps_off_g1 += 1
                a2 = _step_any_rival(
                    rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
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
        return tot1 / float(H), any_post_sw, (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

    if method_id == 4:  # batched_elim_tuned (Haghtalab-style doubling batches WITH arm elimination; param1 = elim_rad)
        alive = np.ones(K, dtype=np.int64)
        arm_steps = np.zeros(K, dtype=np.int64)
        arm_sum = np.zeros(K, dtype=np.float64)
        arm_steps[0] = B0
        arm_sum[0] = mu_inc * float(B0)
        batch_len = 200
        while t_cur < H:
            n_alive = int(np.sum(alive))
            if n_alive == 1:
                best_k = 0
                for k in range(K):
                    if alive[k] == 1:
                        best_k = k
                        break
                last_arm = best_k
                if best_k != 0:
                    any_post_sw = 1
                for t in range(t_cur, H):
                    a1 = int(menu_raw[best_k, st])
                    if best_k != 0:
                        steps_off_g1 += 1
                    a2 = _step_any_rival(
                        rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t], u_act[t]
                    )
                    tot1 += PI1[a1, a2]
                    st = a1 * m + a2
                return tot1 / float(H), any_post_sw, (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

            for k in range(K):
                if alive[k] == 0 or t_cur >= H:
                    continue
                last_arm = k
                if k != 0:
                    any_post_sw = 1
                steps_now = min(batch_len, H - t_cur)
                acc = 0.0
                for _ in range(steps_now):
                    a1 = int(menu_raw[k, st])
                    if k != 0:
                        steps_off_g1 += 1
                    a2 = _step_any_rival(
                        rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
                    )
                    r1 = PI1[a1, a2]
                    tot1 += r1
                    acc += (r1 - r_min) / r_span
                    st = a1 * m + a2
                    t_cur += 1
                arm_steps[k] += steps_now
                arm_sum[k] += acc

            # Eliminate dominated arms at batch boundary
            max_lcb = -1e18
            for k in range(K):
                if alive[k] == 1 and arm_steps[k] > 0:
                    mk_val = arm_sum[k] / float(arm_steps[k])
                    rad = param1 * math.sqrt(math.log(float(t_cur + 2)) / float(arm_steps[k]) * 200.0)
                    if mk_val - rad > max_lcb:
                        max_lcb = mk_val - rad
            for k in range(K):
                if alive[k] == 1 and arm_steps[k] > 0:
                    mk_val = arm_sum[k] / float(arm_steps[k])
                    rad = param1 * math.sqrt(math.log(float(t_cur + 2)) / float(arm_steps[k]) * 200.0)
                    if mk_val + rad < max_lcb:
                        alive[k] = 0
            if np.sum(alive) == 0:
                alive[0] = 1
            batch_len = min(8_000, batch_len * 2)
        return tot1 / float(H), any_post_sw, (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

    if method_id == 5:  # gaussian_bayes_ucb (accurately named; param1 = beta)
        post_mean = np.full(K, mu_inc, dtype=np.float64)
        post_prec = np.full(K, 10.0, dtype=np.float64)
        ep_len = 250
        while t_cur < H:
            best_k = 0
            best_val = -1e18
            for k in range(K):
                bval = post_mean[k] + param1 / math.sqrt(post_prec[k])
                if bval > best_val:
                    best_val = bval
                    best_k = k
            last_arm = best_k
            if best_k != 0:
                any_post_sw = 1
            steps_now = min(ep_len, H - t_cur)
            acc = 0.0
            for _ in range(steps_now):
                a1 = int(menu_raw[best_k, st])
                if best_k != 0:
                    steps_off_g1 += 1
                a2 = _step_any_rival(
                    rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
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
        return tot1 / float(H), any_post_sw, (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

    if method_id == 6:  # bpr_true (Hernandez-Leal / Zheng et al. BPR+ with explicit opponent-type beliefs; param1 = beta_bpr)
        T_types = bpr_mu.shape[0]
        log_b = np.zeros(T_types, dtype=np.float64)
        belief = np.full(T_types, 1.0 / float(T_types), dtype=np.float64)
        ep_len = 250
        while t_cur < H:
            best_k = 0
            best_val = -1e18
            for k in range(K):
                ev_k = 0.0
                for tau in range(T_types):
                    ev_k += belief[tau] * (bpr_mu[tau, k] + param1 * bpr_sd[tau, k])
                if ev_k > best_val:
                    best_val = ev_k
                    best_k = k
            last_arm = best_k
            if best_k != 0:
                any_post_sw = 1
            steps_now = min(ep_len, H - t_cur)
            acc = 0.0
            for _ in range(steps_now):
                a1 = int(menu_raw[best_k, st])
                if best_k != 0:
                    steps_off_g1 += 1
                a2 = _step_any_rival(
                    rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
                )
                r1 = PI1[a1, a2]
                tot1 += r1
                acc += (r1 - r_min) / r_span
                st = a1 * m + a2
                t_cur += 1
            obs_diff = (acc / float(steps_now)) - mu_inc
            mx_lb = -1e18
            for tau in range(T_types):
                sig = max(bpr_sd[tau, best_k], 0.015)
                ll = -0.5 * ((obs_diff - bpr_mu[tau, best_k]) / sig) ** 2 - math.log(sig)
                log_b[tau] = 0.92 * log_b[tau] + ll
                if log_b[tau] > mx_lb:
                    mx_lb = log_b[tau]
            bsum = 0.0
            for tau in range(T_types):
                belief[tau] = math.exp(log_b[tau] - mx_lb)
                bsum += belief[tau]
            for tau in range(T_types):
                belief[tau] /= bsum
        return tot1 / float(H), any_post_sw, (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

    if method_id == 10:  # gated_probe_exploit (Option B: offline Q-detector + trial/revert safety gate; param1=H_min, param2=c_se)
        if float(H) < param1 or (H - t_cur) < 1500:
            for t in range(t_cur, H):
                a1 = int(menu_raw[0, st])
                a2 = _step_any_rival(
                    rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t], u_act[t]
                )
                tot1 += PI1[a1, a2]
                st = a1 * m + a2
            return tot1 / float(H), 0, 0, 0.0

        # 1. Run 500-step diagnostic `const_low` (arm 5) probe
        pr_r = np.empty(500, dtype=np.float64)
        pr_a2 = np.empty(500, dtype=np.float64)
        for off in range(500):
            a1 = int(menu_raw[5, st])
            steps_off_g1 += 1
            a2 = _step_any_rival(
                rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            pr_r[off] = (r1 - r_min) / r_span
            pr_a2[off] = float(a2)
            st = a1 * m + a2
            t_cur += 1

        diff_a2 = np.mean(np.abs(pr_a2[1:] - pr_a2[:-1]))
        score = (
            gate_w[0] * (np.mean(pr_r) - mu_inc)
            + gate_w[1] * np.std(pr_r)
            + gate_w[2] * (np.mean(pr_a2[:250]) - mu_inc_a2)
            + gate_w[3] * (np.mean(pr_a2[250:]) - np.mean(pr_a2[:250]))
            + gate_w[4] * np.std(pr_a2)
            + gate_w[5] * diff_a2
        )

        deploy_arm = 0
        # 2. Run 150-step revert check back to g1 to guard against grim-trigger / harsh retaliators
        rev_acc = 0.0
        for _ in range(150):
            a1 = int(menu_raw[0, st])
            a2 = _step_any_rival(
                rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            rev_acc += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_cur += 1
        rev_drop = max(0.0, mu_inc - (rev_acc / 150.0))
        # Deploy k_q* ONLY IF Q-detector confidence clears (gate_thr + param2) AND revert drop isn't severe retaliation (<= 0.30)
        if score >= (gate_thr + param2) and rev_drop <= 0.30:
            deploy_arm = gate_k_star

        last_arm = deploy_arm
        if deploy_arm != 0 and t_cur < H:
            any_post_sw = 1
        for t in range(t_cur, H):
            a1 = int(menu_raw[deploy_arm, st])
            if deploy_arm != 0:
                steps_off_g1 += 1
            a2 = _step_any_rival(
                rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t], u_act[t]
            )
            tot1 += PI1[a1, a2]
            st = a1 * m + a2
        return tot1 / float(H), any_post_sw, (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)

    # method_id in (7=cc_ucb, 8=cc_ucb_no_charge, 9=probe_revert_only)
    # Sort strictly online using observed B0 state occupancy `obs_occ` (ZERO `g2_ref`!)
    occ_dists_raw = np.zeros(K, dtype=np.float64)
    for k in range(K):
        acc_d = 0.0
        for s in range(S):
            if menu_raw[k, s] != menu_raw[0, s]:
                acc_d += obs_occ[s]
        occ_dists_raw[k] = acc_d
    # Stable ascending sort keeping arm 0 first
    order = np.arange(K)
    for i in range(1, K):
        for j in range(i + 1, K):
            if occ_dists_raw[order[j]] < occ_dists_raw[order[i]]:
                tmp = order[i]
                order[i] = order[j]
                order[j] = tmp

    cons_alpha = param1
    cc_rev_pen = param2 if method_id == 7 else 0.0
    cc_h_mult = param3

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

    for rank_i in range(1, min(K, 5)):
        k = int(order[rank_i])
        if float(H - t_cur) < cc_h_mult * float(screen_block):
            break
        if budget_slack - carryover_charge < 0.0:
            break
        acc_p = 0.0
        for _ in range(probe_len):
            a1 = int(menu_raw[k, st])
            steps_off_g1 += 1
            a2 = _step_any_rival(
                rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc_p += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_cur += 1
        mu_p = acc_p / float(probe_len)

        acc_r = 0.0
        for _ in range(rev_len):
            a1 = int(menu_raw[0, st])
            a2 = _step_any_rival(
                rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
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
        # Paper-code exact match: check updated budget_slack - carryover_charge >= 0 INSIDE admission!
        if method_id != 9 and rev_drop <= 0.02 and mu_p > mu_inc + 1.0 * se_p and (budget_slack - carryover_charge >= 0.0):
            safe_mask[k] = 1
            arm_sum[k] = mu_p
            arm_cnt[k] = 1
            n_admitted += 1

    if method_id == 9 or n_admitted == 0:
        for t in range(t_cur, H):
            a1 = int(menu_raw[0, st])
            a2 = _step_any_rival(
                rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t], u_act[t]
            )
            tot1 += PI1[a1, a2]
            st = a1 * m + a2
        return tot1 / float(H), 0, 0, float(steps_off_g1) / float(H)

    ep_len = 250
    while t_cur < H:
        best_k = 0
        best_u = -1e18
        for k in range(K):
            if safe_mask[k] == 0:
                continue
            mk_val = arm_sum[k] / float(arm_cnt[k])
            uk = mk_val + 0.25 * math.sqrt(math.log(float(t_cur + 2)) / float(arm_cnt[k])) - 0.02 * occ_dists_raw[k]
            if uk > best_u:
                best_u = uk
                best_k = k
        if best_k != 0:
            mk_val = arm_sum[best_k] / float(arm_cnt[best_k])
            lcb_k = mk_val - 0.25 * math.sqrt(math.log(float(t_cur + 2)) / float(arm_cnt[best_k]))
            arm = 0 if lcb_k < (1.0 - cons_alpha) * mu_inc else best_k
        else:
            arm = 0
        last_arm = arm
        if arm != 0:
            any_post_sw = 1
        steps_now = min(ep_len, H - t_cur)
        acc = 0.0
        for _ in range(steps_now):
            a1 = int(menu_raw[arm, st])
            if arm != 0:
                steps_off_g1 += 1
            a2 = _step_any_rival(
                rtype, t_cur, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state, int(menu_raw[0, st]), delay_D, u_eps[t_cur], u_act[t_cur]
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_cur += 1
        arm_cnt[arm] += 1
        arm_sum[arm] += acc / float(steps_now)
    return tot1 / float(H), any_post_sw, (1 if last_arm != 0 else 0), float(steps_off_g1) / float(H)


def _eval_specs_on_seeds(mk, seeds: list[int], rivals: tuple, horizons: tuple, method_specs: list[tuple], bpr_mu, bpr_sd, gate_w, gate_thr, gate_k_star):
    mm = mk.mm
    PI1, PI2, m, S, delta, gap0 = mm.PI1, mm.PI2, mk.m, mk.S, float(mm.delta), float(mk.gap0)
    raw = {
        f"H={H:,}": {
            mname: {
                "per_rival": {rn: [] for _, rn, _ in rivals},
                "all_pairs": [],
                "seeds_all": [],
                "any_sw": [],
                "final_sw": [],
                "off_frac": [],
            }
            for _, mname, _, _, _ in method_specs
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

        for rt, rn, dl in rivals:
            for H in horizons:
                hk = f"H={H:,}"
                bseed = 95_000_000 + seed * 101 + rt * 17 + dl + H
                uk, _, _, _ = _run_method_trace(
                    0, PI1, PI2, m, S, delta, rt, dl, menu_raw, Q2, g2, s0, H, bseed,
                    0.0, 0.0, 0.0, bpr_mu, bpr_sd, gate_w, gate_thr, gate_k_star
                )
                for mid, mname, p1, p2, p3 in method_specs:
                    u_m, any_sw, fin_sw, off_f = _run_method_trace(
                        mid, PI1, PI2, m, S, delta, rt, dl, menu_raw, Q2, g2, s0, H, bseed,
                        p1, p2, p3, bpr_mu, bpr_sd, gate_w, gate_thr, gate_k_star
                    )
                    dg = (u_m - uk) / gap0
                    raw[hk][mname]["per_rival"][rn].append((seed, dg))
                    raw[hk][mname]["all_pairs"].append(dg)
                    raw[hk][mname]["seeds_all"].append(seed)
                    raw[hk][mname]["any_sw"].append(any_sw)
                    raw[hk][mname]["final_sw"].append(fin_sw)
                    raw[hk][mname]["off_frac"].append(off_f)
    return raw


def _summarize_raw(raw_h: dict, rivals: tuple) -> dict:
    out = {}
    sh_key = "seq_halving_tuned" if "seq_halving_tuned" in raw_h else None
    sh_arr = np.asarray(raw_h[sh_key]["all_pairs"], dtype=np.float64) if sh_key else None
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
            "any_post_screen_switch_rate": round(float(np.mean(d["any_sw"])), 4),
            "final_deploy_switch_rate": round(float(np.mean(d["final_sw"])), 4),
            "steps_off_g1_frac": round(float(np.mean(d["off_frac"])), 4),
            "per_family": fam_means,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-seeds", default="800-829", help="Dev seeds for equal-budget tuning (default: 800-829)")
    ap.add_argument("--test-seeds", default="900-959", help="Fresh untouched test seeds (default: 900-959)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    dev_seeds = parse_seed_range("800-802" if args.smoke else args.dev_seeds)
    test_seeds = parse_seed_range("900-904" if args.smoke else args.test_seeds)
    horizons = (20_000, 100_000) if args.smoke else HORIZONS
    dev_horizons = (horizons[0], horizons[-1])
    mk = cs.TabularMarket(15)

    # 1. Fit offline BPR+ type-performance table & Gated Probe-Exploit detector on dev_seeds
    bpr_mu, bpr_sd, gate_w, gate_thr, gate_k_star = _fit_dev_bpr_and_gate_models(mk, dev_seeds, 60_000 if args.smoke else 150_000)
    print(f"[rebuilt_c_r3] Fit dev BPR+ & Gate detector (k_q*={gate_k_star}, {time.time() - t0:.1f}s)", flush=True)

    # 2. Equal-budget 4-candidate dev hyperparameter search for EVERY tunable method
    # Unified dev objective across (H_short, H_long): average(mean_gain - 0.15 * harm_025)
    candidate_grids = {
        "seq_halving_tuned": [(1, "c0", 0.0, 0.0, 0.0), (1, "c1", 0.005, 0.0, 0.0), (1, "c2", 0.015, 0.0, 0.0), (1, "c3", 0.03, 0.0, 0.0)],
        "sw_ucb_tuned": [(2, "c0", 1000.0, 0.35, 0.0), (2, "c1", 2000.0, 0.30, 0.0), (2, "c2", 5000.0, 0.20, 0.0), (2, "c3", 10000.0, 0.12, 0.0)],
        "conservative_ucb_tuned": [(3, "c0", 0.002, 0.0, 0.0), (3, "c1", 0.005, 0.0, 0.0), (3, "c2", 0.015, 0.0, 0.0), (3, "c3", 0.05, 0.0, 0.0)],
        "batched_elim_tuned": [(4, "c0", 0.15, 0.0, 0.0), (4, "c1", 0.25, 0.0, 0.0), (4, "c2", 0.40, 0.0, 0.0), (4, "c3", 0.60, 0.0, 0.0)],
        "gaussian_bayes_ucb": [(5, "c0", 0.15, 0.0, 0.0), (5, "c1", 0.30, 0.0, 0.0), (5, "c2", 0.45, 0.0, 0.0), (5, "c3", 0.65, 0.0, 0.0)],
        "bpr_true": [(6, "c0", 0.0, 0.0, 0.0), (6, "c1", 0.15, 0.0, 0.0), (6, "c2", 0.35, 0.0, 0.0), (6, "c3", 0.60, 0.0, 0.0)],
        "cc_ucb": [(7, "c0", 0.005, 1.0, 40.0), (7, "c1", 0.01, 2.0, 50.0), (7, "c2", 0.02, 1.0, 30.0), (7, "c3", 0.05, 2.0, 20.0)],
        "gated_probe_exploit": [(10, "c0", 35000.0, 0.0, 0.0), (10, "c1", 35000.0, 0.5, 0.0), (10, "c2", 75000.0, 0.0, 0.0), (10, "c3", 75000.0, 0.5, 0.0)],
    }
    if args.smoke:
        candidate_grids = {k: v[:2] for k, v in candidate_grids.items()}

    all_dev_specs = []
    for mname, clist in candidate_grids.items():
        for mid, cid, p1, p2, p3 in clist:
            all_dev_specs.append((mid, f"{mname}:{cid}", p1, p2, p3))

    dev_raw = _eval_specs_on_seeds(mk, dev_seeds, SEEN_RIVALS, dev_horizons, all_dev_specs, bpr_mu, bpr_sd, gate_w, gate_thr, gate_k_star)
    dev_summaries = {f"H={H:,}": _summarize_raw(dev_raw[f"H={H:,}"], SEEN_RIVALS) for H in dev_horizons}

    selected_params = {}
    tune_log = {}
    for mname, clist in candidate_grids.items():
        best_sc = -1e18
        best_tuple = clist[0]
        tune_log[mname] = []
        for mid, cid, p1, p2, p3 in clist:
            key = f"{mname}:{cid}"
            sc = 0.0
            for H in dev_horizons:
                rs = dev_summaries[f"H={H:,}"][key]
                sc += 0.5 * (rs["mean_gain_ci"][0] - 0.15 * rs["harm_025"])
            tune_log[mname].append({"params": [p1, p2, p3], "dev_utility": round(sc, 5)})
            if sc > best_sc:
                best_sc = sc
                best_tuple = (mid, mname, p1, p2, p3)
        selected_params[mname] = best_tuple
    print(f"[rebuilt_c_r3] Completed equal-budget dev tuning across all 8 method classes ({time.time() - t0:.1f}s)", flush=True)

    cc_p1, cc_p2, cc_p3 = selected_params["cc_ucb"][2], selected_params["cc_ucb"][3], selected_params["cc_ucb"][4]
    frozen_specs = [
        (0, "always_keep", 0.0, 0.0, 0.0),
        selected_params["seq_halving_tuned"],
        selected_params["sw_ucb_tuned"],
        selected_params["conservative_ucb_tuned"],
        selected_params["batched_elim_tuned"],
        selected_params["gaussian_bayes_ucb"],
        selected_params["bpr_true"],
        selected_params["gated_probe_exploit"],
        selected_params["cc_ucb"],
        (8, "cc_ucb_no_charge", cc_p1, 0.0, cc_p3),
        (9, "probe_revert_only", cc_p1, cc_p2, cc_p3),
    ]

    seen_raw = _eval_specs_on_seeds(mk, test_seeds, SEEN_RIVALS, horizons, frozen_specs, bpr_mu, bpr_sd, gate_w, gate_thr, gate_k_star)
    held_raw = _eval_specs_on_seeds(mk, test_seeds, HELD_OUT_RIVALS, horizons, frozen_specs, bpr_mu, bpr_sd, gate_w, gate_thr, gate_k_star)

    seen_sum = {f"H={H:,}": _summarize_raw(seen_raw[f"H={H:,}"], SEEN_RIVALS) for H in horizons}
    held_sum = {f"H={H:,}": _summarize_raw(held_raw[f"H={H:,}"], HELD_OUT_RIVALS) for H in horizons}

    summary = {
        "dev_seeds": len(dev_seeds),
        "test_seeds": len(test_seeds),
        "test_seed_spec": args.test_seeds if not args.smoke else "900-904",
        "gate_k_star": gate_k_star,
        "selected_params": {k: [v[2], v[3], v[4]] for k, v in selected_params.items()},
        "tune_log": tune_log,
        "seen_families": seen_sum,
        "held_out_families": held_sum,
        "elapsed_s": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))

    md = [
        "# Rebuilt Exp C (Round 3): Equal-Footing Tuned Baselines, True BPR+, & Gated Probe-Exploit",
        "",
        f"- **Dev seeds:** {len(dev_seeds)} | **Fresh Test seeds:** {len(test_seeds)} (`{summary['test_seed_spec']}`) | **Equal Dev Grid:** 4 configs/method",
    ]
    for title, sdict in (("Seen 6 Opponent Families (Fresh Test Seeds)", seen_sum), ("Held-Out 3 Unseen Opponent Families (Fresh Test Seeds)", held_sum)):
        md += ["", f"## {title}"]
        for hk in [f"H={H:,}" for H in horizons]:
            md += [
                "",
                f"### {hk}",
                "",
                "| Method | Mean Gain [95% CI] | Paired vs SeqHalv | Worst Family | Harm (0.025) | Any Sw% | Final Sw% | Off-g1% |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for _, mn, _, _, _ in frozen_specs:
                r = sdict[hk][mn]
                g = r["mean_gain_ci"]
                ps = r["paired_vs_seq_halving"]
                md.append(
                    f"| `{mn}` | {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}] | "
                    f"{ps[0]:+.4f} [{ps[1]:+.4f}, {ps[2]:+.4f}] | "
                    f"`{r['worst_family']}` ({r['worst_family_mean']:+.3f}) | "
                    f"{100*r['harm_025']:.1f}% | "
                    f"{100*r['any_post_screen_switch_rate']:.1f}% | "
                    f"{100*r['final_deploy_switch_rate']:.1f}% | {100*r['steps_off_g1_frac']:.2f}% |"
                )
    OUT_MD.write_text("\n".join(md) + "\n")
    print(f"\n[rebuilt_c_r3] Saved -> {out_p} ({summary['elapsed_s']:.2f}s)")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
