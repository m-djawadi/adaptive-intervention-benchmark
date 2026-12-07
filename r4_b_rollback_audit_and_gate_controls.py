#!/usr/bin/env python3
"""Round 4 Experiment B: Canary-and-Rollback Backfire, Gate Missing Controls,
Mahalanobis OOD Guard, Consequential Rollback Approval Audit, and Corrected Distinguishability.

Directly addresses:
  - Reviewer 2 Tier 1 Action #1: Headline canary-and-rollback experiment (`gated` vs
    `gated + monitor-and-revert` vs `always_keep`, with both canonical 2,000-step zero-margin
    canary and dev-tuned `(W_mon, margin_mon)` canary, reported per family worst-first).
  - Reviewer 2 Tier 1 Action #2: Regularized Mahalanobis OOD guard (95th percentile of dev
    Q-positive feature cloud, zero test tuning).
  - Reviewer 1 Priority #2: Consequential rollback approval audit frozen on dev (`800-859`)
    comparing `short_revert_audit`, `pre_probe_z0_audit`, and `matched_crn_audit` (reporting
    false-safe rollbacks, false-safe approvals, missed beneficial switches, and method rank flips).
  - Reviewer 1 Priority #3: All 5 missing gate controls (`passive_detector`, `probe_uncond_revert`,
    `probe_uncond_deploy`, `gated_no_revcheck`, and matched-offline-data `offline_gain_reg_ood`).
  - Reviewer 1 & 2 Distinguishability & Prior Fixes: Uniform mixture sampling for 1-draw-per-root
    Clopper-Pearson bounds, explicit Classifier Advantage (`TPR - FPR`), and prior-free
    break-even stationary share `p_stat^*`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "vendor") not in sys.path:
    sys.path.insert(0, str(HERE / "vendor"))

from r4_shared import (  # noqa: E402
    ALL_RIVALS,
    ARM_NAMES,
    HELD_OUT_RIVALS,
    SEEN_RIVALS,
    _init_rival_state_r4,
    _step_any_rival_r4,
    boot_ci,
    break_even_stationary_prior,
    clopper_pearson_lcb,
    clopper_pearson_ucb,
    compute_probe_features_6d,
    default_workers,
    draw_crn_streams,
    load_calvano_roots,
    maha_sq_6d,
    paired_diff_ci,
    parse_seed_range,
    roll_always_keep_r4,
    summarize_per_family,
)

OUT_JSON = HERE / "results" / "r4_b_rollback_audit_and_gate_controls.json"
OUT_MD = HERE / "results" / "r4_b_rollback_audit_and_gate_controls.md"


@nb.njit(cache=True)
def _collect_dev_probe_and_cont(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    menu: np.ndarray,
    probe_arm: int,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    B0: int,
    Bp: int,
    H_eval: int,
    crn_seed: int,
    burn_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect active probe 6D features, passive 6D features, and paired CRN full-horizon
    gains `delta_keep[k]` for every candidate arm `k in 0..7` deployed after `[0, B0 + Bp)`.
    """
    r_min = float(np.min(PI1))
    r_span = max(float(np.max(PI1)) - r_min, 1e-6)
    u_eps, u_act = draw_crn_streams(H_eval, crn_seed)
    g1 = menu[0]
    keep_avg = roll_always_keep_r4(PI1, PI2, m, S, delta, rtype, delay_D, g1, Q2_init, g2_ref, s0, H_eval, u_eps, u_act, burn_seed)

    # Passive trajectory [0, B0 + Bp)
    Q0, pr0, pa0, oc0, lg0, bs0, ret0 = _init_rival_state_r4(Q2_init, g1, g2_ref, PI2, m, S, s0, rtype, burn_seed)
    st0 = int(s0)
    inc_r0 = np.empty(B0, dtype=np.float64)
    inc_a0 = np.empty(B0, dtype=np.float64)
    pas_r = np.empty(Bp, dtype=np.float64)
    pas_a = np.empty(Bp, dtype=np.float64)
    for t in range(B0):
        a1 = int(g1[st0])
        a2 = _step_any_rival_r4(rtype, t, st0, a1, m, PI2, delta, g2_ref, Q0, pr0, pa0, oc0, lg0, bs0, ret0, a1, delay_D, u_eps[t], u_act[t])
        inc_r0[t] = (PI1[a1, a2] - r_min) / r_span
        inc_a0[t] = float(a2)
        st0 = a1 * m + a2
    for off in range(Bp):
        t = B0 + off
        a1 = int(g1[st0])
        a2 = _step_any_rival_r4(rtype, t, st0, a1, m, PI2, delta, g2_ref, Q0, pr0, pa0, oc0, lg0, bs0, ret0, a1, delay_D, u_eps[t], u_act[t])
        pas_r[off] = (PI1[a1, a2] - r_min) / r_span
        pas_a[off] = float(a2)
        st0 = a1 * m + a2
    feat_passive = compute_probe_features_6d(inc_r0, inc_a0, pas_r, pas_a)

    # Active probe [0, B0 + Bp)
    Qp, prp, pap, ocp, lgp, bsp, retp = _init_rival_state_r4(Q2_init, g1, g2_ref, PI2, m, S, s0, rtype, burn_seed)
    stp = int(s0)
    inc_r = np.empty(B0, dtype=np.float64)
    inc_a = np.empty(B0, dtype=np.float64)
    pr_r = np.empty(Bp, dtype=np.float64)
    pr_a = np.empty(Bp, dtype=np.float64)
    pre_sum = 0.0
    for t in range(B0):
        a1 = int(g1[stp])
        a2 = _step_any_rival_r4(rtype, t, stp, a1, m, PI2, delta, g2_ref, Qp, prp, pap, ocp, lgp, bsp, retp, a1, delay_D, u_eps[t], u_act[t])
        raw_r = PI1[a1, a2]
        pre_sum += raw_r
        inc_r[t] = (raw_r - r_min) / r_span
        inc_a[t] = float(a2)
        stp = a1 * m + a2
    for off in range(Bp):
        t = B0 + off
        a1 = int(menu[probe_arm, stp])
        a1_ref = int(g1[stp])
        a2 = _step_any_rival_r4(rtype, t, stp, a1, m, PI2, delta, g2_ref, Qp, prp, pap, ocp, lgp, bsp, retp, a1_ref, delay_D, u_eps[t], u_act[t])
        raw_r = PI1[a1, a2]
        pre_sum += raw_r
        pr_r[off] = (raw_r - r_min) / r_span
        pr_a[off] = float(a2)
        stp = a1 * m + a2
    feat_active = compute_probe_features_6d(inc_r, inc_a, pr_r, pr_a)

    arm_deltas = np.empty(8, dtype=np.float64)
    for k in range(8):
        Qk = Qp.copy()
        prk = prp.copy()
        pak = pap.copy()
        ock = ocp.copy()
        lgk = lgp.copy()
        bsk = bsp.copy()
        retk = retp.copy()
        stk = stp
        tot_k = pre_sum
        for t in range(B0 + Bp, H_eval):
            a1 = int(menu[k, stk])
            a1_ref = int(g1[stk])
            a2 = _step_any_rival_r4(rtype, t, stk, a1, m, PI2, delta, g2_ref, Qk, prk, pak, ock, lgk, bsk, retk, a1_ref, delay_D, u_eps[t], u_act[t])
            tot_k += PI1[a1, a2]
            stk = a1 * m + a2
        arm_deltas[k] = (tot_k / float(H_eval)) - keep_avg

    return feat_active, feat_passive, arm_deltas


def _fit_linear_detector(X_pos: np.ndarray, X_neg: np.ndarray) -> tuple[np.ndarray, float]:
    d = X_pos.shape[1]
    mu1 = np.mean(X_pos, axis=0)
    mu0 = np.mean(X_neg, axis=0)
    c1 = np.cov(X_pos, rowvar=False) if len(X_pos) > 1 else np.eye(d)
    c0 = np.cov(X_neg, rowvar=False) if len(X_neg) > 1 else np.eye(d)
    sig = 0.5 * (c0 + c1) + 1e-3 * np.eye(d)
    w = np.linalg.solve(sig, mu1 - mu0)
    nrm = float(np.linalg.norm(w))
    if nrm > 1e-12:
        w = w / nrm
    s1 = X_pos @ w
    s0 = X_neg @ w
    cands = np.sort(np.unique(np.concatenate([s0, s1])))
    best_thr, best_obj = 0.0, -1e18
    for thr in cands:
        tpr = float(np.mean(s1 >= thr))
        fpr = float(np.mean(s0 >= thr))
        obj = tpr - 1.5 * fpr
        if obj > best_obj:
            best_obj = obj
            best_thr = float(thr)
    return np.ascontiguousarray(w, dtype=np.float64), float(best_thr)


@nb.njit(cache=True)
def _run_gate_variant_crn(
    variant_id: int,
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
    H: int,
    w_q: np.ndarray,
    thr_q: float,
    w_pass: np.ndarray,
    thr_pass: float,
    k_q_star: int,
    mu_q_pos: np.ndarray,
    inv_cov_q_pos: np.ndarray,
    maha_thr: float,
    W_reg: np.ndarray,
    b_reg: np.ndarray,
    se_reg: np.ndarray,
    W_mon: int,
    margin_mon: float,
    u_eps: np.ndarray,
    u_act: np.ndarray,
    burn_seed: int,
) -> tuple[float, int, int, int, float]:
    """Run one controlled gate/rollback variant under exact paired CRN streams.

    variant_id:
      0: always_keep
      1: gated_probe_exploit (shipped: detector + 150-step revcheck <= 0.30)
      2: gated_ood_guard (+ 95% dev Mahalanobis OOD guard)
      3: gated_canary_rollback_2k (shipped gate + permanent rollback if any W_mon window < mu_inc - margin_mon)
      4: gated_ood_canary_rollback_2k (OOD guard + W_mon canary rollback)
      5: ctrl_passive_detector (passive 500-step detector, no active probe)
      6: ctrl_probe_uncond_revert (500-step const_low probe -> always revert to g1)
      7: ctrl_probe_uncond_deploy (500-step const_low probe -> always deploy k_q_star)
      8: ctrl_gated_no_revcheck (detector only, no 150-step revert check)
      9: ctrl_gated_ood_no_revcheck (detector + OOD guard, no 150-step revert check)
     10: ctrl_offline_gain_reg_ood (ridge gain predictor + OOD guard)

    Returns (avg_payoff, initially_deployed, aborted_by_canary, final_off_g1, steps_off_frac).
    """
    g1 = menu[0]
    if variant_id == 0 or H < 35_000:
        avg = roll_always_keep_r4(PI1, PI2, m, S, delta, rtype, delay_D, g1, Q2_init, g2_ref, s0, H, u_eps, u_act, burn_seed)
        return avg, 0, 0, 0, 0.0

    r_min = float(np.min(PI1))
    r_span = max(float(np.max(PI1)) - r_min, 1e-6)
    Q, pr, pa, oc, lg, bs, ret = _init_rival_state_r4(Q2_init, g1, g2_ref, PI2, m, S, s0, rtype, burn_seed)
    st = int(s0)
    tot = 0.0
    off_steps = 0
    B0 = 250
    Bp = 500
    W_rev = 150

    inc_r = np.empty(B0, dtype=np.float64)
    inc_a = np.empty(B0, dtype=np.float64)
    for t in range(B0):
        a1 = int(g1[st])
        a2 = _step_any_rival_r4(rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pr, pa, oc, lg, bs, ret, a1, delay_D, u_eps[t], u_act[t])
        raw = PI1[a1, a2]
        tot += raw
        inc_r[t] = (raw - r_min) / r_span
        inc_a[t] = float(a2)
        st = a1 * m + a2
    mu_inc = float(np.mean(inc_r))

    pr_r = np.empty(Bp, dtype=np.float64)
    pr_a = np.empty(Bp, dtype=np.float64)
    probe_arm = 0 if variant_id == 5 else 5  # passive (0) vs const_low (5)
    for off in range(Bp):
        t = B0 + off
        a1 = int(menu[probe_arm, st])
        a1_ref = int(g1[st])
        if probe_arm != 0:
            off_steps += 1
        a2 = _step_any_rival_r4(rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pr, pa, oc, lg, bs, ret, a1_ref, delay_D, u_eps[t], u_act[t])
        raw = PI1[a1, a2]
        tot += raw
        pr_r[off] = (raw - r_min) / r_span
        pr_a[off] = float(a2)
        st = a1 * m + a2

    feat = compute_probe_features_6d(inc_r, inc_a, pr_r, pr_a)
    cur_t = B0 + Bp

    # Optional 150-step revert check
    use_revcheck = variant_id in (1, 2, 3, 4)
    rev_drop = 0.0
    if use_revcheck:
        rev_sum = 0.0
        for off in range(W_rev):
            t = cur_t + off
            a1 = int(g1[st])
            a2 = _step_any_rival_r4(rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pr, pa, oc, lg, bs, ret, a1, delay_D, u_eps[t], u_act[t])
            raw = PI1[a1, a2]
            tot += raw
            rev_sum += (raw - r_min) / r_span
            st = a1 * m + a2
        rev_drop = mu_inc - (rev_sum / float(W_rev))
        cur_t += W_rev

    # Decide target deployment arm
    deploy_arm = 0
    d2 = maha_sq_6d(feat, mu_q_pos, inv_cov_q_pos)
    in_dist = d2 <= maha_thr

    if variant_id == 5:
        sc = float(np.sum(w_pass * feat))
        if sc >= thr_pass:
            deploy_arm = k_q_star
    elif variant_id == 6:
        deploy_arm = 0
    elif variant_id == 7:
        deploy_arm = k_q_star
    elif variant_id == 8:
        if float(np.sum(w_q * feat)) >= thr_q:
            deploy_arm = k_q_star
    elif variant_id == 9:
        if float(np.sum(w_q * feat)) >= thr_q and in_dist:
            deploy_arm = k_q_star
    elif variant_id == 10:
        if in_dist:
            best_k = 0
            best_lcb = 0.005
            for k in range(1, 8):
                pred = float(np.sum(W_reg[k] * feat) + b_reg[k]) - 1.28 * float(se_reg[k])
                if pred > best_lcb:
                    best_lcb = pred
                    best_k = k
            deploy_arm = best_k
    else:
        sc = float(np.sum(w_q * feat))
        need_ood = variant_id in (2, 4)
        if sc >= thr_q and rev_drop <= 0.30 and ((not need_ood) or in_dist):
            deploy_arm = k_q_star

    initially_deployed = 1 if deploy_arm != 0 else 0
    use_canary = (variant_id in (3, 4)) and (deploy_arm != 0)
    aborted = 0
    win_acc = 0.0
    win_cnt = 0

    for t in range(cur_t, H):
        a1 = int(menu[deploy_arm, st])
        a1_ref = int(g1[st])
        if deploy_arm != 0:
            off_steps += 1
        a2 = _step_any_rival_r4(rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pr, pa, oc, lg, bs, ret, a1_ref, delay_D, u_eps[t], u_act[t])
        raw = PI1[a1, a2]
        tot += raw
        st = a1 * m + a2

        if use_canary and deploy_arm != 0:
            win_acc += (raw - r_min) / r_span
            win_cnt += 1
            if win_cnt == W_mon:
                if (win_acc / float(W_mon)) < (mu_inc - margin_mon):
                    deploy_arm = 0
                    aborted = 1
                win_acc = 0.0
                win_cnt = 0

    final_off = 1 if deploy_arm != 0 else 0
    return tot / float(H), initially_deployed, aborted, final_off, float(off_steps) / float(H)


@nb.njit(cache=True)
def _audit_single_candidate_arm(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    g1: np.ndarray,
    cand_pol: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    gap0: float,
    H: int,
    crn_seed: int,
    burn_seed: int,
) -> tuple[float, float, float, float, float]:
    """Compare three approval/rollback audit measurements on the exact same CRN stream:
      1. `pre_z0_est`: short canary [B0, B0+1000) minus pre-probe [0, B0) profit
      2. `short_rev_loss`: short 250-step revert drop vs pre-probe [0, B0)
      3. `true_10k_rev_loss`: true matched CRN 10,000-step post-revert fallback loss
      4. `true_H_deploy_gain`: true matched CRN H-step deployment gain over always_keep
      5. `pre_z0_full_est`: full-horizon deploy payoff minus pre-probe [0, B0) profit (drift-confounded!)
    """
    B0 = 250
    Bp = 1000
    W_short = 250
    W_10k = min(10_000, H - B0 - Bp)
    u_eps, u_act = draw_crn_streams(H, crn_seed)

    # Branch Keep
    Qk, prk, pak, ock, lgk, bsk, retk = _init_rival_state_r4(Q2_init, g1, g2_ref, PI2, m, S, s0, rtype, burn_seed)
    sk = int(s0)
    k_tot = 0.0
    k_10k = 0.0
    for t in range(H):
        a1 = int(g1[sk])
        a2 = _step_any_rival_r4(rtype, t, sk, a1, m, PI2, delta, g2_ref, Qk, prk, pak, ock, lgk, bsk, retk, a1, delay_D, u_eps[t], u_act[t])
        r1 = PI1[a1, a2]
        k_tot += r1
        if B0 + Bp <= t < B0 + Bp + W_10k:
            k_10k += r1
        sk = a1 * m + a2

    # Branch Candidate [B0, B0 + Bp), then split into Deploy vs Revert
    Qp, prp, pap, ocp, lgp, bsp, retp = _init_rival_state_r4(Q2_init, g1, g2_ref, PI2, m, S, s0, rtype, burn_seed)
    sp = int(s0)
    z0_sum = 0.0
    can_sum = 0.0
    for t in range(B0):
        a1 = int(g1[sp])
        a2 = _step_any_rival_r4(rtype, t, sp, a1, m, PI2, delta, g2_ref, Qp, prp, pap, ocp, lgp, bsp, retp, a1, delay_D, u_eps[t], u_act[t])
        z0_sum += PI1[a1, a2]
        sp = a1 * m + a2
    for off in range(Bp):
        t = B0 + off
        a1 = int(cand_pol[sp])
        a1_ref = int(g1[sp])
        a2 = _step_any_rival_r4(rtype, t, sp, a1, m, PI2, delta, g2_ref, Qp, prp, pap, ocp, lgp, bsp, retp, a1_ref, delay_D, u_eps[t], u_act[t])
        can_sum += PI1[a1, a2]
        sp = a1 * m + a2

    # Continuation 1: Revert to g1
    Qr, prr, par, ocr, lgr, bsr, retr = Qp.copy(), prp.copy(), pap.copy(), ocp.copy(), lgp.copy(), bsp.copy(), retp.copy()
    sr = sp
    rev_short_sum = 0.0
    rev_10k_sum = 0.0
    for off in range(W_10k):
        t = B0 + Bp + off
        a1 = int(g1[sr])
        a2 = _step_any_rival_r4(rtype, t, sr, a1, m, PI2, delta, g2_ref, Qr, prr, par, ocr, lgr, bsr, retr, a1, delay_D, u_eps[t], u_act[t])
        r1 = PI1[a1, a2]
        if off < W_short:
            rev_short_sum += r1
        rev_10k_sum += r1
        sr = a1 * m + a2

    # Continuation 2: Keep deploying candidate
    dep_tot = z0_sum + can_sum
    sd = sp
    for t in range(B0 + Bp, H):
        a1 = int(cand_pol[sd])
        a1_ref = int(g1[sd])
        a2 = _step_any_rival_r4(rtype, t, sd, a1, m, PI2, delta, g2_ref, Qp, prp, pap, ocp, lgp, bsp, retp, a1_ref, delay_D, u_eps[t], u_act[t])
        dep_tot += PI1[a1, a2]
        sd = a1 * m + a2

    mu_z0 = z0_sum / float(B0)
    pre_z0_canary_est = ((can_sum / float(Bp)) - mu_z0) / gap0
    short_rev_loss = (mu_z0 - (rev_short_sum / float(W_short))) / gap0
    true_10k_rev_loss = ((k_10k / float(W_10k)) - (rev_10k_sum / float(W_10k))) / gap0
    true_H_deploy_gain = ((dep_tot / float(H)) - (k_tot / float(H))) / gap0
    pre_z0_full_est = ((dep_tot / float(H)) - mu_z0) / gap0
    return pre_z0_canary_est, short_rev_loss, true_10k_rev_loss, true_H_deploy_gain, pre_z0_full_est


def _fit_dev_models_b(mk, dev_roots, H_dev: int = 120_000):
    mm = mk.mm
    PI1, PI2, m, S, delta = mm.PI1, mm.PI2, mk.m, mk.S, float(mm.delta)
    Xq_pos, Xq_neg = [], []
    Xp_pos, Xp_neg = [], []
    X_all, Y_all = [], []
    q_gains = np.zeros(8, dtype=np.float64)

    for r in dev_roots:
        burn_seed = 900_000 + r.seed * 37
        for rt, rname, dl in SEEN_RIVALS:
            for mc in range(2):
                cseed = 210_000_000 + r.seed * 500 + rt * 30 + mc
                fa, fp, adelta = _collect_dev_probe_and_cont(
                    PI1, PI2, m, S, delta, rt, dl, r.menu, 5, r.Q2, r.g2, r.s0, 250, 500, H_dev, cseed, burn_seed
                )
                norm_deltas = adelta / r.gap0
                X_all.append(fa)
                Y_all.append(norm_deltas)
                if rt == 6:
                    Xq_pos.append(fa)
                    Xp_pos.append(fp)
                    q_gains += norm_deltas
                else:
                    Xq_neg.append(fa)
                    Xp_neg.append(fp)

    Xq_pos_arr = np.asarray(Xq_pos, dtype=np.float64)
    Xq_neg_arr = np.asarray(Xq_neg, dtype=np.float64)
    Xp_pos_arr = np.asarray(Xp_pos, dtype=np.float64)
    Xp_neg_arr = np.asarray(Xp_neg, dtype=np.float64)

    w_q, thr_q = _fit_linear_detector(Xq_pos_arr, Xq_neg_arr)
    w_pass, thr_pass = _fit_linear_detector(Xp_pos_arr, Xp_neg_arr)
    k_q_star = int(np.argmax(q_gains))
    if k_q_star == 0:
        k_q_star = 4

    # 5-fold root-grouped out-of-fold regularized Mahalanobis OOD guard on dev Q-positive cloud (95th percentile!)
    mu_q_pos = np.ascontiguousarray(np.mean(Xq_pos_arr, axis=0), dtype=np.float64)
    n_qp = len(Xq_pos_arr)
    raw_cov = np.cov(Xq_pos_arr, rowvar=False) if n_qp > 2 else np.eye(6)
    shrink = 0.02 if n_qp >= 30 else 0.25
    diag_cov = np.diag(np.maximum(np.diag(raw_cov), 1e-4))
    cov_q_reg = (1.0 - shrink) * raw_cov + shrink * diag_cov + 1e-4 * np.eye(6)
    inv_cov_q_pos = np.ascontiguousarray(np.linalg.inv(cov_q_reg), dtype=np.float64)

    n_folds = min(5, max(2, n_qp // 2))
    fold_indices = np.array_split(np.arange(n_qp), n_folds)
    oof_d2 = []
    for f_idx in fold_indices:
        mask = np.ones(n_qp, dtype=bool)
        mask[f_idx] = False
        X_tr = Xq_pos_arr[mask]
        X_ho = Xq_pos_arr[~mask]
        if len(X_tr) >= 12:
            mu_tr = np.mean(X_tr, axis=0)
            c_tr = np.cov(X_tr, rowvar=False)
            c_tr_reg = (1.0 - shrink) * c_tr + shrink * np.diag(np.maximum(np.diag(c_tr), 1e-4)) + 1e-4 * np.eye(6)
            ic_tr = np.linalg.inv(c_tr_reg)
            for xh in X_ho:
                oof_d2.append(maha_sq_6d(xh, mu_tr, ic_tr))
        else:
            for xh in X_ho:
                oof_d2.append(maha_sq_6d(xh, mu_q_pos, inv_cov_q_pos))
    maha_thr_95 = float(np.percentile(np.asarray(oof_d2, dtype=np.float64), 95.0))

    # Matched-offline-data Ridge regressor for net gain of all 8 arms
    X_mat = np.asarray(X_all, dtype=np.float64)
    Y_mat = np.asarray(Y_all, dtype=np.float64)
    X_aug = np.hstack([X_mat, np.ones((len(X_mat), 1), dtype=np.float64)])
    reg = 1.0 * np.eye(7, dtype=np.float64)
    reg[6, 6] = 1e-6
    B_coef = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Y_mat)  # (7, 8)
    preds = X_aug @ B_coef
    resids = Y_mat - preds
    W_reg = np.ascontiguousarray(B_coef[:6, :].T, dtype=np.float64)
    b_reg = np.ascontiguousarray(B_coef[6, :], dtype=np.float64)
    se_reg = np.ascontiguousarray(np.std(resids, axis=0) / max(1.0, np.sqrt(len(X_mat) / 6.0)), dtype=np.float64)

    # Tune canary (W_mon, margin_mon) on subset of dev roots
    canary_grid = [(1000, 0.0), (2000, 0.0), (2000, 0.025), (4000, 0.05)]
    best_can, best_can_score = (2000, 0.0), -1e18
    sub_dev = dev_roots[: min(20, len(dev_roots))]
    for wm, mm_arg in canary_grid:
        g_vals = []
        for r in sub_dev:
            bseed = 900_000 + r.seed * 37
            for rt, _, dl in SEEN_RIVALS:
                ue, ua = draw_crn_streams(H_dev, 220_000_000 + r.seed * 100 + rt)
                kv = roll_always_keep_r4(PI1, PI2, m, S, delta, rt, dl, r.g1, r.Q2, r.g2, r.s0, H_dev, ue, ua, bseed)
                dv, _, _, _, _ = _run_gate_variant_crn(
                    3, PI1, PI2, m, S, delta, rt, dl, r.menu, r.Q2, r.g2, r.s0, H_dev,
                    w_q, thr_q, w_pass, thr_pass, k_q_star, mu_q_pos, inv_cov_q_pos, maha_thr_95,
                    W_reg, b_reg, se_reg, wm, mm_arg, ue, ua, bseed
                )
                g_vals.append((dv - kv) / r.gap0)
        gv = np.asarray(g_vals, dtype=np.float64)
        sc = float(np.mean(gv) - 0.15 * np.mean(gv < -0.025))
        if sc > best_can_score:
            best_can_score = sc
            best_can = (wm, mm_arg)

    return {
        "w_q": w_q,
        "thr_q": thr_q,
        "w_pass": w_pass,
        "thr_pass": thr_pass,
        "k_q_star": k_q_star,
        "mu_q_pos": mu_q_pos,
        "inv_cov_q_pos": inv_cov_q_pos,
        "maha_thr_95": maha_thr_95,
        "W_reg": W_reg,
        "b_reg": b_reg,
        "se_reg": se_reg,
        "best_canary": best_can,
    }


VARIANTS_B = (
    (0, "always_keep"),
    (1, "gated_probe_exploit"),
    (2, "gated_ood_guard"),
    (3, "gated_canary_rollback_2k"),
    (4, "gated_ood_canary_rollback_2k"),
    (11, "gated_dev_tuned_canary"),
    (5, "ctrl_passive_detector"),
    (6, "ctrl_probe_uncond_revert"),
    (7, "ctrl_probe_uncond_deploy"),
    (8, "ctrl_gated_no_revcheck"),
    (9, "ctrl_gated_ood_no_revcheck"),
    (10, "ctrl_offline_gain_reg_ood"),
)


def _eval_one_test_root_b(task: tuple) -> dict:
    r_dict, PI1, PI2, m, S, delta, H, mod, n_mc_crn = task
    seed = int(r_dict["seed"])
    g1 = r_dict["g1"]
    g2 = r_dict["g2"]
    Q2 = r_dict["Q2"]
    s0 = int(r_dict["s0"])
    gap0 = float(r_dict["gap0"])
    menu = r_dict["menu"]
    bseed = 900_000 + seed * 37
    wm_dev, mm_dev = mod["best_canary"]

    var_res = {vname: {} for _, vname in VARIANTS_B}
    pre_z0_ranking_scores = {vname: [] for _, vname in VARIANTS_B}
    audit_rows = []

    # Distinguishability / mixture-sampled 1-draw-per-root hits
    dist_hits = {"stat_pos": 0, "unseen_q_pos": 0, "seen_non_q_pos": 0}
    non_q_group = (SEEN_RIVALS[2], SEEN_RIVALS[3], SEEN_RIVALS[4], SEEN_RIVALS[5])
    pick_non_q = non_q_group[int((seed * 131 + 7) % len(non_q_group))]

    for rt, rname, dl in ALL_RIVALS:
        v_gains = {vname: [] for _, vname in VARIANTS_B}
        v_init = {vname: [] for _, vname in VARIANTS_B}
        v_abort = {vname: [] for _, vname in VARIANTS_B}
        v_final = {vname: [] for _, vname in VARIANTS_B}

        for mc in range(n_mc_crn):
            cseed = 250_000_000 + seed * 2000 + rt * 50 + mc
            ue, ua = draw_crn_streams(H, cseed)
            kv = roll_always_keep_r4(PI1, PI2, m, S, delta, rt, dl, g1, Q2, g2, s0, H, ue, ua, bseed)

            # Pre-probe z0 mean for ranking comparison on mc==0
            z0_mu = kv
            if mc == 0:
                Qz, prz, paz, ocz, lgz, bsz, retz = _init_rival_state_r4(Q2, g1, g2, PI2, m, S, s0, rt, bseed)
                sz = s0
                zs = 0.0
                for tz in range(250):
                    a1z = int(g1[sz])
                    a2z = _step_any_rival_r4(rt, tz, sz, a1z, m, PI2, delta, g2, Qz, prz, paz, ocz, lgz, bsz, retz, a1z, dl, ue[tz], ua[tz])
                    zs += PI1[a1z, a2z]
                    sz = a1z * m + a2z
                z0_mu = zs / 250.0

            for vid, vname in VARIANTS_B:
                real_vid = 3 if vid == 11 else vid
                wm = wm_dev if vid == 11 else 2000
                mm_arg = mm_dev if vid == 11 else 0.0
                dv, indep, abrt, foff, _ = _run_gate_variant_crn(
                    real_vid, PI1, PI2, m, S, delta, rt, dl, menu, Q2, g2, s0, H,
                    mod["w_q"], mod["thr_q"], mod["w_pass"], mod["thr_pass"], mod["k_q_star"],
                    mod["mu_q_pos"], mod["inv_cov_q_pos"], mod["maha_thr_95"],
                    mod["W_reg"], mod["b_reg"], mod["se_reg"], wm, mm_arg, ue, ua, bseed
                )
                v_gains[vname].append((dv - kv) / gap0)
                v_init[vname].append(indep)
                v_abort[vname].append(abrt)
                v_final[vname].append(foff)
                if mc == 0:
                    pre_z0_ranking_scores[vname].append((dv - z0_mu) / gap0)
                    if vid == 8:  # pure detector hit on mc==0 (1 independent draw per root!)
                        if rt == 0:
                            dist_hits["stat_pos"] = indep
                        elif rt == 9:
                            dist_hits["unseen_q_pos"] = indep
                        if (rt, rname, dl) == pick_non_q:
                            dist_hits["seen_non_q_pos"] = indep

        for _, vname in VARIANTS_B:
            var_res[vname][rname] = {
                "gain": float(np.mean(v_gains[vname])),
                "init_dep": float(np.mean(v_init[vname])),
                "aborted": float(np.mean(v_abort[vname])),
                "final_off": float(np.mean(v_final[vname])),
            }

        # Candidate approval & rollback audit across key arms (own_myopic=1, undercut-2=4, const_low=5)
        for k_arm in (1, 4, 5):
            aseed = 280_000_000 + seed * 1000 + rt * 20 + k_arm
            can_est, srev_loss, t10k_loss, th_gain, pz0_full = _audit_single_candidate_arm(
                PI1, PI2, m, S, delta, rt, dl, g1, menu[k_arm], Q2, g2, s0, gap0, H, aseed, bseed
            )
            audit_rows.append(
                {
                    "seed": seed,
                    "family": rname,
                    "arm": ARM_NAMES[k_arm],
                    "pre_z0_canary_est": can_est,
                    "short_rev_loss": srev_loss,
                    "true_10k_rev_loss": t10k_loss,
                    "true_H_deploy_gain": th_gain,
                    "pre_z0_full_est": pz0_full,
                }
            )

    return {
        "seed": seed,
        "variants": var_res,
        "pre_z0_scores": {k: float(np.mean(v)) for k, v in pre_z0_ranking_scores.items()},
        "audit_rows": audit_rows,
        "dist_hits": dist_hits,
    }


def run_r4_b(dev_seeds: list[int], test_seeds: list[int], H: int, n_mc_crn: int, workers: int):
    t0 = time.time()
    mk, dev_roots = load_calvano_roots(dev_seeds, workers=workers)
    _, test_roots = load_calvano_roots(test_seeds, workers=workers)
    mm = mk.mm
    PI1, PI2, m, S, delta = mm.PI1, mm.PI2, mk.m, mk.S, float(mm.delta)

    mod = _fit_dev_models_b(mk, dev_roots, H_dev=min(H, 120_000))

    tasks = [
        (
            {
                "seed": r.seed,
                "g1": r.g1,
                "g2": r.g2,
                "Q2": r.Q2,
                "s0": r.s0,
                "gap0": r.gap0,
                "menu": r.menu,
            },
            PI1,
            PI2,
            m,
            S,
            delta,
            H,
            mod,
            n_mc_crn,
        )
        for r in test_roots
    ]
    if workers <= 1 or len(tasks) <= 2:
        per_root = [_eval_one_test_root_b(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            per_root = list(ex.map(_eval_one_test_root_b, tasks))

    seen_names = [rn for _, rn, _ in SEEN_RIVALS]
    held_names = [rn for _, rn, _ in HELD_OUT_RIVALS]
    root_ids = np.array([r["seed"] for r in per_root], dtype=np.int64)
    n_roots = len(per_root)

    variant_summaries = {}
    for _, vname in VARIANTS_B:
        seen_g = {fn: [r["variants"][vname][fn]["gain"] for r in per_root] for fn in seen_names}
        seen_r = {fn: [r["seed"] for r in per_root] for fn in seen_names}
        held_g = {fn: [r["variants"][vname][fn]["gain"] for r in per_root] for fn in held_names}
        held_r = {fn: [r["seed"] for r in per_root] for fn in held_names}

        abort_q_cont = float(np.mean([r["variants"][vname]["q_continuing"]["aborted"] for r in per_root]))
        init_q_cont = float(np.mean([r["variants"][vname]["q_continuing"]["init_dep"] for r in per_root]))
        abort_q_const = float(np.mean([r["variants"][vname]["q_const_eps005"]["aborted"] for r in per_root]))
        init_q_const = float(np.mean([r["variants"][vname]["q_const_eps005"]["init_dep"] for r in per_root]))

        stat_mu = float(np.mean(seen_g["stationary_eps005"]))
        qconst_mu = float(np.mean(held_g["q_const_eps005"]))

        variant_summaries[vname] = {
            "seen_summary": summarize_per_family(seen_g, seen_r),
            "held_out_summary": summarize_per_family(held_g, held_r),
            "q_continuing_init_deploy_rate": round(init_q_cont, 4),
            "q_continuing_canary_abort_rate": round(abort_q_cont, 4),
            "q_const_init_deploy_rate": round(init_q_const, 4),
            "q_const_canary_abort_rate": round(abort_q_const, 4),
            "break_even_stationary_prior_vs_unseen_q": (
                round(break_even_stationary_prior(stat_mu, qconst_mu), 4)
                if break_even_stationary_prior(stat_mu, qconst_mu) is not None
                else None
            ),
        }

    # Key paired differences (root-clustered)
    def _pooled_root_means(vname: str, fnames: list[str]) -> np.ndarray:
        return np.array([np.mean([r["variants"][vname][fn]["gain"] for fn in fnames]) for r in per_root], dtype=np.float64)

    g_ship_held = _pooled_root_means("gated_probe_exploit", held_names)
    g_ood_held = _pooled_root_means("gated_ood_guard", held_names)
    g_can_q = np.array([r["variants"]["gated_canary_rollback_2k"]["q_continuing"]["gain"] for r in per_root], dtype=np.float64)
    g_ship_q = np.array([r["variants"]["gated_probe_exploit"]["q_continuing"]["gain"] for r in per_root], dtype=np.float64)

    if np.allclose(g_ood_held, g_ship_held):
        p_ood_vs_ship = 1.0
    else:
        try:
            p_ood_vs_ship = float(wilcoxon(g_ood_held - g_ship_held).pvalue)
        except ValueError:
            p_ood_vs_ship = 1.0
    if np.allclose(g_can_q, 0.0):
        p_canary_backfire = 1.0
    else:
        try:
            p_canary_backfire = float(wilcoxon(g_can_q).pvalue)
        except ValueError:
            p_canary_backfire = 1.0

    # Rollback & Approval Decision-Reversal Audit
    all_audits = [row for r in per_root for row in r["audit_rows"]]
    srev = np.array([a["short_rev_loss"] for a in all_audits], dtype=np.float64)
    t10k = np.array([a["true_10k_rev_loss"] for a in all_audits], dtype=np.float64)
    can_est = np.array([a["pre_z0_canary_est"] for a in all_audits], dtype=np.float64)
    th_gain = np.array([a["true_H_deploy_gain"] for a in all_audits], dtype=np.float64)
    pz0_full = np.array([a["pre_z0_full_est"] for a in all_audits], dtype=np.float64)

    # 1. False-safe rollback certification: short revert check says loss <= 0.025, true 10k CRN loss > 0.025
    short_cert_safe = srev <= 0.025
    false_safe_rollbacks = float(np.mean(t10k[short_cert_safe] > 0.025)) if np.any(short_cert_safe) else 0.0
    # 2. False-safe deployment approval by pre-z0 full check vs true matched CRN
    pz0_approved = pz0_full > 0.01
    false_safe_pz0_approvals = float(np.mean(th_gain[pz0_approved] < -0.025)) if np.any(pz0_approved) else 0.0
    # 3. Missed beneficial switches (false aborts) by short canary (canary < 0 while true H gain > +0.05)
    truly_beneficial = th_gain > 0.05
    missed_beneficial_canary = float(np.mean(can_est[truly_beneficial] < 0.0)) if np.any(truly_beneficial) else 0.0

    # 4. Method ranking under pre-probe z0 comparator vs matched CRN comparator
    vnames_only = [vn for _, vn in VARIANTS_B]
    true_rank_means = np.array([float(np.mean(_pooled_root_means(vn, seen_names + held_names))) for vn in vnames_only])
    pz0_rank_means = np.array([float(np.mean([r["pre_z0_scores"][vn] for r in per_root])) for vn in vnames_only])
    rank_corr, _ = spearmanr(true_rank_means, pz0_rank_means)
    top1_matched = vnames_only[int(np.argmax(true_rank_means))]
    top1_pre_z0 = vnames_only[int(np.argmax(pz0_rank_means))]

    # Corrected 1-draw-per-root Clopper-Pearson classifier advantage (`TPR - FPR`)
    k0_stat = int(sum(r["dist_hits"]["stat_pos"] for r in per_root))
    k1_uq = int(sum(r["dist_hits"]["unseen_q_pos"] for r in per_root))
    k1_nq = int(sum(r["dist_hits"]["seen_non_q_pos"] for r in per_root))
    adv_uq_hat = (k1_uq / n_roots) - (k0_stat / n_roots)
    adv_uq_lcb = max(0.0, clopper_pearson_lcb(k1_uq, n_roots, 0.0125) - clopper_pearson_ucb(k0_stat, n_roots, 0.0125))
    adv_nq_hat = abs((k1_nq / n_roots) - (k0_stat / n_roots))
    adv_nq_lcb = max(
        0.0,
        clopper_pearson_lcb(k1_nq, n_roots, 0.0125) - clopper_pearson_ucb(k0_stat, n_roots, 0.0125),
        clopper_pearson_lcb(n_roots - k1_nq, n_roots, 0.0125) - clopper_pearson_ucb(n_roots - k0_stat, n_roots, 0.0125),
    )

    out = {
        "experiment": "r4_b_rollback_audit_and_gate_controls",
        "dev_seeds": [r.seed for r in dev_roots],
        "test_seeds": [r["seed"] for r in per_root],
        "H": H,
        "n_mc_crn": n_mc_crn,
        "dev_selected_k_q_star": ARM_NAMES[mod["k_q_star"]],
        "dev_maha_thr_95": round(mod["maha_thr_95"], 4),
        "dev_selected_canary": {"W_mon": mod["best_canary"][0], "margin": mod["best_canary"][1]},
        "paired_contrasts": {
            "ood_guard_minus_shipped_held_out_ci": paired_diff_ci(g_ood_held, g_ship_held, root_ids),
            "ood_guard_vs_shipped_wilcoxon_p": round(p_ood_vs_ship, 6),
            "canary_rollback_on_q_continuing_ci": boot_ci(g_can_q, root_ids),
            "shipped_on_q_continuing_ci": boot_ci(g_ship_q, root_ids),
            "canary_below_always_keep_wilcoxon_p": round(p_canary_backfire, 6),
        },
        "rollback_approval_audit": {
            "n_candidate_trials": len(all_audits),
            "false_safe_rollback_cert_rate": round(false_safe_rollbacks, 4),
            "false_safe_pre_z0_approval_rate": round(false_safe_pz0_approvals, 4),
            "missed_beneficial_switch_canary_rate": round(missed_beneficial_canary, 4),
            "method_rank_spearman_matched_vs_pre_z0": round(float(rank_corr), 4),
            "top1_method_matched_crn": top1_matched,
            "top1_method_pre_z0": top1_pre_z0,
        },
        "classifier_advantage_audit": {
            "unseen_q_const_vs_stationary": {
                "covered_distribution": "50% stationary_eps005 vs 50% held-out q_const_eps005 (1 independent draw/root)",
                "youden_J_hat": round(adv_uq_hat, 4),
                "cp_lcb95_indep": round(adv_uq_lcb, 4),
            },
            "seen_non_q_mixture_vs_stationary": {
                "covered_distribution": "50% stationary_eps005 vs 50% uniform mixture(delayed_q_d500, FP, QRE, WoLF-PHC)",
                "youden_J_abs_hat": round(adv_nq_hat, 4),
                "cp_lcb95_indep": round(adv_nq_lcb, 4),
            },
        },
        "variants": variant_summaries,
        "elapsed_s": round(time.time() - t0, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))

    lines = [
        "# Round 4 Exp B: Canary-and-Rollback Backfire, Gate Controls & Approval Decision Audit",
        "",
        f"- **Dev Roots:** {len(dev_roots)} | **Fresh Test Roots:** {n_roots} | **H:** {H:,} | **CRN/cell:** {n_mc_crn} | **Elapsed:** {out['elapsed_s']}s",
        f"- **Canary-and-Rollback Backfire on `q_continuing`:** `gated_probe_exploit` `{boot_ci(g_ship_q, root_ids)[0]:+.4f}` -> `gated_canary_rollback_2k` `{boot_ci(g_can_q, root_ids)[0]:+.4f}` (abort rate `{variant_summaries['gated_canary_rollback_2k']['q_continuing_canary_abort_rate']*100:.1f}%`, Wilcoxon vs keep `p={p_canary_backfire:.6f}`)",
        f"- **Mahalanobis OOD Guard (Held-out 3 families):** Held-out severe harm `{variant_summaries['gated_probe_exploit']['held_out_summary']['pooled_harm_ci'][0]*100:.1f}%` -> `{variant_summaries['gated_ood_guard']['held_out_summary']['pooled_harm_ci'][0]*100:.1f}%`, Held-out gain `{variant_summaries['gated_probe_exploit']['held_out_summary']['pooled_mean_ci'][0]:+.4f}` -> `{variant_summaries['gated_ood_guard']['held_out_summary']['pooled_mean_ci'][0]:+.4f}` (`p={p_ood_vs_ship:.6f}`)",
        f"- **Approval Decision Audit (N={len(all_audits)}):** False-safe short rollbacks `{false_safe_rollbacks*100:.1f}%` | Missed beneficial switches under short canary `{missed_beneficial_canary*100:.1f}%` | False-safe pre-z0 approvals `{false_safe_pz0_approvals*100:.1f}%` | Top-1 matched `{top1_matched}` vs pre-z0 `{top1_pre_z0}`",
        "",
        "## Controlled Gate Variants & Canary Rollback (Worst Family First)",
        "",
        "| Variant | Seen Mean [95% CI] | Seen Harm | Seen Worst Family | Held-Out Mean [95% CI] | Held-Out Harm | Held-Out Worst Family | Break-Even p_stat* |",
        "|---|---:|---:|---|---:|---:|---|---:|",
    ]
    for _, vname in VARIANTS_B:
        vs = variant_summaries[vname]
        ss = vs["seen_summary"]
        hs = vs["held_out_summary"]
        pstar = f"{vs['break_even_stationary_prior_vs_unseen_q']*100:.1f}%" if vs["break_even_stationary_prior_vs_unseen_q"] is not None else "n/a"
        lines.append(
            f"| `{vname}` | {ss['pooled_mean_ci'][0]:+.4f} [{ss['pooled_mean_ci'][1]:+.4f},{ss['pooled_mean_ci'][2]:+.4f}] | "
            f"{ss['pooled_harm_ci'][0]*100:.1f}% | `{ss['worst_family']}` ({ss['worst_family_mean_ci'][0]:+.3f}) | "
            f"{hs['pooled_mean_ci'][0]:+.4f} [{hs['pooled_mean_ci'][1]:+.4f},{hs['pooled_mean_ci'][2]:+.4f}] | "
            f"{hs['pooled_harm_ci'][0]*100:.1f}% | `{hs['worst_family']}` ({hs['worst_family_mean_ci'][0]:+.3f}) | {pstar} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-seeds", type=str, default="800-859")
    ap.add_argument("--test-seeds", type=str, default="1000-1099")
    ap.add_argument("--H", type=int, default=200_000)
    ap.add_argument("--mc-traj", type=int, default=8)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_r4_b([800, 801, 802, 803], [1000, 1001, 1002, 1003], H=40_000, n_mc_crn=1, workers=1)
    else:
        run_r4_b(parse_seed_range(args.dev_seeds), parse_seed_range(args.test_seeds), H=args.H, n_mc_crn=args.mc_traj, workers=args.workers)


if __name__ == "__main__":
    main()
