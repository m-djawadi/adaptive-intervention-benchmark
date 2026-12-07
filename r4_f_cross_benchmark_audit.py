#!/usr/bin/env python3
"""Round 4 Experiment F: Independent Multi-Environment Rollback & Approval Benchmark
(Banchio-Skrzypacz First-Price Sealed-Bid Auctions, Common-Pool Resource Congestion Game,
and Cournot Quantities via `counterplay` & `benchmark_api`).

Directly addresses:
  - Reviewer 1 Priority #2 ("Run a rollback audit that can change an approval decision...
    Evaluate this in Bertrand and one independently implemented environment with opponents
    that update during evaluation"):
      * Evaluates three distinct strategic environments outside Bertrand pricing:
          1. `first_price_auction`: Banchio & Skrzypacz (AER 2022) repeated sealed-bid
             first-price auction (`vendor/counterplay/games/auction.py`, m=13 bids), where
             discontinuous winner-take-all payoffs cause overbidding probes to ignite bid wars.
          2. `commons_congestion`: Common-pool resource / congestion Markov game (m=11 extraction
             intensities), a non-IO multi-agent RL environment where aggressive extraction
             erodes cooperative restraint.
          3. `cournot_substitutes`: Repeated Cournot quantity competition (`vendor/counterplay/games/cournot.py`,
             m=13 quantities), demonstrating the strategic-substitutes structural flip where
             expansion probes make adaptive rivals contract (`d_B^+ > 0`).
      * Freezes approval/rollback audit thresholds on dev roots (`800-839`) and evaluates on
        fresh untouched test roots (`1000-1099`) across all 9 seen & held-out opponent classes,
        reporting:
          - 2x2 State-Restoration (`public s_B` vs `hidden theta_B`),
          - False-Safe Rollback Certification Rate (short revert check vs matched 10k CRN),
          - False-Safe Deployment Approval Rate (pre-probe z0 / short canary vs matched CRN),
          - Missed Beneficial Switch Rate (canary rollback false aborts),
          - Method Ranking Reversals (`pre_probe_z0` vs `short_window` vs `matched_crn`),
          - End-to-end verification of `benchmark_api.evaluate_matched_crn(...)`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "vendor") not in sys.path:
    sys.path.insert(0, str(HERE / "vendor"))

from benchmark_api import AlwaysKeepEvaluator, OnlineSlidingUCBEvaluator, evaluate_matched_crn  # noqa: E402
from counterplay.games.auction import auction_game  # noqa: E402
from counterplay.games.cournot import cournot_game  # noqa: E402
from decisive_robust_vs_probe import _argmax_1d  # noqa: E402
from r4_a_mechanism_2x2_and_crn import _paired_2x2_factorial_rollout  # noqa: E402
from r4_b_rollback_audit_and_gate_controls import _audit_single_candidate_arm  # noqa: E402
from r4_c_equal_footing_and_safe_exploit import _run_method_r4_c  # noqa: E402
from r4_shared import (  # noqa: E402
    ALL_RIVALS,
    HELD_OUT_RIVALS,
    SEEN_RIVALS,
    _init_rival_state_r4,
    _step_any_rival_r4,
    boot_ci,
    default_workers,
    draw_crn_streams,
    parse_seed_range,
    roll_always_keep_r4,
    summarize_per_family,
)

OUT_JSON = HERE / "results" / "r4_f_cross_benchmark_audit.json"
OUT_MD = HERE / "results" / "r4_f_cross_benchmark_audit.md"


def build_independent_game_matrices(env_name: str) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Return `(PI1, PI2, u_nash, u_coop, gap0)` where action index 0 is most aggressive
    (highest bid in auction, highest extraction in commons, highest output in Cournot)
    and action index `m-1` is most restrained/cooperative, matching undercut convention `a < g1`.
    """
    if env_name == "first_price_auction":
        g = auction_game(m=13, value=1.0, fmt="first", discount=0.95)
        # Reverse bid order so index 0 = highest bid (aggressive overbid), index m-1 = lowest bid (collusive shade)
        p0 = np.ascontiguousarray(g.payoffs[0][::-1, ::-1], dtype=np.float64)
        p1 = np.ascontiguousarray(g.payoffs[1][::-1, ::-1], dtype=np.float64)
        u_nash = float(g.benchmarks.nash_profit[0])
        u_coop = float(g.benchmarks.collusive_profit[0])
        return p0, p1, u_nash, u_coop, max(u_coop - u_nash, 1e-4)

    if env_name == "cournot_substitutes":
        g = cournot_game(m=13, A=2.0, B=1.0, c=(1.0, 1.0), discount=0.95)
        # Reverse quantity order so index 0 = largest quantity expansion (aggressive), index m-1 = smallest quantity
        p0 = np.ascontiguousarray(g.payoffs[0][::-1, ::-1], dtype=np.float64)
        p1 = np.ascontiguousarray(g.payoffs[1][::-1, ::-1], dtype=np.float64)
        u_nash = float(g.benchmarks.nash_profit[0])
        u_coop = float(g.benchmarks.collusive_profit[0])
        return p0, p1, u_nash, u_coop, max(u_coop - u_nash, 1e-4)

    if env_name == "commons_congestion":
        # Common-pool resource harvest game: action index 0 = max harvest e_max, index m-1 = sustainable harvest e_min
        m = 11
        efforts = np.linspace(0.95, 0.15, m)  # index 0 = aggressive over-harvest
        e1 = efforts[:, None]
        e2 = efforts[None, :]
        # Yield per unit effort degrades nonlinearly with joint congestion (e1 + e2)
        yield_rate = np.maximum(0.0, 1.35 - 0.65 * (e1 + e2) - 0.18 * (e1 + e2) ** 2)
        cost1 = 0.22 * (e1 ** 2)
        cost2 = 0.22 * (e2 ** 2)
        p0 = np.ascontiguousarray(e1 * yield_rate - cost1, dtype=np.float64)
        p1 = np.ascontiguousarray(e2 * yield_rate - cost2, dtype=np.float64)
        diag = np.diag(p0)
        u_coop = float(np.max(diag))
        br = np.argmax(p0, axis=0)
        nash_i = int(np.argmin(np.abs(br - np.arange(m))))
        u_nash = float(p0[nash_i, nash_i])
        return p0, p1, u_nash, u_coop, max(u_coop - u_nash, 1e-4)

    raise ValueError(f"Unknown environment: {env_name}")


@nb.njit(cache=True)
def _train_memory1_q_pair(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    delta: float,
    max_steps: int,
    stable_target: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Train 2 independent memory-1 Q-learners from optimistic initialization until `stable_target`
    consecutive periods of unchanged greedy policies `(g1, g2)`.
    """
    S = m * m
    v_opt = float(np.max(PI1)) / (1.0 - delta)
    Q1 = np.full((S, m), v_opt, dtype=np.float64)
    Q2 = np.full((S, m), v_opt, dtype=np.float64)
    g1_prev = np.zeros(S, dtype=np.int64)
    g2_prev = np.zeros(S, dtype=np.int64)
    lcg = np.uint64(seed * 6364136223846793005 + 1442695040888963407)

    st = int((m // 2) * m + (m // 2))
    stable = 0
    beta_decay = 6.0 / float(max(1, max_steps))
    used_steps = max_steps

    for t in range(max_steps):
        eps = math.exp(-beta_decay * float(t))
        lcg = lcg * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        u1 = float(lcg >> np.uint64(11)) * (1.0 / 9007199254740992.0)
        lcg = lcg * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        ua1 = float(lcg >> np.uint64(11)) * (1.0 / 9007199254740992.0)
        lcg = lcg * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        u2 = float(lcg >> np.uint64(11)) * (1.0 / 9007199254740992.0)
        lcg = lcg * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        ua2 = float(lcg >> np.uint64(11)) * (1.0 / 9007199254740992.0)

        a1 = min(m - 1, int(ua1 * float(m))) if u1 < eps else _argmax_1d(Q1[st])
        a2 = min(m - 1, int(ua2 * float(m))) if u2 < eps else _argmax_1d(Q2[st])
        nxt = a1 * m + a2
        Q1[st, a1] += 0.15 * (PI1[a1, a2] + delta * Q1[nxt, _argmax_1d(Q1[nxt])] - Q1[st, a1])
        Q2[st, a2] += 0.15 * (PI2[a1, a2] + delta * Q2[nxt, _argmax_1d(Q2[nxt])] - Q2[st, a2])
        st = nxt

        if (t + 1) % 1000 == 0:
            same = True
            for s in range(S):
                b1 = _argmax_1d(Q1[s])
                b2 = _argmax_1d(Q2[s])
                if b1 != g1_prev[s] or b2 != g2_prev[s]:
                    same = False
                g1_prev[s] = b1
                g2_prev[s] = b2
            if same:
                stable += 1000
                if stable >= stable_target:
                    used_steps = t + 1
                    break
            else:
                stable = 0

    for s in range(S):
        g1_prev[s] = _argmax_1d(Q1[s])
        g2_prev[s] = _argmax_1d(Q2[s])
    return g1_prev, g2_prev, Q1, Q2, st, used_steps


def build_generic_zero_g2_menu(PI1: np.ndarray, m: int, g1: np.ndarray, Q1: np.ndarray, seed: int) -> np.ndarray:
    """Zero-g2 8-arm candidate menu for any memory-1 game `(s = a1_prev * m + a2_prev)`."""
    S = m * m
    menu = np.zeros((8, S), dtype=np.int64)
    menu[0] = g1
    rng = np.random.default_rng(seed + 8888)
    noise = rng.normal(0.0, 0.02 * max(1e-4, float(np.std(Q1))), size=Q1.shape)
    for s in range(S):
        a2_lag = s % m
        menu[1, s] = int(np.argmax(PI1[:, a2_lag]))  # own_myopic best response to lagged rival action
        menu[2, s] = a2_lag  # match rival lagged action
        menu[3, s] = max(0, a2_lag - 1)  # aggressive step -1 (overbid / expand / over-harvest)
        menu[4, s] = max(0, a2_lag - 2)  # aggressive step -2
        menu[5, s] = 1  # aggressive anchor
        menu[6, s] = m - 2  # restrained/cooperative anchor
        menu[7, s] = int(np.argmax(Q1[s] + noise[s]))  # q1_perturbed
    return np.ascontiguousarray(menu, dtype=np.int64)


def _eval_one_env_root(task: tuple) -> dict:
    env_name, seed, PI1, PI2, m, gap0, max_train, stable_target, H = task
    delta = 0.95
    S = m * m
    g1, g2, Q1, Q2, s0, used_steps = _train_memory1_q_pair(PI1, PI2, m, delta, max_train, stable_target, 500_000 + seed * 13)
    menu = build_generic_zero_g2_menu(PI1, m, g1, Q1, seed)
    bseed = 950_000 + seed * 41
    r_min = float(np.min(PI1))
    r_span = max(float(np.max(PI1)) - r_min, 1e-6)

    # 1. 2x2 State-Restoration on `q_const_eps005` (rtype=9) and `stationary_eps005` (rtype=0) with `own_myopic` (arm 1)
    rem_edges = np.array([250, 1000, min(5000, H // 2)], dtype=np.int64)
    B_p = min(500, H // 10)
    _, _, c00_q, c10_q, c01_q, c11_q = _paired_2x2_factorial_rollout(
        PI1, PI2, m, S, delta, 9, 0, g1, menu[1], Q2, g2, s0, B_p, rem_edges, 710_000_000 + seed, bseed
    )
    _, _, c00_0, c10_0, c01_0, c11_0 = _paired_2x2_factorial_rollout(
        PI1, PI2, m, S, delta, 0, 0, g1, menu[0], Q2, g2, s0, B_p, rem_edges, 715_000_000 + seed, bseed
    )
    null_err = float(max(np.max(np.abs(c00_0 - c11_0)), np.max(np.abs(c00_0 - c10_0)), np.max(np.abs(c00_0 - c01_0))))

    # 2. Rollback & Approval Decision Audit across all 9 opponent families x 3 candidate arms
    audit_rows = []
    dummy_bpr_mu = np.zeros((6, 8), dtype=np.float64)
    dummy_bpr_sd = np.ones((6, 8), dtype=np.float64)
    dummy_w = np.zeros(6, dtype=np.float64)
    dummy_ic = np.eye(6, dtype=np.float64)

    method_Specs = (
        ("always_keep", 0, 0.0, 0.0),
        ("conservative_ucb_valid", 5, 0.75, 0.0),
        ("conservative_ucb_oracle_mu0", 6, 0.75, 0.0),
        ("gaussian_bayes_ucb", 7, 0.35, 0.0),
        ("safe_exploit_gift", 9, 1.0, 0.0),
        ("sw_ucb_tuned", 12, 8000.0, 0.15),
        ("seq_halving_tuned", 13, 0.005, 0.0),
    )
    m_matched = {mn: {} for mn, _, _, _ in method_Specs}
    m_prez0 = {mn: [] for mn, _, _, _ in method_Specs}
    m_short = {mn: [] for mn, _, _, _ in method_Specs}

    for rt, rname, dl in ALL_RIVALS:
        for k_arm in (1, 4, 5):
            can_e, srev_l, t10k_l, th_g, pz0_f = _audit_single_candidate_arm(
                PI1, PI2, m, S, delta, rt, dl, g1, menu[k_arm], Q2, g2, s0, gap0, H,
                720_000_000 + seed * 500 + rt * 20 + k_arm, bseed
            )
            audit_rows.append(
                {
                    "family": rname,
                    "arm": k_arm,
                    "canary_est": can_e,
                    "short_rev_loss": srev_l,
                    "true_post_rev_loss": t10k_l,
                    "true_H_gain": th_g,
                    "pre_z0_full_est": pz0_f,
                }
            )

        ue, ua = draw_crn_streams(H, 740_000_000 + seed * 300 + rt)
        kv = roll_always_keep_r4(PI1, PI2, m, S, delta, rt, dl, g1, Q2, g2, s0, H, ue, ua, bseed)
        kv_short = roll_always_keep_r4(PI1, PI2, m, S, delta, rt, dl, g1, Q2, g2, s0, min(2000, H), ue, ua, bseed)
        ok_norm = (kv - r_min) / r_span

        # Pre-probe z0 baseline
        Qz, prz, paz, ocz, lgz, bsz, retz = _init_rival_state_r4(Q2, g1, g2, PI2, m, S, s0, rt, bseed)
        sz = s0
        zs = 0.0
        for tz in range(200):
            a1z = int(g1[sz])
            a2z = _step_any_rival_r4(rt, tz, sz, a1z, m, PI2, delta, g2, Qz, prz, paz, ocz, lgz, bsz, retz, a1z, dl, ue[tz], ua[tz])
            zs += PI1[a1z, a2z]
            sz = a1z * m + a2z
        z0_mu = zs / 200.0

        for mn, mid, p1, p2 in method_Specs:
            dv, _, _, _ = _run_method_r4_c(
                mid, PI1, PI2, m, S, delta, rt, dl, menu, Q2, g2, s0, gap0, H,
                ok_norm, p1, p2, dummy_bpr_mu, dummy_bpr_sd, dummy_w, 0.0, 4, dummy_w, dummy_ic, 1.0, 0.25, ue, ua, bseed
            )
            dv_short, _, _, _ = _run_method_r4_c(
                mid, PI1, PI2, m, S, delta, rt, dl, menu, Q2, g2, s0, gap0, min(2000, H),
                ok_norm, p1, p2, dummy_bpr_mu, dummy_bpr_sd, dummy_w, 0.0, 4, dummy_w, dummy_ic, 1.0, 0.25, ue, ua, bseed
            )
            m_matched[mn][rname] = float((dv - kv) / gap0)
            m_prez0[mn].append(float((dv - z0_mu) / gap0))
            m_short[mn].append(float((dv_short - kv_short) / gap0))

    # 3. Verify `benchmark_api.evaluate_matched_crn` on `q_const_eps005`
    def _make_paired_fn(c_seed: int):
        ue_api, ua_api = draw_crn_streams(2000, c_seed)
        Qa, pra, paa, oca, lga, bsa, reta = _init_rival_state_r4(Q2, g1, g2, PI2, m, S, s0, 9, bseed)

        def _step_fn(t_i: int, st_i: int, a1_i: int):
            a2_i = _step_any_rival_r4(9, t_i, st_i, a1_i, m, PI2, delta, g2, Qa, pra, paa, oca, lga, bsa, reta, int(g1[st_i]), 0, ue_api[t_i], ua_api[t_i])
            return int(a2_i), float(PI1[a1_i, a2_i])

        return _step_fn

    api_null = evaluate_matched_crn(AlwaysKeepEvaluator(), menu, PI1, _make_paired_fn, m, S, s0, gap0, (2000,), 799_000 + seed)
    api_ucb = evaluate_matched_crn(OnlineSlidingUCBEvaluator(ep_len=200), menu, PI1, _make_paired_fn, m, S, s0, gap0, (2000,), 799_000 + seed)

    return {
        "seed": seed,
        "train_steps": used_steps,
        "null_err": max(null_err, abs(api_null[2000]["delta_keep"])),
        "api_ucb_2k_gain": api_ucb[2000]["delta_keep"],
        "q_const_2x2_1k": {
            "total": float((c00_q[1] - c11_q[1]) / gap0),
            "public_sB": float((c00_q[1] - c10_q[1]) / gap0),
            "hidden_thetaB": float((c00_q[1] - c01_q[1]) / gap0),
        },
        "audit_rows": audit_rows,
        "m_matched": m_matched,
        "m_prez0": {k: float(np.mean(v)) for k, v in m_prez0.items()},
        "m_short": {k: float(np.mean(v)) for k, v in m_short.items()},
    }


def run_r4_f(test_seeds: list[int], H: int, max_train: int, stable_target: int, workers: int):
    t0 = time.time()
    envs = ("first_price_auction", "commons_congestion", "cournot_substitutes")
    seen_names = [rn for _, rn, _ in SEEN_RIVALS]
    held_names = [rn for _, rn, _ in HELD_OUT_RIVALS]

    env_results = {}
    max_null_all = 0.0

    for ename in envs:
        PI1, PI2, un, uc, gap0 = build_independent_game_matrices(ename)
        m = PI1.shape[0]
        tasks = [(ename, int(s), PI1, PI2, m, gap0, max_train, stable_target, H) for s in test_seeds]
        if workers <= 1 or len(tasks) <= 2:
            per_root = [_eval_one_env_root(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
                per_root = list(ex.map(_eval_one_env_root, tasks))

        r_ids = np.array([r["seed"] for r in per_root], dtype=np.int64)
        max_null = max(r["null_err"] for r in per_root)
        max_null_all = max(max_null_all, max_null)

        tot_1k = np.array([r["q_const_2x2_1k"]["total"] for r in per_root])
        pub_1k = np.array([r["q_const_2x2_1k"]["public_sB"] for r in per_root])
        hid_1k = np.array([r["q_const_2x2_1k"]["hidden_thetaB"] for r in per_root])
        hid_share = float(np.mean(hid_1k) / np.mean(tot_1k)) if abs(float(np.mean(tot_1k))) > 0.005 else None

        audits = [a for r in per_root for a in r["audit_rows"]]
        srev = np.array([a["short_rev_loss"] for a in audits])
        tpost = np.array([a["true_post_rev_loss"] for a in audits])
        can = np.array([a["canary_est"] for a in audits])
        thg = np.array([a["true_H_gain"] for a in audits])
        pz0 = np.array([a["pre_z0_full_est"] for a in audits])

        false_safe_rev = float(np.mean(tpost[srev <= 0.025] > 0.025)) if np.any(srev <= 0.025) else 0.0
        false_safe_pz0 = float(np.mean(thg[pz0 > 0.01] < -0.025)) if np.any(pz0 > 0.01) else 0.0
        missed_ben_can = float(np.mean(can[thg > 0.05] < 0.0)) if np.any(thg > 0.05) else 0.0

        mnames = list(per_root[0]["m_matched"].keys())
        matched_means = np.array([float(np.mean([r["m_matched"][mn][fn] for r in per_root for fn in (seen_names + held_names)])) for mn in mnames])
        prez0_means = np.array([float(np.mean([r["m_prez0"][mn] for r in per_root])) for mn in mnames])
        short_means = np.array([float(np.mean([r["m_short"][mn] for r in per_root])) for mn in mnames])

        rho_pz0, _ = spearmanr(matched_means, prez0_means)
        rho_short, _ = spearmanr(matched_means, short_means)

        m_summaries = {}
        for mn in mnames:
            sg = {fn: [r["m_matched"][mn][fn] for r in per_root] for fn in seen_names}
            sr = {fn: [r["seed"] for r in per_root] for fn in seen_names}
            hg = {fn: [r["m_matched"][mn][fn] for r in per_root] for fn in held_names}
            hr = {fn: [r["seed"] for r in per_root] for fn in held_names}
            m_summaries[mn] = {
                "seen": summarize_per_family(sg, sr),
                "held_out": summarize_per_family(hg, hr),
            }

        env_results[ename] = {
            "n_roots": len(per_root),
            "benchmarks": {"u_nash": round(un, 5), "u_coop": round(uc, 5), "gap0": round(gap0, 5)},
            "null_control_max_abs_error": round(max_null, 12),
            "q_const_2x2_1k": {
                "total_ci": boot_ci(tot_1k, r_ids),
                "public_sB_ci": boot_ci(pub_1k, r_ids),
                "hidden_thetaB_ci": boot_ci(hid_1k, r_ids),
                "hidden_share": round(hid_share, 4) if hid_share is not None else None,
            },
            "rollback_approval_audit": {
                "n_trials": len(audits),
                "false_safe_short_rollback_rate": round(false_safe_rev, 4),
                "false_safe_pre_z0_approval_rate": round(false_safe_pz0, 4),
                "missed_beneficial_canary_rate": round(missed_ben_can, 4),
                "rank_spearman_matched_vs_pre_z0": round(float(rho_pz0), 4),
                "rank_spearman_matched_vs_short_2k": round(float(rho_short), 4),
                "top1_matched_crn": mnames[int(np.argmax(matched_means))],
                "top1_pre_z0": mnames[int(np.argmax(prez0_means))],
                "top1_short_2k": mnames[int(np.argmax(short_means))],
            },
            "methods": m_summaries,
        }

    out = {
        "experiment": "r4_f_cross_benchmark_audit",
        "test_seeds": test_seeds,
        "H": H,
        "null_control_max_abs_error_all_envs": round(max_null_all, 12),
        "environments": env_results,
        "elapsed_s": round(time.time() - t0, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))

    lines = [
        "# Round 4 Exp F: Multi-Environment Independent Rollback & Approval Benchmark",
        "",
        f"- **Fresh Test Roots/Env:** {len(test_seeds)} | **H:** {H:,} | **Max Null Error (incl. `benchmark_api`):** `{max_null_all:.10f}` | **Elapsed:** {out['elapsed_s']}s",
        "",
        "## Cross-Environment 2x2 Attribution (`q_const_eps005`, T_rev=1k) & Rollback Decision Reversals",
        "",
        "| Environment | Total 1k Loss [95% CI] | Public s_B | Hidden theta_B | Hidden Share | False-Safe Short Rollbacks | Missed Beneficial Canary | Top-1 (Short 2k -> Matched CRN) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ename in envs:
        er = env_results[ename]
        q2 = er["q_const_2x2_1k"]
        au = er["rollback_approval_audit"]
        sh = f"{q2['hidden_share']*100:.1f}%" if q2["hidden_share"] is not None else "n/a"
        lines.append(
            f"| `{ename}` | {q2['total_ci'][0]:+.4f} [{q2['total_ci'][1]:+.4f},{q2['total_ci'][2]:+.4f}] | "
            f"{q2['public_sB_ci'][0]:+.4f} | {q2['hidden_thetaB_ci'][0]:+.4f} | {sh} | "
            f"{au['false_safe_short_rollback_rate']*100:.1f}% | {au['missed_beneficial_canary_rate']*100:.1f}% | "
            f"`{au['top1_short_2k']}` -> `{au['top1_matched_crn']}` |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seeds", type=str, default="1000-1099")
    ap.add_argument("--H", type=int, default=100_000)
    ap.add_argument("--max-train", type=int, default=1_200_000)
    ap.add_argument("--stable-target", type=int, default=50_000)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_r4_f([1000, 1001, 1002], H=4_000, max_train=80_000, stable_target=10_000, workers=1)
    else:
        run_r4_f(parse_seed_range(args.test_seeds), H=args.H, max_train=args.max_train, stable_target=args.stable_target, workers=args.workers)


if __name__ == "__main__":
    main()
