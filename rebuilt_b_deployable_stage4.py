#!/usr/bin/env python3
"""Rebuilt Experiment B (Round 3): Offline-Trained, Test-Time Black-Box Probing
With Root-Level Independent Clopper-Pearson Bounds, Per-Regime Harm, and Held-Out Q Generalization.

Round 3 Upgrades:
  1. Fresh untouched test seeds (`900-949` default; dev seeds `800-839`).
  2. Consistent held-out separation: `q_const_eps005` is excluded from dev training
     and evaluated separately as `held_out_q_const` using the frozen `seen_q_rivals` model.
  3. Root-level independent Clopper-Pearson 95% LCB (using strictly 1 independent trajectory
     `mc=0` per root so N_roots Bernoulli trials are genuinely independent across roots,
     Bonferroni-adjusted over K=8 probes) + root-clustered bootstrap 95% LCB on TV.
  4. Explicit per-regime breakdown: reports Stationary gain & severe harm (`< -0.025`),
     Adaptive gain & severe harm, 50/50 balanced gain, oracle ceiling, and exact paired
     Wilcoxon signed-rank p-values.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
sys.path.insert(0, str(VENDOR))

import candidate_sources as cs  # noqa: E402
from decisive_robust_vs_probe import _build_firm_menu_only, _init_rival_state  # noqa: E402
from rebuilt_a_paired_persistence import _paired_crn_rollout, _step_rival_with_crn  # noqa: E402
from stats_utils import boot_ci, clopper_pearson_lcb, clopper_pearson_ucb, paired_diff_ci, parse_seed_range  # noqa: E402

OUT_JSON = HERE / "results" / "rebuilt_b_deployable_stage4.json"
OUT_MD = HERE / "results" / "rebuilt_b_deployable_stage4.md"

PROBES = (
    ("keep (g1)", 0),
    ("q1_perturbed", 7),
    ("own_myopic", 1),
    ("match", 2),
    ("undercut-1", 3),
    ("undercut-2", 4),
    ("const_low", 5),
    ("const_high", 6),
)


@nb.njit(cache=True)
def _obs_features_and_end_state(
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
):
    np.random.seed(seed)
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    r1_arr = np.empty(B, dtype=np.float64)
    a2_arr = np.empty(B, dtype=np.float64)
    for t in range(B):
        a1 = int(probe_pol[st])
        u_e = np.random.random()
        u_a = np.random.random()
        a2 = _step_rival_with_crn(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D, u_e, u_a
        )
        r1_arr[t] = PI1[a1, a2]
        a2_arr[t] = float(a2)
        st = a1 * m + a2
    half = max(1, B // 2)
    diff_a2 = np.mean(np.abs(a2_arr[1:] - a2_arr[:-1])) if B > 1 else 0.0
    feat = np.zeros(6, dtype=np.float64)
    feat[0] = np.mean(r1_arr)
    feat[1] = np.std(r1_arr)
    feat[2] = np.mean(a2_arr[:half])
    feat[3] = np.mean(a2_arr[half:]) if B > half else feat[2]
    feat[4] = np.std(a2_arr)
    feat[5] = diff_a2
    return feat, float(np.mean(r1_arr)), Q, pi_r, pi_avg, opp_counts, logits, baseline, st


@nb.njit(cache=True)
def _deploy_closed_loop_crn(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    g1: np.ndarray,
    probe_pol: np.ndarray,
    cand_stat: np.ndarray,
    cand_ad: np.ndarray,
    cls_w: np.ndarray,
    cls_thr: float,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    B: int,
    H: int,
    seed: int,
) -> tuple[float, float, int, float]:
    np.random.seed(seed)
    u_eps = np.empty(H, dtype=np.float64)
    u_act = np.empty(H, dtype=np.float64)
    for t in range(H):
        u_eps[t] = np.random.random()
        u_act[t] = np.random.random()

    Qk, prk, pak, ock, lgk, bsk = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    sk = s0
    keep_tot = 0.0
    keep_b = 0.0
    for t in range(H):
        a1 = int(g1[sk])
        a2 = _step_rival_with_crn(
            rtype, t, sk, a1, m, PI2, delta, g2_ref, Qk, prk, pak, ock, lgk, bsk, delay_D, u_eps[t], u_act[t]
        )
        r1 = PI1[a1, a2]
        keep_tot += r1
        if t < B:
            keep_b += r1
        sk = a1 * m + a2

    Qp, prp, pap, ocp, lgp, bsp = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    sp = s0
    r1_b = np.empty(B, dtype=np.float64)
    a2_b = np.empty(B, dtype=np.float64)
    dep_tot = 0.0
    for t in range(B):
        a1 = int(probe_pol[sp])
        a2 = _step_rival_with_crn(
            rtype, t, sp, a1, m, PI2, delta, g2_ref, Qp, prp, pap, ocp, lgp, bsp, delay_D, u_eps[t], u_act[t]
        )
        r1 = PI1[a1, a2]
        r1_b[t] = r1
        a2_b[t] = float(a2)
        dep_tot += r1
        sp = a1 * m + a2

    half = max(1, B // 2)
    diff_a2 = np.mean(np.abs(a2_b[1:] - a2_b[:-1])) if B > 1 else 0.0
    score = (
        cls_w[0] * np.mean(r1_b)
        + cls_w[1] * np.std(r1_b)
        + cls_w[2] * np.mean(a2_b[:half])
        + cls_w[3] * (np.mean(a2_b[half:]) if B > half else np.mean(a2_b[:half]))
        + cls_w[4] * np.std(a2_b)
        + cls_w[5] * diff_a2
    )
    pred_ad = 1 if score >= cls_thr else 0
    dep_pol = cand_ad if pred_ad == 1 else cand_stat
    for t in range(B, H):
        a1 = int(dep_pol[sp])
        a2 = _step_rival_with_crn(
            rtype, t, sp, a1, m, PI2, delta, g2_ref, Qp, prp, pap, ocp, lgp, bsp, delay_D, u_eps[t], u_act[t]
        )
        dep_tot += PI1[a1, a2]
        sp = a1 * m + a2

    return keep_tot / float(H), dep_tot / float(H), pred_ad, (keep_b - np.sum(r1_b)) / float(B)


@nb.njit(cache=True)
def _eval_cont_single(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    delta: float,
    rtype: int,
    delay_D: int,
    pol: np.ndarray,
    Q_in: np.ndarray,
    pr_in: np.ndarray,
    pa_in: np.ndarray,
    oc_in: np.ndarray,
    lg_in: np.ndarray,
    bs_in: np.ndarray,
    g2_ref: np.ndarray,
    st_in: int,
    B: int,
    rem: int,
    seed: int,
) -> float:
    np.random.seed(seed)
    Q = Q_in.copy()
    pr = pr_in.copy()
    pa = pa_in.copy()
    oc = oc_in.copy()
    lg = lg_in.copy()
    bs = bs_in.copy()
    st = st_in
    tot = 0.0
    for off in range(rem):
        a1 = int(pol[st])
        u_e = np.random.random()
        u_a = np.random.random()
        a2 = _step_rival_with_crn(
            rtype, B + off, st, a1, m, PI2, delta, g2_ref, Q, pr, pa, oc, lg, bs, delay_D, u_e, u_a
        )
        tot += PI1[a1, a2]
        st = a1 * m + a2
    return tot / float(rem)


def _fit_dev_models(mk, dev_seeds: list[int], B: int, H: int, grp_rivals: tuple, n_dev_mc: int):
    mm = mk.mm
    PI1, PI2, m, S, delta = mm.PI1, mm.PI2, mk.m, mk.S, float(mm.delta)
    rem = H - B
    out = {}
    for pname, p_idx in PROBES:
        X0_list, X1_list = [], []
        cont_stat_scores = np.zeros(8, dtype=np.float64)
        cont_ad_scores = np.zeros(8, dtype=np.float64)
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
            pol = np.ascontiguousarray(menu[p_idx], dtype=np.int64)

            for mc in range(n_dev_mc):
                f0, _, Qp0, prp0, pap0, ocp0, lgp0, bsp0, stp0 = _obs_features_and_end_state(
                    PI1, PI2, m, S, delta, 0, 0, pol, Q2, g2, s0, B, 50_000_000 + seed * 100 + mc
                )
                X0_list.append(f0)
                if mc < 2:
                    for k_c, p_cand in enumerate(menu):
                        cont_stat_scores[k_c] += _eval_cont_single(
                            PI1, PI2, m, delta, 0, 0, p_cand, Qp0, prp0, pap0, ocp0, lgp0, bsp0, g2, stp0, B, rem, 51_000_000 + seed * 100 + k_c
                        )

                for rt, _, dl in grp_rivals:
                    f1, _, Qp1, prp1, pap1, ocp1, lgp1, bsp1, stp1 = _obs_features_and_end_state(
                        PI1, PI2, m, S, delta, rt, dl, pol, Q2, g2, s0, B, 52_000_000 + seed * 100 + rt * 17 + mc
                    )
                    X1_list.append(f1)
                    if mc < 2:
                        for k_c, p_cand in enumerate(menu):
                            cont_ad_scores[k_c] += _eval_cont_single(
                                PI1, PI2, m, delta, rt, dl, p_cand, Qp1, prp1, pap1, ocp1, lgp1, bsp1, g2, stp1, B, rem, 53_000_000 + seed * 100 + rt * 17 + k_c
                            )

        X0 = np.array(X0_list, dtype=np.float64)
        X1 = np.array(X1_list, dtype=np.float64)
        n_tr0, n_tr1 = int(0.6 * len(X0)), int(0.6 * len(X1))
        tr0, va0 = X0[:n_tr0], X0[n_tr0:]
        tr1, va1 = X1[:n_tr1], X1[n_tr1:]
        mu0, mu1 = np.mean(tr0, axis=0), np.mean(tr1, axis=0)
        cov = 0.5 * (np.cov(tr0, rowvar=False) + np.cov(tr1, rowvar=False)) + 1e-4 * np.eye(6)
        w = np.linalg.solve(cov, mu1 - mu0)
        s_va0, s_va1 = va0 @ w, va1 @ w
        cands = np.quantile(np.concatenate([s_va0, s_va1]), np.linspace(0.05, 0.95, 37))
        best_thr, best_j = 0.0, -1.0
        for thr in cands:
            j = float(np.mean(s_va1 >= thr) - np.mean(s_va0 >= thr))
            if j > best_j:
                best_j = j
                best_thr = float(thr)
        out[pname] = {
            "w": w,
            "thr": best_thr,
            "k_stat": int(np.argmax(cont_stat_scores)),
            "k_ad": int(np.argmax(cont_ad_scores)),
        }
    return out


def _eval_group_on_test(mk, test_seeds: list[int], B: int, H: int, grp: tuple, dev_models: dict, n_mc: int) -> dict:
    mm = mk.mm
    PI1, PI2, m, S, delta, gap0 = mm.PI1, mm.PI2, mk.m, mk.S, float(mm.delta), float(mk.gap0)
    rem = H - B
    raw = {
        pn: {
            "stat_gain": [],
            "adap_gain": [],
            "bal_gain": [],
            "oracle_gain": [],
            "root_tv": [],
            "root_p1_indep": 0,
            "root_p0_indep": 0,
            "n_roots": 0,
            "pooled_p1": 0,
            "pooled_n1": 0,
            "pooled_p0": 0,
            "pooled_n0": 0,
        }
        for pn, _ in PROBES
    }

    for seed in test_seeds:
        sess = mk.train(seed)
        if not sess.converged:
            continue
        g1 = np.ascontiguousarray(sess.g1, dtype=np.int64)
        g2 = np.ascontiguousarray(sess.g2, dtype=np.int64)
        Q1 = np.ascontiguousarray(sess.q[0], dtype=np.float64)
        Q2 = np.ascontiguousarray(sess.q[1], dtype=np.float64)
        s0 = int(sess.s0)
        menu = _build_firm_menu_only(mk, PI1, m, S, g1, Q1, seed)

        for pname, p_idx in PROBES:
            mod = dev_models[pname]
            pol = np.ascontiguousarray(menu[p_idx], dtype=np.int64)
            pol_stat = np.ascontiguousarray(menu[mod["k_stat"]], dtype=np.int64)
            pol_ad = np.ascontiguousarray(menu[mod["k_ad"]], dtype=np.int64)
            w = np.ascontiguousarray(mod["w"], dtype=np.float64)
            thr = float(mod["thr"])

            g0_list = []
            p0_hits = 0
            p0_mc0 = 0
            for mc in range(n_mc):
                k_f, d_f, pred_ad, _ = _deploy_closed_loop_crn(
                    PI1, PI2, m, S, delta, 0, 0, g1, pol, pol_stat, pol_ad, w, thr, Q2, g2, s0, B, H, 60_000_000 + seed * 500 + p_idx * 40 + mc
                )
                g0_list.append((d_f - k_f) / gap0)
                p0_hits += pred_ad
                if mc == 0:
                    p0_mc0 = pred_ad

            uk0, _, kp0, _ = _paired_crn_rollout(
                PI1, PI2, m, S, delta, 0, 0, g1, pol, Q2, g2, s0, B, np.array([rem], dtype=np.int64), 61_000_000 + seed * 31 + p_idx
            )
            _, up0_b, Qp0, prp0, pap0, ocp0, lgp0, bsp0, stp0 = _obs_features_and_end_state(
                PI1, PI2, m, S, delta, 0, 0, pol, Q2, g2, s0, B, 61_000_000 + seed * 31 + p_idx
            )
            cont0 = np.array([
                _eval_cont_single(PI1, PI2, m, delta, 0, 0, p_c, Qp0, prp0, pap0, ocp0, lgp0, bsp0, g2, stp0, B, rem, 63_000_000 + seed * 31 + ci)
                for ci, p_c in enumerate(menu)
            ])
            or0 = ((B * up0_b + rem * float(np.max(cont0))) / float(H) - (B * uk0 + rem * kp0[0]) / float(H)) / gap0

            g1_list, or1_list = [], []
            p1_hits = 0
            p1_mc0 = 0
            indep_r_idx = int((seed * 131 + p_idx * 17) % len(grp))
            for r_idx, (rt, _, dl) in enumerate(grp):
                for mc in range(n_mc):
                    k_f, d_f, pred_ad, _ = _deploy_closed_loop_crn(
                        PI1, PI2, m, S, delta, rt, dl, g1, pol, pol_stat, pol_ad, w, thr, Q2, g2, s0, B, H, 65_000_000 + seed * 500 + p_idx * 40 + rt * 7 + mc
                    )
                    g1_list.append((d_f - k_f) / gap0)
                    p1_hits += pred_ad
                    if mc == 0 and r_idx == indep_r_idx:
                        p1_mc0 = pred_ad

                uk1, _, kp1, _ = _paired_crn_rollout(
                    PI1, PI2, m, S, delta, rt, dl, g1, pol, Q2, g2, s0, B, np.array([rem], dtype=np.int64), 66_000_000 + seed * 31 + p_idx + rt * 7
                )
                _, up1_b, Qp1, prp1, pap1, ocp1, lgp1, bsp1, stp1 = _obs_features_and_end_state(
                    PI1, PI2, m, S, delta, rt, dl, pol, Q2, g2, s0, B, 66_000_000 + seed * 31 + p_idx + rt * 7
                )
                cont1 = np.array([
                    _eval_cont_single(PI1, PI2, m, delta, rt, dl, p_c, Qp1, prp1, pap1, ocp1, lgp1, bsp1, g2, stp1, B, rem, 68_000_000 + seed * 31 + ci + rt * 7)
                    for ci, p_c in enumerate(menu)
                ])
                or1_list.append(((B * up1_b + rem * float(np.max(cont1))) / float(H) - (B * uk1 + rem * kp1[0]) / float(H)) / gap0)

            st_m = float(np.mean(g0_list))
            ad_m = float(np.mean(g1_list))
            p0_r = p0_hits / float(n_mc)
            p1_r = p1_hits / float(n_mc * len(grp))
            raw[pname]["stat_gain"].append((seed, st_m))
            raw[pname]["adap_gain"].append((seed, ad_m))
            raw[pname]["bal_gain"].append((seed, 0.5 * (st_m + ad_m)))
            raw[pname]["oracle_gain"].append((seed, 0.5 * (or0 + float(np.mean(or1_list)))))
            raw[pname]["root_tv"].append((seed, max(0.0, p1_r - p0_r)))
            raw[pname]["root_p1_indep"] += p1_mc0
            raw[pname]["root_p0_indep"] += p0_mc0
            raw[pname]["n_roots"] += 1
            raw[pname]["pooled_p1"] += p1_hits
            raw[pname]["pooled_n1"] += n_mc * len(grp)
            raw[pname]["pooled_p0"] += p0_hits
            raw[pname]["pooled_n0"] += n_mc

    g_out = {}
    s_vec = np.array([x[0] for x in raw["keep (g1)"]["bal_gain"]], dtype=np.int64)
    keep_dep = np.array([x[1] for x in raw["keep (g1)"]["bal_gain"]], dtype=np.float64)
    for pname, _ in PROBES:
        st_arr = np.array([x[1] for x in raw[pname]["stat_gain"]], dtype=np.float64)
        ad_arr = np.array([x[1] for x in raw[pname]["adap_gain"]], dtype=np.float64)
        d_arr = np.array([x[1] for x in raw[pname]["bal_gain"]], dtype=np.float64)
        o_arr = np.array([x[1] for x in raw[pname]["oracle_gain"]], dtype=np.float64)
        rtv_arr = np.array([x[1] for x in raw[pname]["root_tv"]], dtype=np.float64)

        nr = max(raw[pname]["n_roots"], 1)
        # Strictly independent 1-draw-per-root Clopper-Pearson 95% LCB (Bonferroni over K=8 probes)
        indep_cp_lcb = max(
            0.0,
            clopper_pearson_lcb(raw[pname]["root_p1_indep"], nr, 0.025 / len(PROBES))
            - clopper_pearson_ucb(raw[pname]["root_p0_indep"], nr, 0.025 / len(PROBES)),
        )
        # Root-cluster bootstrap CI on root-level TV
        root_tv_ci = boot_ci(rtv_arr, s_vec)
        p1_pool = raw[pname]["pooled_p1"] / max(raw[pname]["pooled_n1"], 1)
        p0_pool = raw[pname]["pooled_p0"] / max(raw[pname]["pooled_n0"], 1)
        acc = 0.5 * (p1_pool + (1.0 - p0_pool))

        diff_vec = d_arr - keep_dep
        try:
            pval = float(wilcoxon(diff_vec).pvalue) if np.any(np.abs(diff_vec) > 1e-12) else 1.0
        except Exception:
            pval = 1.0

        g_out[pname] = {
            "dev_k_stat": int(dev_models[pname]["k_stat"]),
            "dev_k_ad": int(dev_models[pname]["k_ad"]),
            "root_indep_cp_tv_lcb95": round(indep_cp_lcb, 4),
            "root_cluster_tv_ci": root_tv_ci,
            "test_acc": round(acc, 4),
            "stationary_gain": boot_ci(st_arr, s_vec),
            "stationary_harm_025": round(float(np.mean(st_arr < -0.025)), 4),
            "adaptive_gain": boot_ci(ad_arr, s_vec),
            "adaptive_harm_025": round(float(np.mean(ad_arr < -0.025)), 4),
            "deployable_gain": boot_ci(d_arr, s_vec),
            "balanced_harm_025": round(0.5 * (float(np.mean(st_arr < -0.025)) + float(np.mean(ad_arr < -0.025))), 4),
            "oracle_ceiling_gain": boot_ci(o_arr, s_vec),
            "paired_vs_keep_ci": paired_diff_ci(d_arr, keep_dep, s_vec),
            "paired_vs_keep_wilcoxon_p": round(pval, 6),
        }
    return g_out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-seeds", default="800-839", help="Dev seeds for offline model & map training")
    ap.add_argument("--test-seeds", default="900-949", help="Fresh untouched test seeds (default: 900-949)")
    ap.add_argument("--mc-traj", type=int, default=12, help="Test paired trajectories per regime")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    dev_seeds = parse_seed_range("800-804" if args.smoke else args.dev_seeds)
    test_seeds = parse_seed_range("900-904" if args.smoke else args.test_seeds)
    n_mc = 4 if args.smoke else args.mc_traj
    n_dev_mc = 4 if args.smoke else 10
    H = 40_000 if args.smoke else 200_000
    budgets = (1_000,) if args.smoke else (250, 1_000)

    mk = cs.TabularMarket(15)

    # Consistent held-out separation: `q_const_eps005` is NEVER in dev training!
    seen_q_grp = ((6, "q_continuing", 0), (7, "q_restart01", 0))
    heldout_q_grp = ((9, "q_const_eps005", 0),)
    seen_non_q_grp = ((1, "fictitious_play", 0), (2, "logit_qre_inertia", 0), (5, "delayed_q_d500", 500))

    summary = {"dev_seeds": len(dev_seeds), "test_seeds": len(test_seeds), "horizon": H, "mc_traj": n_mc, "by_budget": {}}
    md = [
        "# Rebuilt Exp B (Round 3): Offline-Trained Test-Time Black-Box Value & Per-Regime Harm",
        "",
        f"- **Dev seeds:** {len(dev_seeds)} (`{args.dev_seeds if not args.smoke else '800-804'}`) | **Fresh Test seeds:** {len(test_seeds)} (`{args.test_seeds if not args.smoke else '900-904'}`) | **Horizon:** {H:,}",
    ]

    for B in budgets:
        dev_q_models = _fit_dev_models(mk, dev_seeds, B, H, seen_q_grp, n_dev_mc)
        dev_nq_models = _fit_dev_models(mk, dev_seeds, B, H, seen_non_q_grp, n_dev_mc)

        tracks = [
            ("seen_q_rivals", seen_q_grp, dev_q_models),
            ("held_out_q_const_eps005", heldout_q_grp, dev_q_models),
            ("seen_non_q_rivals", seen_non_q_grp, dev_nq_models),
        ]
        b_res = {}
        for gname, grp, dmod in tracks:
            g_out = _eval_group_on_test(mk, test_seeds, B, H, grp, dmod, n_mc)
            b_res[gname] = g_out
            md += [
                "",
                f"## B = {B:,} | Track: `{gname}`",
                "",
                "| Probe pi | Map | Root TV [95% CI] | Indep CP LCB | Stat Gain (Harm%) | Adap Gain (Harm%) | Bal. 50/50 Gain [95% CI] | Oracle Ceiling |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
            for pname, _ in PROBES:
                d = g_out[pname]
                rtv = d["root_cluster_tv_ci"]
                dg = d["deployable_gain"]
                og = d["oracle_ceiling_gain"]
                md.append(
                    f"| `{pname}` | ({d['dev_k_stat']},{d['dev_k_ad']}) | {rtv[0]:.3f} [{rtv[1]:.3f},{rtv[2]:.3f}] | {d['root_indep_cp_tv_lcb95']:.3f} | "
                    f"{d['stationary_gain'][0]:+.3f} ({100*d['stationary_harm_025']:.0f}%) | "
                    f"{d['adaptive_gain'][0]:+.3f} ({100*d['adaptive_harm_025']:.0f}%) | "
                    f"{dg[0]:+.4f} [{dg[1]:+.4f}, {dg[2]:+.4f}] | {og[0]:+.4f} |"
                )
            cl = g_out["const_low"]
            pdiff = cl["paired_vs_keep_ci"]
            md.append(
                f"\n- **Paired `const_low - keep (g1)`:** `{pdiff[0]:+.4f} [{pdiff[1]:+.4f}, {pdiff[2]:+.4f}]` (Wilcoxon `p = {cl['paired_vs_keep_wilcoxon_p']:.6f}`)"
            )
        summary["by_budget"][str(B)] = b_res

    summary["elapsed_s"] = round(time.time() - t0, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    OUT_MD.write_text("\n".join(md) + "\n")
    print(f"\n[rebuilt_b_r3] Saved -> {out_p} ({summary['elapsed_s']:.2f}s)")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
