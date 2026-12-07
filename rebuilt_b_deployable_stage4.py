#!/usr/bin/env python3
"""Rebuilt Experiment B (Deployable Stage 4): Zero-Oracle End-to-End Probing vs. Oracle Ceiling.

Fixes Issues #1 and #2:
  1. Strict dev/test split (`dev_seeds` e.g. 800-849, `test_seeds` e.g. 700-749).
  2. Fits BOTH the observable 6-feature classifier AND the fixed deployment mapping
     {predicted_stationary -> k_stat, predicted_adaptive -> k_ad} STRICTLY on dev sessions
     (zero access to test continuation outcomes or per-rival best responses!).
  3. Executes closed-loop trajectories on untouched test sessions paired via CRN against
     matched `always_keep`, reporting BOTH:
       - Deployable Black-Box E2E Gain (with paired difference `const_low - keep`)
       - Oracle-Assisted Continuation Ceiling (for transparent comparison)
  4. Replaces Wald TV interval with exact Clopper-Pearson finite-sample 95% TV_LCB95.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np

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
    """Closed-loop deployable execution paired via CRN with matched always_keep.
    Returns (keep_full_ret, deploy_full_ret, pred_adaptive_flag, matched_probe_loss).
    """
    np.random.seed(seed)
    u_eps = np.empty(H, dtype=np.float64)
    u_act = np.empty(H, dtype=np.float64)
    for t in range(H):
        u_eps[t] = np.random.random()
        u_act[t] = np.random.random()

    # Branch Keep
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

    # Branch Deployable Probe -> Online Classify -> Deploy Frozen Dev Map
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
    """Fit global classifier (w, thr) + fixed class->arm indices STRICTLY on dev sessions."""
    mm = mk.mm
    PI1, PI2, m, S, delta = mm.PI1, mm.PI2, mk.m, mk.S, float(mm.delta)
    rem = H - B
    out = {}
    for pname, p_idx in PROBES:
        X0_list, X1_list = [], []
        cont_stat_scores = np.zeros(8, dtype=np.float64)
        cont_ad_scores = np.zeros(8, dtype=np.float64)
        n_stat_dev, n_ad_dev = 0, 0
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
                    n_stat_dev += 1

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
                        n_ad_dev += 1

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
        k_stat = int(np.argmax(cont_stat_scores))
        k_ad = int(np.argmax(cont_ad_scores))
        out[pname] = {
            "w": w,
            "thr": best_thr,
            "k_stat": k_stat,
            "k_ad": k_ad,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-seeds", default="800-839", help="Dev seeds for fitting classifier & action map")
    ap.add_argument("--test-seeds", default="700-749", help="Untouched test seeds")
    ap.add_argument("--mc-traj", type=int, default=16, help="Test paired trajectories per regime")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    dev_seeds = parse_seed_range("800-804" if args.smoke else args.dev_seeds)
    test_seeds = parse_seed_range("700-704" if args.smoke else args.test_seeds)
    n_mc = 4 if args.smoke else args.mc_traj
    n_dev_mc = 4 if args.smoke else 10
    H = 40_000 if args.smoke else 200_000
    budgets = (1_000,) if args.smoke else (250, 1_000)

    mk = cs.TabularMarket(15)
    mm = mk.mm
    PI1, PI2 = mm.PI1, mm.PI2
    m, S, delta = mk.m, mk.S, float(mm.delta)
    gap0 = float(mk.gap0)

    groups = {
        "q_rivals": ((6, "q_continuing", 0), (7, "q_restart01", 0), (9, "q_const_eps005", 0)),
        "non_q_rivals": ((1, "fictitious_play", 0), (2, "logit_qre_inertia", 0), (5, "delayed_q_d500", 500)),
    }

    summary = {"dev_seeds": len(dev_seeds), "test_seeds": len(test_seeds), "horizon": H, "mc_traj": n_mc, "by_budget": {}}
    md = [
        "# Rebuilt Exp B (Stage 4): Deployable Zero-Oracle Black-Box Decision Value",
        "",
        f"- **Dev seeds:** {len(dev_seeds)} | **Test seeds:** {len(test_seeds)} | **Horizon:** {H:,} | **CRN trajs/regime:** {n_mc}",
    ]

    for B in budgets:
        rem = H - B
        b_res = {}
        for gname, grp in groups.items():
            dev_models = _fit_dev_models(mk, dev_seeds, B, H, grp, n_dev_mc)
            raw = {pn: {"dep_gain": [], "oracle_gain": [], "p1_k": 0, "n1": 0, "p0_k": 0, "n0": 0, "seeds": []} for pn, _ in PROBES}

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

                    # Stationary branch (M0) deployable execution
                    g0_list, or0_list = [], []
                    p0_hits = 0
                    for mc in range(n_mc):
                        k_f, d_f, pred_ad, _ = _deploy_closed_loop_crn(
                            PI1, PI2, m, S, delta, 0, 0, g1, pol, pol_stat, pol_ad, w, thr, Q2, g2, s0, B, H, 60_000_000 + seed * 500 + p_idx * 40 + mc
                        )
                        g0_list.append((d_f - k_f) / gap0)
                        p0_hits += pred_ad
                    raw[pname]["p0_k"] += p0_hits
                    raw[pname]["n0"] += n_mc

                    # Oracle upper-bound on this test seed (for gap comparison only)
                    uk0, _, kp0, _ = _paired_crn_rollout(PI1, PI2, m, S, delta, 0, 0, g1, pol, Q2, g2, s0, B, np.array([rem], dtype=np.int64), 61_000_000 + seed * 31 + p_idx)
                    # Evaluate all 8 on M0 post-probe
                    _, up0_b, Qp0, prp0, pap0, ocp0, lgp0, bsp0, stp0 = _obs_features_and_end_state(
                        PI1, PI2, m, S, delta, 0, 0, pol, Q2, g2, s0, B, 62_000_000 + seed * 31 + p_idx
                    )
                    cont0 = np.array([
                        _eval_cont_single(PI1, PI2, m, delta, 0, 0, p_c, Qp0, prp0, pap0, ocp0, lgp0, bsp0, g2, stp0, B, rem, 63_000_000 + seed * 31 + ci)
                        for ci, p_c in enumerate(menu)
                    ])
                    or0 = ((B * up0_b + rem * float(np.max(cont0))) / float(H) - (B * uk0 + rem * kp0[0]) / float(H)) / gap0

                    # Adaptive branch (M1) deployable execution
                    g1_list, or1_list = [], []
                    for rt, _, dl in grp:
                        p1_hits = 0
                        for mc in range(n_mc):
                            k_f, d_f, pred_ad, _ = _deploy_closed_loop_crn(
                                PI1, PI2, m, S, delta, rt, dl, g1, pol, pol_stat, pol_ad, w, thr, Q2, g2, s0, B, H, 65_000_000 + seed * 500 + p_idx * 40 + rt * 7 + mc
                            )
                            g1_list.append((d_f - k_f) / gap0)
                            p1_hits += pred_ad
                        raw[pname]["p1_k"] += p1_hits
                        raw[pname]["n1"] += n_mc

                        uk1, _, kp1, _ = _paired_crn_rollout(PI1, PI2, m, S, delta, rt, dl, g1, pol, Q2, g2, s0, B, np.array([rem], dtype=np.int64), 66_000_000 + seed * 31 + p_idx + rt * 7)
                        _, up1_b, Qp1, prp1, pap1, ocp1, lgp1, bsp1, stp1 = _obs_features_and_end_state(
                            PI1, PI2, m, S, delta, rt, dl, pol, Q2, g2, s0, B, 67_000_000 + seed * 31 + p_idx + rt * 7
                        )
                        cont1 = np.array([
                            _eval_cont_single(PI1, PI2, m, delta, rt, dl, p_c, Qp1, prp1, pap1, ocp1, lgp1, bsp1, g2, stp1, B, rem, 68_000_000 + seed * 31 + ci + rt * 7)
                            for ci, p_c in enumerate(menu)
                        ])
                        or1_list.append(((B * up1_b + rem * float(np.max(cont1))) / float(H) - (B * uk1 + rem * kp1[0]) / float(H)) / gap0)

                    raw[pname]["dep_gain"].append((seed, 0.5 * (float(np.mean(g0_list)) + float(np.mean(g1_list)))))
                    raw[pname]["oracle_gain"].append((seed, 0.5 * (or0 + float(np.mean(or1_list)))))

            g_out = {}
            md += [
                "",
                f"## B = {B:,} | Group: {gname}",
                "",
                "| Probe pi | Dev Map (stat, ad) | Exact CP TV_LCB95 | Test Acc | Deployable Net Gain [95% CI] | Oracle Ceiling [95% CI] |",
                "|---|---|---:|---:|---:|---:|",
            ]
            s_vec = np.array([x[0] for x in raw["keep (g1)"]["dep_gain"]], dtype=np.int64)
            keep_dep = np.array([x[1] for x in raw["keep (g1)"]["dep_gain"]], dtype=np.float64)
            for pname, _ in PROBES:
                d_arr = np.array([x[1] for x in raw[pname]["dep_gain"]], dtype=np.float64)
                o_arr = np.array([x[1] for x in raw[pname]["oracle_gain"]], dtype=np.float64)
                p1_hat = raw[pname]["p1_k"] / max(raw[pname]["n1"], 1)
                p0_hat = raw[pname]["p0_k"] / max(raw[pname]["n0"], 1)
                # Two-sided union bound with Bonferroni over 8 menu probes (alpha=0.05)
                cp_lcb = max(0.0, clopper_pearson_lcb(raw[pname]["p1_k"], raw[pname]["n1"], 0.025 / len(PROBES)) - clopper_pearson_ucb(raw[pname]["p0_k"], raw[pname]["n0"], 0.025 / len(PROBES)))
                acc = 0.5 * (p1_hat + (1.0 - p0_hat))
                dep_ci = boot_ci(d_arr, s_vec)
                or_ci = boot_ci(o_arr, s_vec)
                k_st = PROBES[dev_models[pname]["k_stat"]][0] if dev_models[pname]["k_stat"] < len(PROBES) else str(dev_models[pname]["k_stat"])
                g_out[pname] = {
                    "dev_k_stat": int(dev_models[pname]["k_stat"]),
                    "dev_k_ad": int(dev_models[pname]["k_ad"]),
                    "exact_cp_tv_lcb95": round(cp_lcb, 4),
                    "test_acc": round(acc, 4),
                    "deployable_gain": dep_ci,
                    "oracle_ceiling_gain": or_ci,
                    "paired_vs_keep_ci": paired_diff_ci(d_arr, keep_dep, s_vec),
                }
                md.append(
                    f"| `{pname}` | ({dev_models[pname]['k_stat']}, {dev_models[pname]['k_ad']}) | {cp_lcb:.3f} | {100*acc:.1f}% | "
                    f"{dep_ci[0]:+.4f} [{dep_ci[1]:+.4f}, {dep_ci[2]:+.4f}] | {or_ci[0]:+.4f} [{or_ci[1]:+.4f}, {or_ci[2]:+.4f}] |"
                )
            cl_diff = g_out["const_low"]["paired_vs_keep_ci"]
            md.append(f"\n- **Paired difference `const_low - keep (g1)` (deployable):** `{cl_diff[0]:+.4f} [{cl_diff[1]:+.4f}, {cl_diff[2]:+.4f}]`")
            b_res[gname] = g_out
        summary["by_budget"][str(B)] = b_res

    summary["elapsed_s"] = round(time.time() - t0, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    OUT_MD.write_text("\n".join(md) + "\n")
    print(f"\n[rebuilt_b] Saved -> {out_p} ({summary['elapsed_s']:.2f}s)")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
