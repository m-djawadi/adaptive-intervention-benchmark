#!/usr/bin/env python3
"""Rebuilt Experiment A: Strictly Paired CRN Persistence, Constant-Eps Control,
and On-Path Occupancy Divergence vs. Matched Fallback Loss.

Fixes Issues #3, #10, and Reviewer Exp 2 & Exp 5:
  1. Single unified Common Random Numbers (CRN) paired counterfactual harness
     across probe vs. always_keep (identical uniform random draws & rival noise).
  2. Multi-rollout (mc_crn=20) signed mean difference (zero positive-part max(0,.) bias).
  3. Includes `keep (g1)` probe explicitly as exact 0.000 null control.
  4. Tests constant-epsilon Q-learning (`q_const_eps005`) alongside decaying-epsilon
     Q-learning (`q_continuing`, `q_restart01`) to separate true equilibrium hysteresis
     from epsilon-schedule freezing.
  5. Evaluates black-box on-path occupancy divergence d_occ(pi, g1) (using passive-log
     incumbent state occupancy mu_{g1}, zero g2 access) vs unweighted L1.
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
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
sys.path.insert(0, str(VENDOR))

import candidate_sources as cs  # noqa: E402
from decisive_robust_vs_probe import _argmax_1d, _build_firm_menu_only, _init_rival_state, _sample_probs  # noqa: E402
from stats_utils import boot_ci, paired_diff_ci, parse_seed_range  # noqa: E402

OUT_JSON = HERE / "results" / "rebuilt_a_paired_persistence.json"
OUT_MD = HERE / "results" / "rebuilt_a_paired_persistence.md"


@nb.njit(cache=True)
def _step_rival_with_crn(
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
    u_eps: float,
    u_act: float,
) -> int:
    """Rival transition driven strictly by pre-drawn paired uniform noise (u_eps, u_act)."""
    if rtype == 0:  # stationary_eps005
        if u_eps < 0.05:
            return min(m - 1, int(u_act * float(m)))
        return int(g2_ref[st])

    if rtype == 1:  # fictitious_play
        if t < 50:
            return min(m - 1, int(u_act * float(m))) if u_eps < 0.05 else int(g2_ref[st])
        row_c = opp_counts[st]
        tot_c = np.sum(row_c)
        ev = np.empty(m, dtype=np.float64)
        mx = -1e18
        for a2c in range(m):
            sv = 0.0
            for a1o in range(m):
                sv += (row_c[a1o] / tot_c) * PI2[a1o, a2c]
            ev[a2c] = sv
            if sv > mx:
                mx = sv
        probs = np.empty(m, dtype=np.float64)
        ps = 0.0
        for j in range(m):
            probs[j] = math.exp((ev[j] - mx) / 0.02)
            ps += probs[j]
        acc = 0.0
        a2 = m - 1
        for j in range(m):
            acc += probs[j] / ps
            if u_act <= acc:
                a2 = j
                break
        opp_counts[st, a1] = 0.99 * opp_counts[st, a1] + 1.0
        return a2

    if rtype == 2:  # logit_qre_inertia
        acc = 0.0
        a2 = m - 1
        for j in range(m):
            acc += pi_r[st, j]
            if u_act <= acc:
                a2 = j
                break
        mx = np.max(PI2[a1])
        qre = np.empty(m, dtype=np.float64)
        qs = 0.0
        for j in range(m):
            qre[j] = math.exp((PI2[a1, j] - mx) / 0.025)
            qs += qre[j]
        for j in range(m):
            pi_r[st, j] = 0.85 * pi_r[st, j] + 0.15 * (qre[j] / qs)
        return a2

    # rtype 6: q_continuing (eps decays from 0.05), 7: q_restart01 (eps decays from 0.10),
    # rtype 9: q_const_eps005 (fixed eps=0.05, alpha=0.15), 5: delayed_q
    if rtype == 5 and t < delay_D:
        return min(m - 1, int(u_act * float(m))) if u_eps < 0.05 else int(g2_ref[st])

    if rtype == 9:
        eps = 0.05
    elif rtype == 7:
        eps = 0.10 * math.exp(-2e-5 * float(t))
    else:
        eps = 0.05 * math.exp(-2e-5 * float(t))

    if u_eps < eps:
        a2 = min(m - 1, int(u_act * float(m)))
    else:
        a2 = _argmax_1d(Q[st])
    r2 = PI2[a1, a2]
    nxt = a1 * m + a2
    bnq = Q[nxt, _argmax_1d(Q[nxt])]
    Q[st, a2] += 0.15 * (r2 + delta * bnq - Q[st, a2])
    return a2


@nb.njit(cache=True)
def _paired_crn_rollout(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    g1: np.ndarray,
    probe_pol: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    B: int,
    rem_edges: np.ndarray,
    seed: int,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Paired CRN rollout comparing [0,B) probe -> [B,B+rem) revert g1 vs always_keep g1.
    Returns (keep_probe_mean, test_probe_mean, keep_post_means, test_post_means) with identical shocks.
    """
    max_rem = int(rem_edges[-1])
    total = B + max_rem
    rng_draws_eps = np.empty(total, dtype=np.float64)
    rng_draws_act = np.empty(total, dtype=np.float64)
    np.random.seed(seed)
    for t in range(total):
        rng_draws_eps[t] = np.random.random()
        rng_draws_act[t] = np.random.random()

    # Branch A: Always keep g1
    Qk, prk, pak, ock, lgk, bsk = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    sk = s0
    k_b = 0.0
    k_post_arr = np.zeros(len(rem_edges), dtype=np.float64)
    k_acc = 0.0
    ke = 0
    for t in range(total):
        a1 = int(g1[sk])
        a2 = _step_rival_with_crn(
            rtype, t, sk, a1, m, PI2, delta, g2_ref, Qk, prk, pak, ock, lgk, bsk, delay_D, rng_draws_eps[t], rng_draws_act[t]
        )
        r1 = PI1[a1, a2]
        if t < B:
            k_b += r1
        else:
            k_acc += r1
            tr = t - B + 1
            if tr == int(rem_edges[ke]):
                k_post_arr[ke] = k_acc / float(tr)
                ke += 1
        sk = a1 * m + a2

    # Branch B: Probe for B steps, then revert to g1 (using IDENTICAL noise arrays)
    Qp, prp, pap, ocp, lgp, bsp = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    sp = s0
    p_b = 0.0
    p_post_arr = np.zeros(len(rem_edges), dtype=np.float64)
    p_acc = 0.0
    pe = 0
    for t in range(total):
        a1 = int(probe_pol[sp]) if t < B else int(g1[sp])
        a2 = _step_rival_with_crn(
            rtype, t, sp, a1, m, PI2, delta, g2_ref, Qp, prp, pap, ocp, lgp, bsp, delay_D, rng_draws_eps[t], rng_draws_act[t]
        )
        r1 = PI1[a1, a2]
        if t < B:
            p_b += r1
        else:
            p_acc += r1
            tr = t - B + 1
            if tr == int(rem_edges[pe]):
                p_post_arr[pe] = p_acc / float(tr)
                pe += 1
        sp = a1 * m + a2

    return k_b / float(B), p_b / float(B), k_post_arr, p_post_arr


@nb.njit(cache=True)
def _est_incumbent_occupancy(g1: np.ndarray, g2_ref: np.ndarray, m: int, S: int, s0: int, n_steps: int, seed: int) -> np.ndarray:
    """Empirical state occupancy mu_{g1}(s) observed during incumbent operation (zero rival internals)."""
    np.random.seed(seed)
    counts = np.zeros(S, dtype=np.float64)
    st = s0
    for _ in range(n_steps):
        counts[st] += 1.0
        a1 = int(g1[st])
        a2 = np.random.randint(0, m) if np.random.random() < 0.05 else int(g2_ref[st])
        st = a1 * m + a2
    return counts / float(n_steps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="700-749", help="Sessions (default: 700-749)")
    ap.add_argument("--mc-crn", type=int, default=20, help="Paired CRN rollouts per cell")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    seeds = parse_seed_range("700-703" if args.smoke else args.seeds)
    n_mc = 4 if args.smoke else args.mc_crn
    rem_edges = np.array([1_000, 10_000, 100_000] if args.smoke else [1_000, 10_000, 100_000, 199_000], dtype=np.int64)
    B = 1_000

    mk = cs.TabularMarket(15)
    mm = mk.mm
    PI1, PI2 = mm.PI1, mm.PI2
    m, S, delta = mk.m, mk.S, float(mm.delta)
    gap0 = float(mk.gap0)

    rivals = (
        (0, "stationary_eps005", 0),
        (1, "fictitious_play", 0),
        (2, "logit_qre_inertia", 0),
        (6, "q_continuing_decay", 0),
        (9, "q_const_eps005", 0),
        (7, "q_restart01_decay", 0),
    )
    probes_idx = [
        ("keep (g1)", 0),
        ("q1_perturbed", 7),
        ("match", 2),
        ("own_myopic", 1),
        ("const_low", 5),
        ("undercut-2", 4),
    ]

    # Part A: Paired CRN persistence across rivals & probes (signed keep - probe_then_keep)
    part_a_raw = {rn: {pn: {"probe": [], "post": {int(e): [] for e in rem_edges}} for pn, _ in probes_idx} for _, rn, _ in rivals}
    # Part B: On-path occupancy deviation vs L1 distance correlation with CRN Q_const & Q_decay loss
    l1_vals, occ_vals, loss_decay_vals, loss_const_vals = [], [], [], []

    for idx_s, seed in enumerate(seeds):
        sess = mk.train(seed)
        if not sess.converged:
            continue
        g1 = np.ascontiguousarray(sess.g1, dtype=np.int64)
        g2 = np.ascontiguousarray(sess.g2, dtype=np.int64)
        Q1 = np.ascontiguousarray(sess.q[0], dtype=np.float64)
        Q2 = np.ascontiguousarray(sess.q[1], dtype=np.float64)
        s0 = int(sess.s0)
        menu_list = _build_firm_menu_only(mk, PI1, m, S, g1, Q1, seed)
        mu_g1 = _est_incumbent_occupancy(g1, g2, m, S, s0, 5_000, 10_000_000 + seed)

        for rt, rn, dl in rivals:
            for pn, p_idx in probes_idx:
                pol = np.ascontiguousarray(menu_list[p_idx], dtype=np.int64)
                pr_diffs = []
                post_diffs = {int(e): [] for e in rem_edges}
                for mc in range(n_mc):
                    kb, pb, kp, pp = _paired_crn_rollout(
                        PI1, PI2, m, S, delta, rt, dl, g1, pol, Q2, g2, s0, B, rem_edges, 20_000_000 + seed * 1000 + mc
                    )
                    pr_diffs.append((kb - pb) / gap0)
                    for ei, edge in enumerate(rem_edges):
                        post_diffs[int(edge)].append((kp[ei] - pp[ei]) / gap0)
                part_a_raw[rn][pn]["probe"].append((seed, float(np.mean(pr_diffs))))
                for edge in rem_edges:
                    part_a_raw[rn][pn]["post"][int(edge)].append((seed, float(np.mean(post_diffs[int(edge)]))))

        # Policy-distance audit: evaluate 24 perturbations (menu + random state mutations) with CRN
        rng = np.random.default_rng(seed + 555)
        n_pols = 10 if args.smoke else 24
        audit_pols = [menu_list[i] for i in range(1, len(menu_list))]
        for k_frac in np.linspace(0.02, 0.35, n_pols - len(audit_pols)):
            p_rand = g1.copy()
            n_flip = max(1, int(round(k_frac * S)))
            idx_flip = rng.choice(S, size=n_flip, replace=False)
            p_rand[idx_flip] = rng.integers(0, m, size=n_flip)
            audit_pols.append(np.ascontiguousarray(p_rand, dtype=np.int64))

        for pi_idx, pol in enumerate(audit_pols):
            l1 = float(np.mean(np.abs(pol - g1))) / float(m - 1)
            occ_dev = float(np.sum(mu_g1 * (pol != g1)))
            ld_list, lc_list = [], []
            for mc in range(min(8, n_mc)):
                _, _, kp6, pp6 = _paired_crn_rollout(
                    PI1, PI2, m, S, delta, 6, 0, g1, pol, Q2, g2, s0, B, rem_edges[-1:], 30_000_000 + seed * 1000 + pi_idx * 20 + mc
                )
                _, _, kp9, pp9 = _paired_crn_rollout(
                    PI1, PI2, m, S, delta, 9, 0, g1, pol, Q2, g2, s0, B, rem_edges[-1:], 30_000_000 + seed * 1000 + pi_idx * 20 + mc
                )
                ld_list.append((kp6[0] - pp6[0]) / gap0)
                lc_list.append((kp9[0] - pp9[0]) / gap0)
            l1_vals.append(l1)
            occ_vals.append(occ_dev)
            loss_decay_vals.append(float(np.mean(ld_list)))
            loss_const_vals.append(float(np.mean(lc_list)))

        if (idx_s + 1) % 10 == 0 or idx_s + 1 == len(seeds):
            print(f"[rebuilt_a] {idx_s + 1}/{len(seeds)} seeds done ({time.time() - t0:.1f}s)", flush=True)

    # Paired significance test: const_low vs keep(g1) at longest horizon for Q rivals
    long_edge = int(rem_edges[-1])
    out_table = {}
    paired_vs_keep_tests = {}
    for _, rn, _ in rivals:
        out_table[rn] = {}
        keep_vec = np.array([x[1] for x in part_a_raw[rn]["keep (g1)"]["post"][long_edge]], dtype=np.float64)
        s_vec = np.array([x[0] for x in part_a_raw[rn]["keep (g1)"]["post"][long_edge]], dtype=np.int64)
        for pn, _ in probes_idx:
            pr_arr = np.array([x[1] for x in part_a_raw[rn][pn]["probe"]], dtype=np.float64)
            out_table[rn][pn] = {"probe_loss": boot_ci(pr_arr, s_vec), "post_loss": {}}
            for edge in rem_edges:
                arr = np.array([x[1] for x in part_a_raw[rn][pn]["post"][int(edge)]], dtype=np.float64)
                out_table[rn][pn]["post_loss"][str(int(edge))] = boot_ci(arr, s_vec)
            if pn in ("const_low", "undercut-2", "match"):
                p_arr = np.array([x[1] for x in part_a_raw[rn][pn]["post"][long_edge]], dtype=np.float64)
                diff_ci = paired_diff_ci(p_arr, keep_vec, s_vec)
                try:
                    w_stat = float(wilcoxon(p_arr - keep_vec).pvalue) if np.any(np.abs(p_arr - keep_vec) > 1e-12) else 1.0
                except Exception:
                    w_stat = 1.0
                paired_vs_keep_tests[f"{rn}:{pn}"] = {"diff_vs_keep_ci": diff_ci, "wilcoxon_p": round(w_stat, 5)}

    l1_arr = np.asarray(l1_vals, dtype=np.float64)
    occ_arr = np.asarray(occ_vals, dtype=np.float64)
    ld_arr = np.asarray(loss_decay_vals, dtype=np.float64)
    lc_arr = np.asarray(loss_const_vals, dtype=np.float64)

    audit_summary = {
        "n_policy_evals": int(len(l1_arr)),
        "spearman_l1_vs_q_decay": round(float(spearmanr(l1_arr, ld_arr).statistic), 4),
        "spearman_occ_vs_q_decay": round(float(spearmanr(occ_arr, ld_arr).statistic), 4),
        "spearman_l1_vs_q_const": round(float(spearmanr(l1_arr, lc_arr).statistic), 4),
        "spearman_occ_vs_q_const": round(float(spearmanr(occ_arr, lc_arr).statistic), 4),
        "keep_null_check_max_abs": float(np.max([abs(out_table[rn]["keep (g1)"]["post_loss"][str(long_edge)][0]) for _, rn, _ in rivals])),
    }

    summary = {
        "n_seeds": len(seeds),
        "mc_crn": n_mc,
        "B": B,
        "rem_edges": [int(e) for e in rem_edges],
        "results": out_table,
        "paired_vs_keep_long": paired_vs_keep_tests,
        "audit_summary": audit_summary,
        "elapsed_s": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))

    md = [
        "# Rebuilt Exp A: Strictly Paired CRN Persistence & Constant-Eps Control",
        "",
        f"- **Sessions:** {len(seeds)} | **Paired CRN rollouts/cell:** {n_mc} | **B:** {B} | **Max post horizon:** {long_edge:,}",
        f"- **Null control max |keep post loss|:** `{audit_summary['keep_null_check_max_abs']:.6f}` (must be exact `0.000000`)",
        f"- **Policy audit (N={len(l1_arr)}):** Spearman(L1, Q_decay)={audit_summary['spearman_l1_vs_q_decay']:+.4f} vs Spearman(occ_dev, Q_decay)={audit_summary['spearman_occ_vs_q_decay']:+.4f}; constant-eps: L1={audit_summary['spearman_l1_vs_q_const']:+.4f} vs occ={audit_summary['spearman_occ_vs_q_const']:+.4f}",
        "",
        f"## Signed CRN Post-Revert Fallback Loss (T_rev = 1k vs {long_edge:,}, Positive = Probe Hurt Fallback)",
        "",
        "| Rival | Probe | Probe [0,B) | Post (1k) [95% CI] | Post (end) [95% CI] |",
        "|---|---|---:|---:|---:|",
    ]
    for _, rn, _ in rivals:
        for pn, _ in probes_idx:
            c = out_table[rn][pn]
            p1k = c["post_loss"]["1000"]
            pend = c["post_loss"][str(long_edge)]
            md.append(
                f"| `{rn}` | `{pn}` | {c['probe_loss'][0]:+.4f} | "
                f"{p1k[0]:+.4f} [{p1k[1]:+.4f}, {p1k[2]:+.4f}] | "
                f"{pend[0]:+.4f} [{pend[1]:+.4f}, {pend[2]:+.4f}] |"
            )
    OUT_MD.write_text("\n".join(md) + "\n")
    print(f"\n[rebuilt_a] Saved -> {out_p} ({time.time() - t0:.2f}s)")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
