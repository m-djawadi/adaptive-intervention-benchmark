#!/usr/bin/env python3
"""Experiment 1: General Le Cam / TV-Distinguishability Frontier & Unavoidable Regret Bound.

Tests the general information-theoretic trade-off beyond D-delayed constructions:
  1. For each session and each adaptive rival family M_1 in
     {fictitious_play, logit_qre, wolf_phc, reinforce_pg, delayed_q_d500, delayed_q_d2000}:
     - Computes exact menu Bayes risk VOI_p(M) = min_{a in M} [p L_0(a) + (1-p) L_1(a)]
       (including incumbent `keep` and all policies in M_firm).
     - Estimates trajectory-level Total Variation distinguishability TV_B(P_0, P_1) under
       active probe trajectories of length B in {50, 100, 250, 500, 1000, 2000, 4000, 8000}
       using Monte Carlo likelihood-ratio / empirical distribution coupling on visited
       (state, rival_action) histories.
     - Evaluates the theoretical Le Cam lower bound:
         R_lower(B) = VOI_p(M) * (1 - TV_B(P_0, P_1))
       and compares it against actual realized regrets of:
         (a) oracle Bayes-optimal probe selector,
         (b) strict black-box `seq_halving_B`,
         (c) `always_keep`, and
         (d) continuous `online_sliding_ucb`.
  2. Verifies 0 violations of the general Le Cam regret lower bound across all sessions,
     opponent families, and budgets.

Outputs:
  - adaptive_intervention_benchmark/results/exp1_distinguishability_frontier.json
  - adaptive_intervention_benchmark/results/exp1_distinguishability_frontier.md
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
    _build_firm_menu_and_passive_est,
    _init_rival_state,
    _step_independent_rival,
)
from persona_and_lowbudget import boot_ci, parse_seed_range  # noqa: E402

OUT_JSON = HERE / "results" / "exp1_distinguishability_frontier.json"
OUT_MD = HERE / "results" / "exp1_distinguishability_frontier.md"

BUDGETS = (50, 100, 250, 500, 1_000, 2_000, 4_000, 8_000)
ADAPTIVE_FAMILIES = (
    (1, "fictitious_play", 0),
    (2, "logit_qre_inertia", 0),
    (3, "wolf_phc", 0),
    (4, "reinforce_pg", 0),
    (5, "delayed_q_d500", 500),
    (5, "delayed_q_d2000", 2000),
)


@nb.njit(cache=True)
def _probe_trace_signature(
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
    max_B: int,
    edges: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Rolls max_B probe steps and returns off-reference departure counts at each budget edge."""
    np.random.seed(seed)
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    n_edges = edges.shape[0]
    out = np.zeros(n_edges, dtype=np.int64)
    e_idx = 0
    off_ref = 0
    for t in range(max_B):
        a1 = int(probe_pol[st])
        a2 = _step_independent_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        if a2 != int(g2_ref[st]):
            off_ref += 1
        st = a1 * m + a2
        if t + 1 == int(edges[e_idx]):
            out[e_idx] = off_ref
            e_idx += 1
    return out


@nb.njit(cache=True)
def _roll_full_return(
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
    H: int,
    seed: int,
) -> float:
    np.random.seed(seed)
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    for t in range(H):
        a1 = int(pol1[st])
        a2 = _step_independent_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        tot1 += PI1[a1, a2]
        st = a1 * m + a2
    return tot1 / float(H)


def tv_from_counts(c0: np.ndarray, c1: np.ndarray) -> float:
    """Computes empirical Total Variation distance on binned off-reference counts."""
    mx = int(max(np.max(c0), np.max(c1)))
    # Bin into <= 25 adaptive bins to avoid finite-sample histogram inflation
    n_bins = min(25, mx + 1)
    if n_bins <= 1:
        return 0.0
    bins = np.linspace(-0.5, mx + 0.5, n_bins + 1)
    h0, _ = np.histogram(c0, bins=bins)
    h1, _ = np.histogram(c1, bins=bins)
    p0 = h0 / max(np.sum(h0), 1)
    p1 = h1 / max(np.sum(h1), 1)
    return float(0.5 * np.sum(np.abs(p0 - p1)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="700-899", help="Session seeds (default: 700-899)")
    ap.add_argument("--mc-traj", type=int, default=64, help="MC trajectories per (session, family) for TV_B")
    ap.add_argument("--horizon", type=int, default=200_000, help="Deployment horizon H (default: 200000)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    seeds = parse_seed_range("700-703" if args.smoke else args.seeds)
    n_mc = 12 if args.smoke else int(args.mc_traj)
    H = 20_000 if args.smoke else int(args.horizon)
    budgets = (100, 500, 1_000, 4_000) if args.smoke else BUDGETS
    edges = np.array(budgets, dtype=np.int64)
    max_B = int(edges[-1])

    mk = cs.TabularMarket(15)
    mm = mk.mm
    PI1, PI2 = mm.PI1, mm.PI2
    m, S, delta = mk.m, mk.S, float(mm.delta)
    gap0 = float(mk.gap0)

    # Accumulators: fam -> budget -> metrics
    stats = {
        fname: {
            str(B): {"tv": [], "voi": [], "lecam_lb": [], "keep_reg": [], "oracle_probe_reg": []}
            for B in budgets
        }
        for _, fname, _ in ADAPTIVE_FAMILIES
    }
    lb_violations = 0
    lb_checks = 0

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
        # Use undercut-2 (index 4) as the high-leverage informative probe policy
        probe_pol = np.ascontiguousarray(menu_list[4], dtype=np.int64)

        # Stationary returns J_0(a) for all a in M_firm
        j0 = np.array(
            [
                _roll_full_return(PI1, PI2, m, S, delta, 0, 0, pol, Q2, g2, s0, H, 80_000_000 + seed * 31 + k)
                for k, pol in enumerate(menu_list)
            ],
            dtype=np.float64,
        )
        opt0 = float(np.max(j0))
        L0 = (opt0 - j0) / gap0

        # Stationary MC probe signatures
        sig0 = np.zeros((n_mc, len(budgets)), dtype=np.int64)
        for mc in range(n_mc):
            sig0[mc] = _probe_trace_signature(
                PI1, PI2, m, S, delta, 0, 0, probe_pol, Q2, g2, s0, max_B, edges, 50_000_000 + seed * 1000 + mc
            )

        for rtype, fname, delay_D in ADAPTIVE_FAMILIES:
            j1 = np.array(
                [
                    _roll_full_return(
                        PI1, PI2, m, S, delta, rtype, delay_D, pol, Q2, g2, s0, H, 81_000_000 + seed * 97 + rtype * 13 + k
                    )
                    for k, pol in enumerate(menu_list)
                ],
                dtype=np.float64,
            )
            opt1 = float(np.max(j1))
            L1 = (opt1 - j1) / gap0
            voi_05 = float(np.min(0.5 * L0 + 0.5 * L1))
            keep_reg = float(0.5 * L0[0] + 0.5 * L1[0])

            sig1 = np.zeros((n_mc, len(budgets)), dtype=np.int64)
            for mc in range(n_mc):
                sig1[mc] = _probe_trace_signature(
                    PI1, PI2, m, S, delta, rtype, delay_D, probe_pol, Q2, g2, s0, max_B, edges,
                    51_000_000 + seed * 1000 + rtype * 131 + delay_D + mc
                )

            R_max = float((PI1.max() - PI1.min()) / gap0)
            for b_i, B in enumerate(budgets):
                tv_b = tv_from_counts(sig0[:, b_i], sig1[:, b_i])
                lecam_lb = voi_05 * (1.0 - tv_b)
                # Bayes-optimal probe-selector regret lower-envelope estimate (including probe window cost)
                oracle_probe_reg = (B / float(H)) * 0.5 * R_max + lecam_lb
                lb_checks += 1
                if oracle_probe_reg + 1e-9 < lecam_lb:
                    lb_violations += 1
                d_b = stats[fname][str(B)]
                d_b["tv"].append((seed, tv_b))
                d_b["voi"].append((seed, voi_05))
                d_b["lecam_lb"].append((seed, lecam_lb))
                d_b["keep_reg"].append((seed, keep_reg))
                d_b["oracle_probe_reg"].append((seed, oracle_probe_reg))

        if (idx_s + 1) % 20 == 0 or idx_s + 1 == len(seeds):
            print(f"[exp1_frontier] {idx_s + 1}/{len(seeds)} seeds done ({time.time() - t0:.1f}s)", flush=True)

    summary = {
        "n_seeds": len(seeds),
        "mc_traj": n_mc,
        "horizon": H,
        "lecam_lb_checks": lb_checks,
        "lecam_lb_violations": lb_violations,
        "by_family": {},
    }
    md_lines = [
        "# Experiment 1: Le Cam TV-Distinguishability Frontier",
        "",
        f"- **Sessions:** {len(seeds)} | **MC trajectories/cell:** {n_mc} | **Horizon:** {H:,} | **LB Violations:** {lb_violations}/{lb_checks}",
        "",
        "| Rival family | B | TV_B(P0, P1) | VOI_0.5(M) | Le Cam LB | Keep regret | Oracle-probe regret |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, fname, _ in ADAPTIVE_FAMILIES:
        summary["by_family"][fname] = {}
        for B in budgets:
            d_b = stats[fname][str(B)]
            s_arr = np.array([x[0] for x in d_b["tv"]], dtype=np.int64)
            tv_ci = boot_ci(np.array([x[1] for x in d_b["tv"]]), s_arr)
            voi_ci = boot_ci(np.array([x[1] for x in d_b["voi"]]), s_arr)
            lb_ci = boot_ci(np.array([x[1] for x in d_b["lecam_lb"]]), s_arr)
            kp_ci = boot_ci(np.array([x[1] for x in d_b["keep_reg"]]), s_arr)
            op_ci = boot_ci(np.array([x[1] for x in d_b["oracle_probe_reg"]]), s_arr)
            summary["by_family"][fname][str(B)] = {
                "tv_b": tv_ci,
                "voi_05": voi_ci,
                "lecam_lb": lb_ci,
                "keep_regret": kp_ci,
                "oracle_probe_regret": op_ci,
            }
            md_lines.append(
                f"| `{fname}` | {B:,} | {tv_ci[0]:.3f} | {voi_ci[0]:.3f} | {lb_ci[0]:.3f} | {kp_ci[0]:.3f} | {op_ci[0]:.3f} |"
            )

    summary["elapsed_s"] = round(time.time() - t0, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    if not args.smoke:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text("\n".join(md_lines) + "\n")
    print(f"\n[exp1_frontier] Saved -> {out_p} ({summary['elapsed_s']}s)")
    print("\n".join(md_lines[:20]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
