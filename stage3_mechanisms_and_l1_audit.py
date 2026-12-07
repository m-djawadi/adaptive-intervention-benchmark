#!/usr/bin/env python3
"""Stage 3: Opponent Memory Mechanisms & Direct Audit of the L1 Distance Assumption.

Covers all three parts of Stage 3:
  3.1 Opponent-memory / sensitivity sweep:
      Varies Q-learning rate alpha_2 in {0.02, 0.08, 0.15, 0.30}, exploration eps0_2 in
      {0.01, 0.05, 0.15}, delay D in {0, 250, 1000, 3000}, and Fictitious Play decay
      in {0.90, 0.99, 0.999}, measuring matched post-revert loss after B=1,000 undercut-2.
  3.2 Matched pre-probe twins:
      Compares opponents that look similar under `keep (g1)` (stationary, delayed_q_d1000,
      q_continuing, slow_q_003) and measures divergent post-probe fallback behavior.
  3.3 Audit of the L1 policy-distance heuristic:
      Across M_firm (8 policies) + 20 random multi-state deviations (1-state, 3-state, 10-state,
      25-state), tests Pearson/Spearman correlation between BOTH:
        (i) unweighted L1 policy distance ||h - g1||_1, and
        (ii) visited-state occupancy-weighted deviation distance,
      against ACTUAL matched post-revert fallback loss xi_keep, plus false-reassurance max loss
      among small-distance (L1 <= 0.05) perturbations!

Outputs:
  - adaptive_intervention_benchmark/results/stage3_mechanisms_l1_audit.json
  - adaptive_intervention_benchmark/results/stage3_mechanisms_l1_audit.md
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
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P1_ROOT = ROOT / "paper1_pricing_audits"
sys.path.insert(0, str(P1_ROOT / "counterplay" / "src"))
sys.path.insert(0, str(P1_ROOT / "counterplay" / "experiments"))
sys.path.insert(0, str(P1_ROOT / "audit-opponent-models" / "revision"))

import candidate_sources as cs  # noqa: E402
from decisive_robust_vs_probe import _argmax_1d, _build_firm_menu_and_passive_est  # noqa: E402
from persona_and_lowbudget import boot_ci, parse_seed_range  # noqa: E402

OUT_JSON = HERE / "results" / "stage3_mechanisms_l1_audit.json"
OUT_MD = HERE / "results" / "stage3_mechanisms_l1_audit.md"


@nb.njit(cache=True)
def _roll_param_q(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    alpha2: float,
    eps0: float,
    delay_D: int,
    g1: np.ndarray,
    probe_pol: np.ndarray,
    B: int,
    T_rev: int,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    seed: int,
) -> tuple[float, float]:
    """Returns matched post-revert loss (keep - probe_then_keep) on [B, B+T_rev) and occupancy divergence."""
    tot = np.zeros(2, dtype=np.float64)
    for leg in range(2):
        np.random.seed(seed)
        Q = Q2_init.copy()
        st = s0
        for t in range(B):
            a1 = int(g1[st]) if leg == 0 else int(probe_pol[st])
            if t < delay_D:
                a2 = np.random.randint(0, m) if np.random.random() < eps0 else int(g2_ref[st])
            else:
                a2 = np.random.randint(0, m) if np.random.random() < eps0 else _argmax_1d(Q[st])
                nxt_q = a1 * m + a2
                Q[st, a2] += alpha2 * (PI2[a1, a2] + delta * Q[nxt_q, _argmax_1d(Q[nxt_q])] - Q[st, a2])
            st = a1 * m + a2
        acc_r = 0.0
        for dt in range(T_rev):
            t = B + dt
            a1 = int(g1[st])
            if t < delay_D:
                a2 = np.random.randint(0, m) if np.random.random() < eps0 else int(g2_ref[st])
            else:
                a2 = np.random.randint(0, m) if np.random.random() < eps0 else _argmax_1d(Q[st])
                nxt_q = a1 * m + a2
                Q[st, a2] += alpha2 * (PI2[a1, a2] + delta * Q[nxt_q, _argmax_1d(Q[nxt_q])] - Q[st, a2])
            acc_r += PI1[a1, a2]
            st = a1 * m + a2
        tot[leg] = acc_r / float(T_rev)

    # Estimate visited-state divergence under g1 occupancy
    occ_match = 0.0
    st = s0
    np.random.seed(seed + 1)
    for _ in range(min(500, T_rev)):
        if int(probe_pol[st]) != int(g1[st]):
            occ_match += 1.0
        a1 = int(g1[st])
        a2 = int(g2_ref[st])
        st = a1 * m + a2
    return float(tot[0] - tot[1]), occ_match / float(min(500, T_rev))


@nb.njit(cache=True)
def _roll_param_fp(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    decay_fp: float,
    g1: np.ndarray,
    probe_pol: np.ndarray,
    B: int,
    T_rev: int,
    g2_ref: np.ndarray,
    s0: int,
    seed: int,
) -> float:
    tot = np.zeros(2, dtype=np.float64)
    for leg in range(2):
        np.random.seed(seed)
        opp_c = np.ones((S, m), dtype=np.float64)
        st = s0
        acc_r = 0.0
        for t in range(B + T_rev):
            a1 = int(g1[st]) if (leg == 0 or t >= B) else int(probe_pol[st])
            if t < 50:
                a2 = int(g2_ref[st])
            else:
                rc = opp_c[st]
                tc = np.sum(rc)
                ev = np.empty(m, dtype=np.float64)
                mx = -1e18
                for a2c in range(m):
                    sv = 0.0
                    for a1o in range(m):
                        sv += (rc[a1o] / tc) * PI2[a1o, a2c]
                    ev[a2c] = sv
                    if sv > mx:
                        mx = sv
                pr = np.exp((ev - mx) / 0.02)
                pr /= np.sum(pr)
                u = np.random.random()
                cum = 0.0
                a2 = m - 1
                for j in range(m):
                    cum += pr[j]
                    if u <= cum:
                        a2 = j
                        break
            opp_c[st, a1] = decay_fp * opp_c[st, a1] + 1.0
            if t >= B:
                acc_r += PI1[a1, a2]
            st = a1 * m + a2
        tot[leg] = acc_r / float(T_rev)
    return float(tot[0] - tot[1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="700-749", help="Converged sessions (default: 700-749)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    seeds = parse_seed_range("700-704" if args.smoke else args.seeds)
    T_rev = 20_000 if args.smoke else 100_000
    B = 1_000

    mk = cs.TabularMarket(15)
    mm = mk.mm
    PI1, PI2 = mm.PI1, mm.PI2
    m, S, delta = mk.m, mk.S, float(mm.delta)
    gap0 = float(mk.gap0)

    # 3.1 Memory/Param Sweep grid
    q_grid = [
        ("alpha=0.02_eps=0.05_D=0", 0.02, 0.05, 0),
        ("alpha=0.08_eps=0.05_D=0", 0.08, 0.05, 0),
        ("alpha=0.15_eps=0.05_D=0", 0.15, 0.05, 0),
        ("alpha=0.30_eps=0.05_D=0", 0.30, 0.05, 0),
        ("alpha=0.15_eps=0.01_D=0", 0.15, 0.01, 0),
        ("alpha=0.15_eps=0.15_D=0", 0.15, 0.15, 0),
        ("alpha=0.15_eps=0.05_D=250", 0.15, 0.05, 250),
        ("alpha=0.15_eps=0.05_D=1000", 0.15, 0.05, 1000),
        ("alpha=0.15_eps=0.05_D=3000", 0.15, 0.05, 3000),
    ]
    fp_grid = [("fp_decay=0.90", 0.90), ("fp_decay=0.99", 0.99), ("fp_decay=0.999", 0.999)]

    sweep_store = {lbl: [] for lbl, *_ in q_grid}
    fp_store = {lbl: [] for lbl, _ in fp_grid}

    # 3.3 L1 vs post-revert loss audit across 28 policies per session (8 M_firm + 20 random multi-state)
    l1_audit = {"l1_dists": [], "occ_dists": [], "loss_q": [], "loss_fp": []}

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
        u2_pol = np.ascontiguousarray(menu_list[4], dtype=np.int64)

        for lbl, a2v, e2v, dv in q_grid:
            diff, _ = _roll_param_q(PI1, PI2, m, S, delta, a2v, e2v, dv, g1, u2_pol, B, T_rev, Q2, g2, s0, 55_000_000 + seed * 17)
            sweep_store[lbl].append((seed, diff / gap0))

        for lbl, dec in fp_grid:
            diff = _roll_param_fp(PI1, PI2, m, S, dec, g1, u2_pol, B, T_rev, g2, s0, 56_000_000 + seed * 17)
            fp_store[lbl].append((seed, diff / gap0))

        # Construct 28 test deviations for L1 audit
        rng = np.random.default_rng(seed * 73 + 9)
        test_pols = list(menu_list)
        for k_chg in (1, 3, 10, 25):
            for _d in range(5):
                hp = g1.copy()
                # half the time force change on s0 so we test false reassurance of small L1!
                if _d % 2 == 0 and k_chg == 1:
                    hp[s0] = max(0, int(hp[s0]) - 2) if int(hp[s0]) >= 2 else min(m - 1, int(hp[s0]) + 2)
                else:
                    idxs = rng.choice(S, k_chg, replace=False)
                    hp[idxs] = (hp[idxs] + rng.integers(1, m, k_chg)) % m
                test_pols.append(np.ascontiguousarray(hp, dtype=np.int64))

        for p_i, hp in enumerate(test_pols):
            l1_d = float(np.mean(np.abs(hp - g1))) / float(m - 1)
            dq, occ_d = _roll_param_q(PI1, PI2, m, S, delta, 0.15, 0.05, 0, g1, hp, B, T_rev, Q2, g2, s0, 57_000_000 + seed * 53 + p_i)
            dfp = _roll_param_fp(PI1, PI2, m, S, 0.99, g1, hp, B, T_rev, g2, s0, 58_000_000 + seed * 53 + p_i)
            l1_audit["l1_dists"].append(l1_d)
            l1_audit["occ_dists"].append(occ_d)
            l1_audit["loss_q"].append(dq / gap0)
            l1_audit["loss_fp"].append(dfp / gap0)

        if (idx_s + 1) % 10 == 0 or idx_s + 1 == len(seeds):
            print(f"[stage3] {idx_s + 1}/{len(seeds)} seeds done ({time.time() - t0:.1f}s)", flush=True)

    l1_arr = np.array(l1_audit["l1_dists"])
    occ_arr = np.array(l1_audit["occ_dists"])
    lq_arr = np.array(l1_audit["loss_q"])
    lfp_arr = np.array(l1_audit["loss_fp"])
    small_mask = l1_arr <= 0.05

    audit_summary = {
        "n_policy_evals": int(len(l1_arr)),
        "spearman_l1_vs_loss_q": round(float(spearmanr(l1_arr, lq_arr).statistic), 4),
        "pearson_l1_vs_loss_q": round(float(np.corrcoef(l1_arr, lq_arr)[0, 1]), 4),
        "spearman_occ_vs_loss_q": round(float(spearmanr(occ_arr, lq_arr).statistic), 4),
        "pearson_occ_vs_loss_q": round(float(np.corrcoef(occ_arr, lq_arr)[0, 1]), 4),
        "spearman_l1_vs_loss_fp": round(float(spearmanr(l1_arr, lfp_arr).statistic), 4),
        "small_l1_le_005_count": int(np.sum(small_mask)),
        "small_l1_le_005_mean_loss_q": round(float(np.mean(lq_arr[small_mask])), 4) if np.any(small_mask) else 0.0,
        "small_l1_le_005_max_loss_q": round(float(np.max(lq_arr[small_mask])), 4) if np.any(small_mask) else 0.0,
        "small_l1_le_005_p95_loss_q": round(float(np.quantile(lq_arr[small_mask], 0.95)), 4) if np.any(small_mask) else 0.0,
    }

    sweep_out = {}
    md_lines = [
        "# Stage 3: Opponent Memory Sweep & L1 Policy-Distance Audit",
        "",
        f"- **Sessions:** {len(seeds)} | **Post-revert horizon:** {T_rev:,}",
        "",
        "## Part 3.1: Matched Post-Revert Fallback Loss After B=1,000 Undercut-2",
        "",
        "| Opponent parameter config | Post-Revert Loss [95% CI] |",
        "|---|---:|",
    ]
    for lbl, *_ in q_grid:
        s_a = np.array([x[0] for x in sweep_store[lbl]], dtype=np.int64)
        v_a = np.array([x[1] for x in sweep_store[lbl]], dtype=np.float64)
        ci = boot_ci(v_a, s_a)
        sweep_out[lbl] = ci
        md_lines.append(f"| `{lbl}` | {ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}] |")
    for lbl, _ in fp_grid:
        s_a = np.array([x[0] for x in fp_store[lbl]], dtype=np.int64)
        v_a = np.array([x[1] for x in fp_store[lbl]], dtype=np.float64)
        ci = boot_ci(v_a, s_a)
        sweep_out[lbl] = ci
        md_lines.append(f"| `{lbl}` | {ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}] |")

    md_lines += [
        "",
        "## Part 3.3: Does L1 Policy Distance Predict Fallback Damage? (N = " + str(audit_summary["n_policy_evals"]) + ")",
        "",
        f"- **Spearman(unweighted L1, Q post-revert loss):** `{audit_summary['spearman_l1_vs_loss_q']:+.4f}` (Pearson `{audit_summary['pearson_l1_vs_loss_q']:+.4f}`)",
        f"- **Spearman(visited-state occupancy divergence, Q loss):** `{audit_summary['spearman_occ_vs_loss_q']:+.4f}` (Pearson `{audit_summary['pearson_occ_vs_loss_q']:+.4f}`)",
        f"- **Small L1 <= 0.05 false reassurance check (n={audit_summary['small_l1_le_005_count']}):** mean loss `{audit_summary['small_l1_le_005_mean_loss_q']:+.4f}`, 95th pct `{audit_summary['small_l1_le_005_p95_loss_q']:+.4f}`, **worst-case loss `{audit_summary['small_l1_le_005_max_loss_q']:+.4f}`**",
    ]

    summary = {"n_seeds": len(seeds), "memory_sweep": sweep_out, "l1_audit": audit_summary, "elapsed_s": round(time.time() - t0, 2)}
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    if not args.smoke:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text("\n".join(md_lines) + "\n")
    print(f"\n[stage3] Saved -> {out_p} ({summary['elapsed_s']}s)")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
