#!/usr/bin/env python3
"""Experiment 2: Full (Horizon H x Probe Budget B x Prior p) Phase Diagram.

Maps the exact dominance regions across 200 sessions (seeds 700-899),
9 horizons H in {1k, 2k, 5k, 10k, 20k, 50k, 100k, 200k, 500k},
5 probe budgets B in {250, 500, 1000, 2500, 5000}, and
5 regime priors p in {0.0, 0.25, 0.5, 0.75, 1.0} (where p = P(stationary)):
  - always_keep
  - passive_log_frozen_br
  - seq_halving_B for B in {250, 500, 1000, 2500, 5000}
  - online_sliding_ucb (never freezes)
  - online_q_relearner (never freezes)

Outputs:
  - adaptive_intervention_benchmark/results/exp2_phase_diagram.json
  - adaptive_intervention_benchmark/results/exp2_phase_diagram.md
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
    _eval_fixed_policy_horizons,
    _eval_online_q_relearn_horizons,
    _eval_online_ucb_horizons,
    _init_rival_state,
    _step_independent_rival,
)
from persona_and_lowbudget import boot_ci, parse_seed_range  # noqa: E402

OUT_JSON = HERE / "results" / "exp2_phase_diagram.json"
OUT_MD = HERE / "results" / "exp2_phase_diagram.md"

HORIZONS = (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000)
BUDGETS = (250, 500, 1_000, 2_500, 5_000)
PRIORS = (0.0, 0.25, 0.50, 0.75, 1.0)
RIVALS = (
    (0, "stationary_eps005", 0),
    (1, "fictitious_play", 0),
    (2, "logit_qre_inertia", 0),
    (3, "wolf_phc", 0),
    (4, "reinforce_pg", 0),
    (5, "delayed_q_d2000", 2000),
)


@nb.njit(cache=True)
def _eval_seq_halving_budget_horizons(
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
    budget_B: int,
    edges: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Parameterized Sequential Halving probe for arbitrary budget_B across all horizon edges."""
    np.random.seed(seed)
    K = menu.shape[0]
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    n_edges = edges.shape[0]
    out = np.zeros(n_edges, dtype=np.float64)
    e_idx = 0
    max_H = int(edges[n_edges - 1])

    b_inc = max(40, budget_B // 5)
    inc_vals = np.zeros(b_inc, dtype=np.float64)
    t_glob = 0
    for t in range(b_inc):
        a1 = int(menu[0, st])
        a2 = _step_independent_rival(
            rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        r1 = PI1[a1, a2]
        inc_vals[t] = r1
        tot1 += r1
        st = a1 * m + a2
        t_glob += 1
        if e_idx < n_edges and t_glob == int(edges[e_idx]):
            out[e_idx] = tot1 / float(t_glob)
            e_idx += 1

    inc_mean = np.mean(inc_vals)
    b_rem = max(24, budget_B - b_inc)
    per_round = max(8, b_rem // 3)
    active = np.arange(K)
    best_vals = np.zeros(per_round, dtype=np.float64)
    best_n = 0

    for rnd in range(3):
        n_a = active.shape[0]
        per_arm = max(1, per_round // n_a)
        scores = np.zeros(n_a, dtype=np.float64)
        for i_a in range(n_a):
            arm = active[i_a]
            acc = 0.0
            for j_s in range(per_arm):
                a1 = int(menu[arm, st])
                a2 = _step_independent_rival(
                    rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
                )
                r1 = PI1[a1, a2]
                acc += r1
                tot1 += r1
                if rnd == 2 and i_a == 0 and j_s < per_round:
                    best_vals[j_s] = r1
                    best_n = j_s + 1
                st = a1 * m + a2
                t_glob += 1
                if e_idx < n_edges and t_glob == int(edges[e_idx]):
                    out[e_idx] = tot1 / float(t_glob)
                    e_idx += 1
            scores[i_a] = acc / float(per_arm)
        order = np.argsort(scores)[::-1]
        active = active[order[: max(1, n_a // 2)]]

    best_arm = int(active[0])
    if best_arm != 0 and best_n >= 10:
        b_mean = np.mean(best_vals[:best_n])
        b_std = np.std(best_vals[:best_n])
        se = b_std / math.sqrt(float(best_n))
        deploy_arm = best_arm if (b_mean - 1.65 * se > inc_mean + 0.005) else 0
    else:
        deploy_arm = 0

    for t in range(t_glob, max_H):
        a1 = int(menu[deploy_arm, st])
        a2 = _step_independent_rival(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        tot1 += PI1[a1, a2]
        st = a1 * m + a2
        if e_idx < n_edges and (t + 1) == int(edges[e_idx]):
            out[e_idx] = tot1 / float(t + 1)
            e_idx += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="700-899", help="Session seeds (default: 700-899)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    seeds = parse_seed_range("700-703" if args.smoke else args.seeds)
    horizons = (1_000, 5_000, 20_000) if args.smoke else HORIZONS
    budgets = (500, 1_000) if args.smoke else BUDGETS
    edges = np.array(horizons, dtype=np.int64)

    mk = cs.TabularMarket(15)
    mm = mk.mm
    PI1, PI2 = mm.PI1, mm.PI2
    m, S, delta = mk.m, mk.S, float(mm.delta)

    methods = ["always_keep", "passive_log_frozen_br"] + [f"seq_halving_B{B}" for B in budgets] + [
        "online_sliding_ucb",
        "online_q_relearner",
    ]
    # raw[method][rname][h_i] -> list[(seed, gain_over_keep)]
    raw = {mn: {rn: [[] for _ in horizons] for _, rn, _ in RIVALS} for mn in methods}

    for idx_s, seed in enumerate(seeds):
        sess = mk.train(seed)
        if not sess.converged:
            continue
        g1 = np.ascontiguousarray(sess.g1, dtype=np.int64)
        g2 = np.ascontiguousarray(sess.g2, dtype=np.int64)
        Q1 = np.ascontiguousarray(sess.q[0], dtype=np.float64)
        Q2 = np.ascontiguousarray(sess.q[1], dtype=np.float64)
        s0 = int(sess.s0)
        menu_list, _, h_passive_br = _build_firm_menu_and_passive_est(mk, PI1, m, S, g1, g2, Q1, s0, seed)
        menu_arr = np.ascontiguousarray(np.stack(menu_list), dtype=np.int64)

        for rtype, rname, delay_D in RIVALS:
            bseed = 94_000_000 + seed * 101 + rtype * 17 + delay_D
            u_keep = _eval_fixed_policy_horizons(
                PI1, PI2, m, S, delta, rtype, menu_arr[0], Q2, g2, s0, edges, bseed, delay_D
            )
            u_map = {
                "always_keep": u_keep,
                "passive_log_frozen_br": _eval_fixed_policy_horizons(
                    PI1, PI2, m, S, delta, rtype, h_passive_br, Q2, g2, s0, edges, bseed, delay_D
                ),
                "online_sliding_ucb": _eval_online_ucb_horizons(
                    PI1, PI2, m, S, delta, rtype, menu_arr, Q2, g2, s0, edges, bseed, delay_D
                ),
                "online_q_relearner": _eval_online_q_relearn_horizons(
                    PI1, PI2, m, S, delta, rtype, Q1, Q2, g2, s0, edges, bseed, delay_D
                ),
            }
            for B in budgets:
                u_map[f"seq_halving_B{B}"] = _eval_seq_halving_budget_horizons(
                    PI1, PI2, m, S, delta, rtype, delay_D, menu_arr, Q2, g2, s0, B, edges, bseed
                )
            for mn, u_vec in u_map.items():
                d_vec = (u_vec - u_keep) / float(mk.gap0)
                for h_i in range(len(horizons)):
                    raw[mn][rname][h_i].append((seed, float(d_vec[h_i])))

        if (idx_s + 1) % 20 == 0 or idx_s + 1 == len(seeds):
            print(f"[exp2_phase] {idx_s + 1}/{len(seeds)} seeds done ({time.time() - t0:.1f}s)", flush=True)

    # Build phase diagram across (H, prior p)
    phase = {}
    md_lines = [
        "# Experiment 2: (H x B x p) Phase Diagram",
        "",
        f"- **Sessions:** {len(seeds)} | **Horizons:** {len(horizons)} | **Budgets:** {budgets}",
        "",
        "| Horizon H | Prior p (stat) | Winning Method | Winner Gain [95% CI] | online_sliding_ucb | best seq_halving |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    for h_i, H in enumerate(horizons):
        hk = f"H={H:,}"
        phase[hk] = {}
        for p in PRIORS:
            pk = f"p={p:.2f}"
            scores = {}
            for mn in methods:
                s_arr = np.array([x[0] for x in raw[mn]["stationary_eps005"][h_i]], dtype=np.int64)
                st_v = np.array([x[1] for x in raw[mn]["stationary_eps005"][h_i]], dtype=np.float64)
                ad_v = np.mean(
                    np.stack([np.array([x[1] for x in raw[mn][rn][h_i]]) for _, rn, _ in RIVALS[1:]], axis=0),
                    axis=0,
                )
                mix_v = p * st_v + (1.0 - p) * ad_v
                scores[mn] = boot_ci(mix_v, s_arr)
            best_m = max(methods, key=lambda m_k: scores[m_k][0])
            best_sh = max([f"seq_halving_B{B}" for B in budgets], key=lambda m_k: scores[m_k][0])
            phase[hk][pk] = {"winner": best_m, "methods": scores}
            w_ci = scores[best_m]
            md_lines.append(
                f"| {H:,} | {p:.2f} | `{best_m}` | {w_ci[0]:+.4f} [{w_ci[1]:+.4f}, {w_ci[2]:+.4f}] | "
                f"{scores['online_sliding_ucb'][0]:+.4f} | {scores[best_sh][0]:+.4f} ({best_sh}) |"
            )

    summary = {
        "n_seeds": len(seeds),
        "horizons": list(horizons),
        "budgets": list(budgets),
        "priors": list(PRIORS),
        "phase_diagram": phase,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    if not args.smoke:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text("\n".join(md_lines) + "\n")
    print(f"\n[exp2_phase] Saved -> {out_p} ({summary['elapsed_s']}s)")
    print("\n".join(md_lines[:20]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
