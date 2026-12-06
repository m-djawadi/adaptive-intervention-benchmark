#!/usr/bin/env python3
"""Experiment 3 (Converged & Safety-Audited): Cross-Domain Generalization Across Bertrand & Cournot.

Fixes the convergence mismatch in the initial draft:
  - Bertrand uses the exact 1M-step converged Calvano equilibrium sessions (`cs.TabularMarket(15).train(seed)`)
    matching Experiment 2 identically.
  - Cournot trains for 1,000,000 steps with slow exploration decay so incumbents reach settled
    near-equilibrium baselines before testing interventions.
  - Reports BOTH balanced 50/50 gain over `always_keep` AND formal safety metrics:
    worst-regime gain, harm rate P(gain < -0.005), and CVaR_0.10.

Outputs:
  - adaptive_intervention_benchmark/results/exp3_multi_domain_scaling.json
  - adaptive_intervention_benchmark/results/exp3_multi_domain_scaling.md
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
ROOT = HERE.parent
P1_ROOT = ROOT / "paper1_pricing_audits"
sys.path.insert(0, str(P1_ROOT / "counterplay" / "src"))
sys.path.insert(0, str(P1_ROOT / "counterplay" / "experiments"))
sys.path.insert(0, str(P1_ROOT / "audit-opponent-models" / "revision"))

import candidate_sources as cs  # noqa: E402
from counterplay.games import cournot_game  # noqa: E402
from decisive_robust_vs_probe import (  # noqa: E402
    _build_firm_menu_and_passive_est,
    _eval_fixed_policy_horizons,
    _eval_online_exp3_horizons,
    _eval_online_ucb_horizons,
    _eval_seq_halving_horizons,
)
from persona_and_lowbudget import boot_ci  # noqa: E402

OUT_JSON = HERE / "results" / "exp3_multi_domain_scaling.json"
OUT_MD = HERE / "results" / "exp3_multi_domain_scaling.md"

HORIZONS = (5_000, 20_000, 100_000, 200_000)
RIVAL_TYPES = (
    (0, "stationary_eps005"),
    (1, "fictitious_play"),
    (2, "logit_qre_inertia"),
    (4, "reinforce_pg"),
    (5, "delayed_q_d2000"),
)


@nb.njit(cache=True)
def _train_cournot_1m(PI1: np.ndarray, PI2: np.ndarray, m: int, delta: float, seed: int, steps: int):
    np.random.seed(seed)
    S = m * m
    Q1 = np.zeros((S, m), dtype=np.float64)
    Q2 = np.zeros((S, m), dtype=np.float64)
    st = np.random.randint(0, S)
    alpha = 0.15
    beta = 1e-5
    for t in range(steps):
        eps = np.exp(-beta * float(t))
        a1 = np.random.randint(0, m) if np.random.random() < eps else int(np.argmax(Q1[st]))
        a2 = np.random.randint(0, m) if np.random.random() < eps else int(np.argmax(Q2[st]))
        nxt = a1 * m + a2
        Q1[st, a1] += alpha * (PI1[a1, a2] + delta * np.max(Q1[nxt]) - Q1[st, a1])
        Q2[st, a2] += alpha * (PI2[a1, a2] + delta * np.max(Q2[nxt]) - Q2[st, a2])
        st = nxt
    g1 = np.argmax(Q1, axis=1).astype(np.int64)
    g2 = np.argmax(Q2, axis=1).astype(np.int64)
    return Q1, Q2, g1, g2, int(st)


def _solve_br_matrix(PI1: np.ndarray, opp_pol: np.ndarray, m: int, delta: float) -> np.ndarray:
    S = m * m
    V = np.zeros(S, dtype=np.float64)
    for _ in range(400):
        V_new = np.empty(S, dtype=np.float64)
        for s in range(S):
            a2 = int(opp_pol[s])
            best = -1e18
            for a1 in range(m):
                v = PI1[a1, a2] + delta * V[a1 * m + a2]
                if v > best:
                    best = v
            V_new[s] = best
        if np.max(np.abs(V_new - V)) < 1e-8:
            V = V_new
            break
        V = V_new
    pol = np.zeros(S, dtype=np.int64)
    for s in range(S):
        a2 = int(opp_pol[s])
        vals = [PI1[a1, a2] + delta * V[a1 * m + a2] for a1 in range(m)]
        pol[s] = int(np.argmax(vals))
    return pol


def _safety_stats(st_v: np.ndarray, ad_v: np.ndarray, bal: np.ndarray, s_arr: np.ndarray) -> dict:
    all_v = np.concatenate([st_v, ad_v])
    q10 = float(np.quantile(all_v, 0.10))
    cvar10 = float(np.mean(all_v[all_v <= q10])) if np.any(all_v <= q10) else q10
    harm = float(np.mean(all_v < -0.005))
    worst_reg = min(float(np.mean(st_v)), float(np.mean(ad_v)))
    return {
        "stationary": boot_ci(st_v, s_arr),
        "adaptive_mean": boot_ci(ad_v, s_arr),
        "balanced_50_50": boot_ci(bal, s_arr),
        "worst_regime_mean": round(worst_reg, 4),
        "harm_rate_005": round(harm, 4),
        "cvar_10": round(cvar10, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", type=int, default=100, help="Converged roots per domain (default: 100)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    n_roots = 3 if args.smoke else int(args.roots)
    horizons = (5_000, 20_000) if args.smoke else HORIZONS
    edges = np.array(horizons, dtype=np.int64)
    delta = 0.95

    mk = cs.TabularMarket(15)
    b_PI1, b_PI2, b_m, b_scale = mk.mm.PI1, mk.mm.PI2, mk.m, float(mk.gap0)

    cg = cournot_game(m=15)
    c_m = int(cg.n_actions[0])
    c_PI1 = np.ascontiguousarray(cg.payoffs[0] if cg.payoffs.ndim == 3 else cg.payoffs[0, 0], dtype=np.float64)
    c_PI2 = np.ascontiguousarray(cg.payoffs[1] if cg.payoffs.ndim == 3 else cg.payoffs[1, 0], dtype=np.float64)
    c_scale = max(float(np.max(c_PI1) - np.min(c_PI1)) * 0.25, 1e-6)

    methods = ["always_keep", "passive_log_frozen_br", "seq_halving_b1000", "online_sliding_ucb", "online_exp3"]
    summary = {"n_roots": n_roots, "horizons": list(horizons), "domains": {}}
    md_lines = [
        "# Experiment 3 (Converged & Safety-Audited): Cross-Domain Benchmark",
        "",
        f"- **Converged roots/domain:** {n_roots} | **Incumbent training:** 1M steps (exact match to Exp 2)",
        "",
    ]

    for d_name in ("Bertrand Pricing", "Cournot Quantities"):
        if d_name == "Bertrand Pricing":
            PI1, PI2, m, scale = b_PI1, b_PI2, b_m, b_scale
        else:
            PI1, PI2, m, scale = c_PI1, c_PI2, c_m, c_scale
        S = m * m
        raw = {mn: {rn: [[] for _ in horizons] for _, rn in RIVAL_TYPES} for mn in methods}

        used = 0
        seed = 700
        while used < n_roots:
            if d_name == "Bertrand Pricing":
                sess = mk.train(seed)
                seed += 1
                if not sess.converged:
                    continue
                g1 = np.ascontiguousarray(sess.g1, dtype=np.int64)
                g2 = np.ascontiguousarray(sess.g2, dtype=np.int64)
                Q1 = np.ascontiguousarray(sess.q[0], dtype=np.float64)
                Q2 = np.ascontiguousarray(sess.q[1], dtype=np.float64)
                s0 = int(sess.s0)
                menu_list, hat_g2, h_pbr = _build_firm_menu_and_passive_est(mk, PI1, m, S, g1, g2, Q1, s0, seed - 1)
                menu = np.ascontiguousarray(np.stack(menu_list), dtype=np.int64)
            else:
                Q1, Q2, g1, g2, s0 = _train_cournot_1m(PI1, PI2, m, delta, seed, 80_000 if args.smoke else 1_000_000)
                opp_last = np.arange(S, dtype=np.int64) % m
                own_myopic = np.argmax(PI1[:, opp_last], axis=0).astype(np.int64)
                q1_n = np.argmax(Q1 + np.random.default_rng(seed + 19).normal(0.0, 0.02, Q1.shape), axis=1).astype(np.int64)
                menu = np.ascontiguousarray(
                    np.stack([g1, own_myopic, opp_last, np.maximum(opp_last - 1, 0), np.maximum(opp_last - 2, 0),
                              np.full(S, m // 4, np.int64), np.full(S, (3 * m) // 4, np.int64), q1_n]),
                    dtype=np.int64,
                )
                rng_log = np.random.default_rng(seed + 404)
                hat_g2 = opp_last.copy()
                cs_s = s0
                for _ in range(2_000):
                    a1p = int(g1[cs_s])
                    a2p = int(rng_log.integers(m)) if rng_log.random() < 0.02 else int(g2[cs_s])
                    hat_g2[cs_s] = a2p
                    cs_s = a1p * m + a2p
                h_pbr = np.ascontiguousarray(_solve_br_matrix(PI1, hat_g2, m, delta), dtype=np.int64)
                seed += 1

            cur_seed = seed - 1
            used += 1
            for rtype, rname in RIVAL_TYPES:
                bseed = 96_000_000 + cur_seed * 101 + rtype * 17
                u_keep = _eval_fixed_policy_horizons(PI1, PI2, m, S, delta, rtype, menu[0], Q2, g2, s0, edges, bseed)
                u_map = {
                    "always_keep": u_keep,
                    "passive_log_frozen_br": _eval_fixed_policy_horizons(PI1, PI2, m, S, delta, rtype, h_pbr, Q2, g2, s0, edges, bseed),
                    "seq_halving_b1000": _eval_seq_halving_horizons(PI1, PI2, m, S, delta, rtype, menu, Q2, g2, s0, edges, bseed),
                    "online_sliding_ucb": _eval_online_ucb_horizons(PI1, PI2, m, S, delta, rtype, menu, Q2, g2, s0, edges, bseed),
                    "online_exp3": _eval_online_exp3_horizons(PI1, PI2, m, S, delta, rtype, menu, Q2, g2, s0, edges, bseed),
                }
                for mn, u_vec in u_map.items():
                    d_vec = (u_vec - u_keep) / scale
                    for h_i in range(len(horizons)):
                        raw[mn][rname][h_i].append((cur_seed, float(d_vec[h_i])))

        d_out = {}
        md_lines.append(f"## {d_name}")
        md_lines.append("")
        md_lines.append("| Horizon | Method | Bal. Gain [95% CI] | Worst Regime | Harm Rate | CVaR 10% |")
        md_lines.append("|---:|---|---:|---:|---:|---:|")
        for h_i, H in enumerate(horizons):
            hk = f"H={H:,}"
            d_out[hk] = {}
            for mn in methods:
                s_arr = np.array([x[0] for x in raw[mn]["stationary_eps005"][h_i]], dtype=np.int64)
                st_v = np.array([x[1] for x in raw[mn]["stationary_eps005"][h_i]], dtype=np.float64)
                ad_v = np.mean(
                    np.stack([np.array([x[1] for x in raw[mn][rn][h_i]]) for _, rn in RIVAL_TYPES[1:]], axis=0),
                    axis=0,
                )
                bal = 0.5 * (st_v + ad_v)
                st_dict = _safety_stats(st_v, ad_v, bal, s_arr)
                d_out[hk][mn] = st_dict
                ci = st_dict["balanced_50_50"]
                md_lines.append(
                    f"| {H:,} | `{mn}` | {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}] | "
                    f"{st_dict['worst_regime_mean']:+.3f} | {100.0*st_dict['harm_rate_005']:.1f}% | {st_dict['cvar_10']:+.3f} |"
                )
        summary["domains"][d_name] = d_out
        md_lines.append("")
        print(f"[exp3_converged] Finished {d_name} ({time.time() - t0:.1f}s)", flush=True)

    summary["elapsed_s"] = round(time.time() - t0, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    if not args.smoke:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text("\n".join(md_lines) + "\n")
    print(f"\n[exp3_converged] Saved -> {out_p} ({summary['elapsed_s']}s)")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
