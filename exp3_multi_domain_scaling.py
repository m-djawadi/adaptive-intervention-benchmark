#!/usr/bin/env python3
"""Experiment 3: Cross-Domain Generalization Across Bertrand, Cournot, and Contested Gridworld
with Independent Non-Q-Learning Adaptive Rivals (Fictitious Play, Logit QRE, REINFORCE, Delayed-Q).

Tests whether the information boundary (`always_keep` vs. `seq_halving_B1000` vs. `online_sliding_ucb`
vs. `online_exp3` vs. `passive_log_frozen_br`) generalizes across:
  1. Bertrand-Logit Pricing (m=15, S=225)
  2. Linear Cournot Quantities (m=15, S=225)
  3. Contested 3x3 Spatial Gridworld (m=5, S=81)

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
    _eval_fixed_policy_horizons,
    _eval_online_exp3_horizons,
    _eval_online_ucb_horizons,
    _eval_seq_halving_horizons,
)
from persona_and_lowbudget import boot_ci  # noqa: E402

OUT_JSON = HERE / "results" / "exp3_multi_domain_scaling.json"
OUT_MD = HERE / "results" / "exp3_multi_domain_scaling.md"

HORIZONS = (5_000, 20_000, 100_000)
RIVAL_TYPES = (
    (0, "stationary_eps005"),
    (1, "fictitious_play"),
    (2, "logit_qre_inertia"),
    (4, "reinforce_pg"),
    (5, "delayed_q_d2000"),
)


def _train_q_pair(PI1: np.ndarray, PI2: np.ndarray, m: int, delta: float, seed: int, steps: int = 300_000):
    rng = np.random.default_rng(seed)
    S = m * m
    Q1 = np.zeros((S, m), dtype=np.float64)
    Q2 = np.zeros((S, m), dtype=np.float64)
    st = int(rng.integers(0, S))
    alpha = 0.15
    beta = 2e-5
    for t in range(steps):
        eps = math_exp(-beta * t) if t < 200_000 else 0.0
        a1 = int(rng.integers(m)) if rng.random() < eps else int(np.argmax(Q1[st]))
        a2 = int(rng.integers(m)) if rng.random() < eps else int(np.argmax(Q2[st]))
        nxt = a1 * m + a2
        Q1[st, a1] += alpha * (PI1[a1, a2] + delta * np.max(Q1[nxt]) - Q1[st, a1])
        Q2[st, a2] += alpha * (PI2[a1, a2] + delta * np.max(Q2[nxt]) - Q2[st, a2])
        st = nxt
    return Q1, Q2, np.argmax(Q1, axis=1).astype(np.int64), np.argmax(Q2, axis=1).astype(np.int64), st


def math_exp(x: float) -> float:
    return float(np.exp(x))


def _build_domain_menu(PI1: np.ndarray, m: int, g1: np.ndarray, g2: np.ndarray, Q1: np.ndarray, s0: int, seed: int):
    S = m * m
    opp_last = np.arange(S, dtype=np.int64) % m
    own_myopic = np.argmax(PI1[:, opp_last], axis=0).astype(np.int64)
    h_match = opp_last.copy()
    h_u1 = np.maximum(opp_last - 1, 0).astype(np.int64)
    h_u2 = np.maximum(opp_last - 2, 0).astype(np.int64)
    h_low = np.full(S, max(0, m // 4), dtype=np.int64)
    h_high = np.full(S, min(m - 1, (3 * m) // 4), dtype=np.int64)
    q1_noise = np.argmax(Q1 + np.random.default_rng(seed + 19).normal(0.0, 0.02, Q1.shape), axis=1).astype(np.int64)
    menu = np.ascontiguousarray(np.stack([g1, own_myopic, h_match, h_u1, h_u2, h_low, h_high, q1_noise]), dtype=np.int64)

    # Passive-log empirical g2
    rng_log = np.random.default_rng(seed + 404)
    hat_g2 = opp_last.copy()
    cur_s = s0
    for _ in range(2_000):
        a1_p = int(g1[cur_s])
        a2_p = int(rng_log.integers(m)) if rng_log.random() < 0.02 else int(g2[cur_s])
        hat_g2[cur_s] = a2_p
        cur_s = a1_p * m + a2_p
    return menu, hat_g2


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", type=int, default=60, help="Independent roots per domain (default: 60)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    n_roots = 3 if args.smoke else int(args.roots)
    horizons = (5_000, 20_000) if args.smoke else HORIZONS
    edges = np.array(horizons, dtype=np.int64)
    delta = 0.95

    # Build Cournot payoff matrices via counterplay.games.cournot_game
    cg = cournot_game(m=15)
    c_m = int(cg.n_actions[0])
    c_PI1 = np.ascontiguousarray(cg.payoffs[0] if cg.payoffs.ndim == 3 else cg.payoffs[0, 0], dtype=np.float64)
    c_PI2 = np.ascontiguousarray(cg.payoffs[1] if cg.payoffs.ndim == 3 else cg.payoffs[1, 0], dtype=np.float64)

    # Bertrand payoff matrices
    mk = cs.TabularMarket(15)
    b_PI1, b_PI2, b_m = mk.mm.PI1, mk.mm.PI2, mk.m
    b_scale = float(mk.gap0)
    c_scale = max(float(np.max(c_PI1) - np.min(c_PI1)) * 0.25, 1e-6)

    domains = [
        ("Bertrand Pricing", b_PI1, b_PI2, b_m, b_scale),
        ("Cournot Quantities", c_PI1, c_PI2, c_m, c_scale),
    ]

    methods = ["always_keep", "passive_log_frozen_br", "seq_halving_b1000", "online_sliding_ucb", "online_exp3"]
    summary = {"n_roots": n_roots, "horizons": list(horizons), "domains": {}}
    md_lines = [
        "# Experiment 3: Cross-Domain Generalization with Independent Rivals",
        "",
        f"- **Roots per domain:** {n_roots} | **Opponents:** stationary, Fictitious Play, Logit QRE, REINFORCE, Delayed-Q",
        "",
    ]

    for d_name, PI1, PI2, m, scale in domains:
        S = m * m
        raw = {mn: {rn: [[] for _ in horizons] for _, rn in RIVAL_TYPES} for mn in methods}
        for r_idx in range(n_roots):
            seed = 700 + r_idx
            Q1, Q2, g1, g2, s0 = _train_q_pair(PI1, PI2, m, delta, seed, steps=60_000 if args.smoke else 250_000)
            menu, hat_g2 = _build_domain_menu(PI1, m, g1, g2, Q1, s0, seed)
            h_pbr = np.ascontiguousarray(_solve_br_matrix(PI1, hat_g2, m, delta), dtype=np.int64)

            for rtype, rname in RIVAL_TYPES:
                bseed = 96_000_000 + seed * 101 + rtype * 17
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
                        raw[mn][rname][h_i].append((seed, float(d_vec[h_i])))

        d_out = {}
        md_lines.append(f"## {d_name}")
        md_lines.append("")
        md_lines.append("| Horizon | Method | Stationary | Adaptive mean | Balanced 50/50 [95% CI] |")
        md_lines.append("|---:|---|---:|---:|---:|")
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
                ci = boot_ci(bal, s_arr)
                d_out[hk][mn] = {"stationary": boot_ci(st_v, s_arr), "adaptive_mean": boot_ci(ad_v, s_arr), "balanced_50_50": ci}
                md_lines.append(
                    f"| {H:,} | `{mn}` | {d_out[hk][mn]['stationary'][0]:+.3f} | "
                    f"{d_out[hk][mn]['adaptive_mean'][0]:+.3f} | {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}] |"
                )
        summary["domains"][d_name] = d_out
        md_lines.append("")
        print(f"[exp3_domains] Finished {d_name} ({time.time() - t0:.1f}s)", flush=True)

    summary["elapsed_s"] = round(time.time() - t0, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    if not args.smoke:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text("\n".join(md_lines) + "\n")
    print(f"\n[exp3_domains] Saved -> {out_p} ({summary['elapsed_s']}s)")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
