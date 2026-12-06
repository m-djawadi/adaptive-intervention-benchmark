#!/usr/bin/env python3
"""Experiment 4: Contested 3x3 Spatial Gridworld Benchmark with Independent Adaptive Rivals.

Completes the 3-domain suite (Bertrand Pricing, Cournot Quantities, Contested Spatial Gridworld)
under strict zero-leakage black-box access (zero g2, zero rival payoffs).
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

from persona_and_lowbudget import boot_ci  # noqa: E402

OUT_JSON = HERE / "results" / "exp4_gridworld_benchmark.json"
OUT_MD = HERE / "results" / "exp4_gridworld_benchmark.md"

HORIZONS = (5_000, 20_000, 50_000)


def _build_gridworld_payoffs():
    """Contested 3x3 spatial coordination gridworld (m=5 actions, S=81 states)."""
    m, S = 5, 81
    PI1 = np.zeros((S, m, m), dtype=np.float64)
    PI2 = np.zeros((S, m, m), dtype=np.float64)
    for st in range(S):
        c1, c2 = divmod(st, 9)
        for a1 in range(m):
            for a2 in range(m):
                nxt = _next_grid_state(st, a1, a2)
                nc1, nc2 = divmod(nxt, 9)
                r1 = -0.04 + (1.0 if nc1 == 6 else 0.0) - (0.5 if nc1 == nc2 else 0.0)
                r2 = -0.04 + (1.0 if nc2 == 8 else 0.0) - (0.5 if nc1 == nc2 else 0.0)
                PI1[st, a1, a2] = r1
                PI2[st, a1, a2] = r2
    return PI1, PI2


def _train_grid_q(PI1: np.ndarray, PI2: np.ndarray, m: int, S: int, seed: int, steps: int = 80_000):
    rng = np.random.default_rng(seed)
    Q1 = np.zeros((S, m), dtype=np.float64)
    Q2 = np.zeros((S, m), dtype=np.float64)
    st = 0
    delta = 0.95
    alpha = 0.15
    for t in range(steps):
        eps = float(np.exp(-4e-5 * t)) if t < 50_000 else 0.0
        a1 = int(rng.integers(m)) if rng.random() < eps else int(np.argmax(Q1[st]))
        a2 = int(rng.integers(m)) if rng.random() < eps else int(np.argmax(Q2[st]))
        r1 = float(PI1[st, a1, a2])
        r2 = float(PI2[st, a1, a2])
        nxt = int(_next_grid_state(st, a1, a2))
        Q1[st, a1] += alpha * (r1 + delta * np.max(Q1[nxt]) - Q1[st, a1])
        Q2[st, a2] += alpha * (r2 + delta * np.max(Q2[nxt]) - Q2[st, a2])
        st = nxt
    return Q1, Q2, np.argmax(Q1, axis=1).astype(np.int64), np.argmax(Q2, axis=1).astype(np.int64)


def _next_grid_state(st: int, a1: int, a2: int) -> int:
    c1, c2 = divmod(st, 9)
    def mv(c: int, a: int) -> int:
        r, col = divmod(c, 3)
        if a == 1: r = max(0, r - 1)
        elif a == 2: r = min(2, r + 1)
        elif a == 3: col = max(0, col - 1)
        elif a == 4: col = min(2, col + 1)
        return r * 3 + col
    return mv(c1, a1) * 9 + mv(c2, a2)


def _roll_grid(
    PI1: np.ndarray,
    PI2: np.ndarray,
    menu: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    method: str,
    rtype: str,
    edges: tuple[int, ...],
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m, S = 5, 81
    delta = 0.95
    Q2 = Q2_init.copy()
    logits = np.zeros((S, m), dtype=np.float64)
    for s in range(S):
        logits[s, int(g2_ref[s])] = 3.0
    baseline = np.zeros(S, dtype=np.float64)
    opp_c = np.ones((S, m), dtype=np.float64)

    K = menu.shape[0]
    ep_len = 250
    win = 20
    hist = np.zeros((K, win), dtype=np.float64)
    counts = np.zeros(K, dtype=np.int64)
    r_min, r_span = float(np.min(PI1)), max(float(np.max(PI1) - np.min(PI1)), 1e-6)
    cur_arm = 0
    cur_acc = 0.0
    ep = 0

    # Seq halving state (B=1000: 200 inc + 800 arms)
    inc_acc = 0.0
    arm_accs = np.zeros(K, dtype=np.float64)
    sh_best = 0

    st = 0
    tot1 = 0.0
    out = []
    max_H = edges[-1]
    e_set = set(edges)

    for t in range(max_H):
        if method == "always_keep":
            arm = 0
        elif method == "random_pick":
            if t == 0:
                cur_arm = int(rng.integers(0, K))
            arm = cur_arm
        elif method == "seq_halving_b1000":
            if t < 200:
                arm = 0
            elif t < 1000:
                arm = (t - 200) % K
            else:
                if t == 1000:
                    inc_m = inc_acc / 200.0
                    best_k = int(np.argmax(arm_accs / (800.0 / K)))
                    sh_best = best_k if (arm_accs[best_k] / (800.0 / K) > inc_m + 0.01) else 0
                arm = sh_best
        else:  # online_sliding_ucb
            if t % ep_len == 0:
                if ep < K:
                    cur_arm = ep
                else:
                    log_n = float(np.log(min(ep, K * win)))
                    ucbs = [
                        float(np.mean(hist[k, : min(int(counts[k]), win)]))
                        + 0.35 * float(np.sqrt(2.0 * log_n / min(int(counts[k]), win)))
                        for k in range(K)
                    ]
                    cur_arm = int(np.argmax(ucbs))
                cur_acc = 0.0
            arm = cur_arm

        a1 = int(menu[arm, st])
        if rtype == "stationary":
            a2 = int(rng.integers(m)) if rng.random() < 0.05 else int(g2_ref[st])
        elif rtype == "fictitious_play":
            if t < 50:
                a2 = int(g2_ref[st])
            else:
                p_opp = opp_c[st] / np.sum(opp_c[st])
                ev = np.array([np.dot(p_opp, PI2[st, :, j]) for j in range(m)])
                pr = np.exp((ev - np.max(ev)) / 0.05)
                a2 = int(rng.choice(m, p=pr / np.sum(pr)))
            opp_c[st, a1] = 0.99 * opp_c[st, a1] + 1.0
        elif rtype == "reinforce_pg":
            pr = np.exp(logits[st] - np.max(logits[st]))
            pr = 0.98 * (pr / np.sum(pr)) + 0.02 / m
            a2 = int(rng.choice(m, p=pr))
            adv = float(PI2[st, a1, a2]) - baseline[st]
            baseline[st] += 0.05 * adv
            for j in range(m):
                logits[st, j] += 0.08 * adv * ((1.0 if j == a2 else 0.0) - pr[j])
        else:  # delayed_q_d2000
            if t < 2000:
                a2 = int(rng.integers(m)) if rng.random() < 0.05 else int(g2_ref[st])
            else:
                a2 = int(rng.integers(m)) if rng.random() < 0.05 else int(np.argmax(Q2[st]))
                nxt_q = _next_grid_state(st, a1, a2)
                Q2[st, a2] += 0.15 * (float(PI2[st, a1, a2]) + delta * np.max(Q2[nxt_q]) - Q2[st, a2])

        r1 = float(PI1[st, a1, a2])
        tot1 += r1
        if method == "seq_halving_b1000":
            if t < 200:
                inc_acc += r1
            elif t < 1000:
                arm_accs[arm] += r1
        elif method == "online_sliding_ucb":
            cur_acc += (r1 - r_min) / r_span
            if (t + 1) % ep_len == 0:
                hist[cur_arm, int(counts[cur_arm] % win)] = cur_acc / float(ep_len)
                counts[cur_arm] += 1
                ep += 1

        st = _next_grid_state(st, a1, a2)
        if (t + 1) in e_set:
            out.append(tot1 / float(t + 1))
    return np.array(out, dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", type=int, default=40, help="Independent gridworld roots (default: 40)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    n_roots = 4 if args.smoke else int(args.roots)
    horizons = (5_000, 20_000) if args.smoke else HORIZONS
    PI1, PI2 = _build_gridworld_payoffs()
    m, S = 5, 81
    scale = 0.5  # payoff normalization scale in gridworld

    methods = ["always_keep", "random_pick", "seq_halving_b1000", "online_sliding_ucb"]
    rivals = ["stationary", "fictitious_play", "reinforce_pg", "delayed_q_d2000"]
    raw = {mn: {rn: [[] for _ in horizons] for rn in rivals} for mn in methods}

    for r_i in range(n_roots):
        seed = 800 + r_i
        Q1, Q2, g1, g2 = _train_grid_q(PI1, PI2, m, S, seed, steps=20_000 if args.smoke else 80_000)
        rng = np.random.default_rng(seed + 19)
        menu = np.stack(
            [
                g1,
                np.full(S, 1, np.int64),
                np.full(S, 2, np.int64),
                np.full(S, 3, np.int64),
                np.full(S, 4, np.int64),
                np.argmax(Q1 + rng.normal(0.0, 0.05, Q1.shape), axis=1).astype(np.int64),
            ],
            axis=0,
        )
        for rt_i, rn in enumerate(rivals):
            bseed = 98_000_000 + seed * 71 + rt_i * 13
            uk = _roll_grid(PI1, PI2, menu, Q2, g2, "always_keep", rn, horizons, bseed)
            for mn in methods:
                um = uk if mn == "always_keep" else _roll_grid(PI1, PI2, menu, Q2, g2, mn, rn, horizons, bseed)
                dv = (um - uk) / scale
                for hi in range(len(horizons)):
                    raw[mn][rn][hi].append((seed, float(dv[hi])))

    summary = {"n_roots": n_roots, "horizons": list(horizons), "by_horizon": {}}
    md_lines = [
        "# Experiment 4: Contested 3x3 Spatial Gridworld",
        "",
        f"- **Roots:** {n_roots} | **Opponents:** stationary, Fictitious Play, REINFORCE, Delayed-Q",
        "",
        "| Horizon | Method | Stationary | Adaptive mean | Balanced 50/50 [95% CI] |",
        "|---:|---|---:|---:|---:|",
    ]
    for hi, H in enumerate(horizons):
        hk = f"H={H:,}"
        summary["by_horizon"][hk] = {}
        for mn in methods:
            s_arr = np.array([x[0] for x in raw[mn]["stationary"][hi]], dtype=np.int64)
            st_v = np.array([x[1] for x in raw[mn]["stationary"][hi]], dtype=np.float64)
            ad_v = np.mean(np.stack([np.array([x[1] for x in raw[mn][rn][hi]]) for rn in rivals[1:]], axis=0), axis=0)
            bal = 0.5 * (st_v + ad_v)
            ci = boot_ci(bal, s_arr)
            summary["by_horizon"][hk][mn] = {"stationary": boot_ci(st_v, s_arr), "adaptive_mean": boot_ci(ad_v, s_arr), "balanced_50_50": ci}
            md_lines.append(
                f"| {H:,} | `{mn}` | {summary['by_horizon'][hk][mn]['stationary'][0]:+.3f} | "
                f"{summary['by_horizon'][hk][mn]['adaptive_mean'][0]:+.3f} | {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}] |"
            )

    summary["elapsed_s"] = round(time.time() - t0, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    if not args.smoke:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text("\n".join(md_lines) + "\n")
    print(f"[exp4_gridworld] Saved -> {out_p} ({summary['elapsed_s']}s)")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
