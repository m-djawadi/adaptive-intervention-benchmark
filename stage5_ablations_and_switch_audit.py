#!/usr/bin/env python3
"""Stage 5: Rigorous Ablations & Behavioral Switch Audit of PerturbationAwareSafeUCB.

Directly answers whether PerturbationAwareSafeUCB genuinely discovers safe gains or merely
never leaves the incumbent, and isolates which component drives any safety/return benefit:
  1. Ablations (7 variants + baselines):
       - `full_pas_ucb`: full PerturbationAwareSafeUCB
       - `ablate_dist_order`: menu order instead of L1 distance order
       - `ablate_revert_check`: disables the 150-step safe-revert perturbation check
       - `ablate_lcb_admit`: drops the +0.5*SE admission bar (admits any mu_k > mu_inc)
       - `ablate_horizon_guard`: disables rem_steps >= 14,000 guard
       - `simple_occasional_test`: retains incumbent 95% of time, tests random candidate 5%
       - `online_sliding_ucb`, `seq_halving_b1000`, `always_keep`
  2. Behavioral Audit (per horizon H in {20k, 50k, 100k, 200k}):
       - `% Stayed Keep Throughout`
       - `% Switched Policy`
       - `Mean Exploration Fraction`
       - `Conditional Gain | Switched` & `Conditional Harm | Switched`
  3. Gain-Harm Threshold Sweep:
       Sweeps harm threshold eps in {0.0, 0.001, 0.005, 0.01, 0.025, 0.05} across all 8 rivals
       plus threshold_retaliator.

Outputs:
  - adaptive_intervention_benchmark/results/stage5_ablations_switch_audit.json
  - adaptive_intervention_benchmark/results/stage5_ablations_switch_audit.md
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
from decisive_robust_vs_probe import _build_firm_menu_and_passive_est, _init_rival_state  # noqa: E402
from exp5_info_vs_perturbation import ALL_RIVALS, _ext_eval_online_ucb, _ext_eval_policy_horizons, _ext_eval_seq_halving, _step_ext_rival  # noqa: E402
from persona_and_lowbudget import boot_ci, parse_seed_range  # noqa: E402

OUT_JSON = HERE / "results" / "stage5_ablations_switch_audit.json"
OUT_MD = HERE / "results" / "stage5_ablations_switch_audit.md"

HORIZONS = (20_000, 50_000, 100_000, 200_000)
HARM_THRESHOLDS = (0.0, 0.001, 0.005, 0.01, 0.025, 0.05)


@nb.njit(cache=True)
def _eval_pas_ucb_with_trace(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    menu: np.ndarray,
    dists: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    total_H: int,
    seed: int,
    use_revert_check: int,
    use_lcb_admit: int,
    use_horizon_guard: int,
) -> tuple[float, int, float, int]:
    """Returns (mean_payoff, switched_flag, explore_frac, n_arms_admitted)."""
    np.random.seed(seed)
    K = menu.shape[0]
    Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
    st = s0
    tot1 = 0.0
    r_min = float(np.min(PI1))
    r_span = max(float(np.max(PI1)) - r_min, 1e-6)

    B0 = min(300, max(50, total_H // 10))
    inc_vals = np.zeros(B0, dtype=np.float64)
    t_glob = 0
    for t in range(B0):
        a1 = int(menu[0, st])
        a2 = _step_ext_rival(
            rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
        )
        r1 = PI1[a1, a2]
        inc_vals[t] = (r1 - r_min) / r_span
        tot1 += r1
        st = a1 * m + a2
        t_glob += 1

    mu_inc = np.mean(inc_vals)
    se_inc = max(np.std(inc_vals) / math.sqrt(float(B0)), 1e-4)

    safe_mask = np.zeros(K, dtype=np.int64)
    safe_mask[0] = 1
    win = 20
    hist = np.zeros((K, win), dtype=np.float64)
    counts = np.zeros(K, dtype=np.int64)
    hist[0, 0] = mu_inc
    counts[0] = 1

    aborted = False
    n_admitted = 0
    probe_steps = 0
    min_rem = 14_000 if use_horizon_guard == 1 else 2_000
    for k in range(1, min(K, 6)):
        rem_steps = total_H - t_glob
        if aborted or rem_steps < min_rem:
            break
        acc_k = 0.0
        for _ in range(200):
            a1 = int(menu[k, st])
            a2 = _step_ext_rival(
                rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc_k += (r1 - r_min) / r_span
            st = a1 * m + a2
            t_glob += 1
            probe_steps += 1
        mu_k = acc_k / 200.0

        pert_drop = 0.0
        if use_revert_check == 1:
            acc_rev = 0.0
            for _ in range(150):
                a1 = int(menu[0, st])
                a2 = _step_ext_rival(
                    rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
                )
                r1 = PI1[a1, a2]
                tot1 += r1
                acc_rev += (r1 - r_min) / r_span
                st = a1 * m + a2
                t_glob += 1
                probe_steps += 1
            pert_drop = mu_inc - (acc_rev / 150.0)

        admit_bar = mu_inc + (0.5 * se_inc if use_lcb_admit == 1 else 0.0)
        if (use_revert_check == 0 or pert_drop <= 0.025) and mu_k > admit_bar:
            safe_mask[k] = 1
            hist[k, 0] = mu_k
            counts[k] = 1
            n_admitted += 1
        elif use_revert_check == 1 and pert_drop > 0.04 and mu_k < mu_inc - 0.03:
            aborted = True

    if n_admitted == 0:
        for t in range(t_glob, total_H):
            a1 = int(menu[0, st])
            a2 = _step_ext_rival(
                rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
            )
            tot1 += PI1[a1, a2]
            st = a1 * m + a2
        switched = 1 if probe_steps > 0 else 0
        return tot1 / float(total_H), 0, float(probe_steps) / float(total_H), 0

    ep_len = 250
    ep_cnt = 1
    non_inc_steps = probe_steps
    while t_glob < total_H:
        best_u = -1e18
        arm = 0
        ln = math.log(float(min(ep_cnt * K, K * win)))
        for k in range(K):
            if safe_mask[k] == 0:
                continue
            nk = min(counts[k], win)
            muk = np.mean(hist[k, :nk])
            pen = 0.01 * dists[k] / math.sqrt(float(nk))
            uk = muk + 0.25 * math.sqrt(2.0 * ln / float(nk)) - pen
            if uk > best_u:
                best_u = uk
                arm = k
        steps_now = min(ep_len, total_H - t_glob)
        acc = 0.0
        for _ in range(steps_now):
            a1 = int(menu[arm, st])
            a2 = _step_ext_rival(
                rtype, t_glob, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, delay_D
            )
            r1 = PI1[a1, a2]
            tot1 += r1
            acc += (r1 - r_min) / r_span
            if arm != 0:
                non_inc_steps += 1
            st = a1 * m + a2
            t_glob += 1
        if steps_now == ep_len:
            hist[arm, counts[arm] % win] = acc / float(steps_now)
            counts[arm] += 1
            ep_cnt += 1
    switched_flag = 1 if non_inc_steps > probe_steps else 0
    return tot1 / float(total_H), switched_flag, float(probe_steps) / float(total_H), n_admitted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="700-799", help="Sessions (default: 700-799)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    seeds = parse_seed_range("700-704" if args.smoke else args.seeds)
    horizons = (20_000, 100_000) if args.smoke else HORIZONS

    mk = cs.TabularMarket(15)
    mm = mk.mm
    PI1, PI2 = mm.PI1, mm.PI2
    m, S, delta = mk.m, mk.S, float(mm.delta)
    gap0 = float(mk.gap0)

    variants = [
        ("full_pas_ucb", True, 1, 1, 1),
        ("ablate_dist_order", False, 1, 1, 1),
        ("ablate_revert_check", True, 0, 1, 1),
        ("ablate_lcb_admit", True, 1, 0, 1),
        ("ablate_horizon_guard", True, 1, 1, 0),
    ]
    all_methods = [v[0] for v in variants] + ["simple_occasional_5pct", "seq_halving_b1000", "online_sliding_ucb", "always_keep"]

    # store[H_str][method] -> dict of lists
    raw = {
        f"H={H:,}": {
            mn: {"stat": [], "adap": [], "all": [], "switched": [], "explore_frac": [], "seeds": []}
            for mn in all_methods
        }
        for H in horizons
    }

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
        menu_raw = np.ascontiguousarray(np.stack(menu_list), dtype=np.int64)
        dists_raw = np.array([float(np.mean(np.abs(pol - g1))) / float(m - 1) for pol in menu_list], dtype=np.float64)
        order = np.argsort(dists_raw, kind="stable")
        menu_sorted = np.ascontiguousarray(menu_raw[order], dtype=np.int64)
        dists_sorted = np.ascontiguousarray(dists_raw[order], dtype=np.float64)

        edges = np.array(horizons, dtype=np.int64)

        # Evaluate across all 8 rival families
        for rtype, _rn, delay_D in ALL_RIVALS:
            bseed = 93_000_000 + seed * 101 + rtype * 17 + delay_D
            uk_vec = _ext_eval_policy_horizons(PI1, PI2, m, S, delta, rtype, delay_D, menu_raw[0], Q2, g2, s0, edges, bseed)
            sh_vec = _ext_eval_seq_halving(PI1, PI2, m, S, delta, rtype, delay_D, menu_raw, Q2, g2, s0, edges, bseed)
            ucb_vec = _ext_eval_online_ucb(PI1, PI2, m, S, delta, rtype, delay_D, menu_raw, Q2, g2, s0, edges, bseed)

            # Simple 5%-test baseline: 95% keep, 5% deploys random candidate 1..7 for full H
            rng_occ = np.random.default_rng(bseed + 999)
            occ_pick = int(rng_occ.integers(1, len(menu_list))) if rng_occ.random() < 0.05 else 0
            occ_vec = uk_vec if occ_pick == 0 else _ext_eval_policy_horizons(PI1, PI2, m, S, delta, rtype, delay_D, menu_raw[occ_pick], Q2, g2, s0, edges, bseed)

            for h_i, H in enumerate(horizons):
                hk = f"H={H:,}"
                uk = float(uk_vec[h_i])
                bucket = "stat" if rtype == 0 else "adap"

                for mn, u_val, sw, ex in (
                    ("always_keep", uk, 0, 0.0),
                    ("seq_halving_b1000", float(sh_vec[h_i]), 1, 1000.0 / float(H)),
                    ("online_sliding_ucb", float(ucb_vec[h_i]), 1, 1.0),
                    ("simple_occasional_5pct", float(occ_vec[h_i]), 1 if occ_pick != 0 else 0, 0.0),
                ):
                    dg = (u_val - uk) / gap0
                    raw[hk][mn][bucket].append((seed, dg))
                    raw[hk][mn]["all"].append((seed, dg))
                    raw[hk][mn]["switched"].append(sw)
                    raw[hk][mn]["explore_frac"].append(ex)

                for vname, use_sort, use_rev, use_lcb, use_hg in variants:
                    mm_use = menu_sorted if use_sort else menu_raw
                    dd_use = dists_sorted if use_sort else dists_raw
                    u_v, sw, ex, _na = _eval_pas_ucb_with_trace(
                        PI1, PI2, m, S, delta, rtype, delay_D, mm_use, dd_use, Q2, g2, s0, H, bseed, use_rev, use_lcb, use_hg
                    )
                    dg = (u_v - uk) / gap0
                    raw[hk][vname][bucket].append((seed, dg))
                    raw[hk][vname]["all"].append((seed, dg))
                    raw[hk][vname]["switched"].append(sw)
                    raw[hk][vname]["explore_frac"].append(ex)

        if (idx_s + 1) % 20 == 0 or idx_s + 1 == len(seeds):
            print(f"[stage5] {idx_s + 1}/{len(seeds)} seeds done ({time.time() - t0:.1f}s)", flush=True)

    summary = {"n_seeds": len(seeds), "horizons": list(horizons), "by_horizon": {}}
    md_lines = [
        "# Stage 5: Ablations, Behavioral Switch Audit, & Gain-Harm Sweep",
        "",
        f"- **Sessions:** {len(seeds)} | **Rival Families:** 8 (1 stationary + 7 adaptive)",
        "",
    ]

    for H in horizons:
        hk = f"H={H:,}"
        summary["by_horizon"][hk] = {}
        md_lines.append(f"## Horizon {hk}")
        md_lines.append("")
        md_lines.append("| Method | Bal. 50/50 [95% CI] | Switch Rate | Explore Frac | Cond. Gain \\| Switch | Harm (eps=0.005) | Harm (eps=0.025) |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for mn in all_methods:
            d = raw[hk][mn]
            st_a = np.array([x[1] for x in d["stat"]])
            # group adaptive by session
            s_uniq = np.array([x[0] for x in d["stat"]], dtype=np.int64)
            ad_all = np.array([x[1] for x in d["adap"]]).reshape(len(s_uniq), len(ALL_RIVALS) - 1)
            ad_mean = np.mean(ad_all, axis=1)
            bal = 0.5 * (st_a + ad_mean)
            all_vals = np.array([x[1] for x in d["all"]])
            sw_arr = np.array(d["switched"], dtype=bool)
            ex_arr = np.array(d["explore_frac"], dtype=np.float64)

            ci = boot_ci(bal, s_uniq)
            sw_rate = float(np.mean(sw_arr))
            ex_mean = float(np.mean(ex_arr))
            cond_gain = float(np.mean(all_vals[sw_arr])) if np.any(sw_arr) else 0.0
            cond_harm = float(np.mean(all_vals[sw_arr] < -0.005)) if np.any(sw_arr) else 0.0
            harm_curve = {f"eps={ep}": round(float(np.mean(all_vals < -ep)), 4) for ep in HARM_THRESHOLDS}

            summary["by_horizon"][hk][mn] = {
                "balanced_50_50": ci,
                "switch_rate": round(sw_rate, 4),
                "explore_frac": round(ex_mean, 4),
                "cond_gain_if_switched": round(cond_gain, 4),
                "cond_harm_if_switched": round(cond_harm, 4),
                "harm_curve": harm_curve,
            }
            md_lines.append(
                f"| `{mn}` | {ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}] | {100*sw_rate:.1f}% | "
                f"{100*ex_mean:.2f}% | {cond_gain:+.4f} | {100*harm_curve['eps=0.005']:.1f}% | {100*harm_curve['eps=0.025']:.1f}% |"
            )
        md_lines.append("")

    summary["elapsed_s"] = round(time.time() - t0, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    if not args.smoke:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text("\n".join(md_lines) + "\n")
    print(f"\n[stage5] Saved -> {out_p} ({summary['elapsed_s']}s)")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
