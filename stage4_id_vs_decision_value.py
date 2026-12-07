#!/usr/bin/env python3
"""Stage 4: Separating Opponent Identification from Baseline-Relative Decision Value.

Tests whether the probe that best classifies stationary vs. adaptive rivals also leads to the
best end-to-end decision relative to a matched `always_keep` trajectory!

Compares ALL 8 candidate probes in M_firm AND three distinct probe-selection objectives
(evaluated across held-out sessions, B in {250, 1000}, H = 200,000, strictly black-box features):
  - Method A (`max_identification`): picks the probe pi maximizing held-out opponent
    classification accuracy (stationary vs. adaptive).
  - Method B (`max_probe_reward`): picks the probe pi maximizing immediate reward during [0, B).
  - Method C (`max_net_decision_value`): picks the probe pi maximizing expected matched end-to-end
    payoff Delta_keep(pi) accounting for probe cost, post-probe action selection, AND matched
    post-revert fallback loss!

Evaluates across two rival mixtures:
  1. Stationary vs. Memory-Retaining Q-Rivals (`q_continuing`, `q_restart01`, `delayed_q_d500`)
  2. Stationary vs. Diverse Non-Q Rivals (`fictitious_play`, `logit_qre_inertia`, `wolf_phc`, `reinforce_pg`)

Outputs:
  - adaptive_intervention_benchmark/results/stage4_id_vs_decision_value.json
  - adaptive_intervention_benchmark/results/stage4_id_vs_decision_value.md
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
from decisive_robust_vs_probe import _build_firm_menu_and_passive_est  # noqa: E402
from exp5_info_vs_perturbation import ARM_NAMES, _ext_roll_init, _ext_roll_state  # noqa: E402
from gate1_verify_foundations import _bb_observable_features, tv_lcb95_split  # noqa: E402
from persona_and_lowbudget import boot_ci, parse_seed_range  # noqa: E402

OUT_JSON = HERE / "results" / "stage4_id_vs_decision_value.json"
OUT_MD = HERE / "results" / "stage4_id_vs_decision_value.md"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="700-749", help="Held-out sessions (default: 700-749)")
    ap.add_argument("--mc-traj", type=int, default=60, help="MC trajectories per regime for TV/ID classification")
    ap.add_argument("--horizon", type=int, default=200_000, help="Horizon H (default: 200000)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    seeds = parse_seed_range("700-703" if args.smoke else args.seeds)
    n_mc = 30 if args.smoke else int(args.mc_traj)
    H = 20_000 if args.smoke else int(args.horizon)
    budgets = (1_000,) if args.smoke else (250, 1_000)

    mk = cs.TabularMarket(15)
    mm = mk.mm
    PI1, PI2 = mm.PI1, mm.PI2
    m, S, delta = mk.m, mk.S, float(mm.delta)
    gap0 = float(mk.gap0)

    q_group = ((6, "q_continuing", 0), (7, "q_restart01", 0), (5, "delayed_q_d500", 500))
    non_q_group = ((1, "fictitious_play", 0), (2, "logit_qre_inertia", 0), (3, "wolf_phc", 0), (4, "reinforce_pg", 0))
    idx_map = (0, 7, 1, 5, 4, 3, 2, 6)  # align with ARM_NAMES

    results = {"n_seeds": len(seeds), "horizon": H, "by_budget": {}}
    md_lines = [
        "# Stage 4: Opponent Identification vs. Baseline-Relative Decision Value",
        "",
        f"- **Sessions:** {len(seeds)} | **Horizon:** {H:,} | **Strictly Black-Box Features:** Yes (zero g2)",
        "",
    ]

    for B in budgets:
        rem = H - B
        # per_probe[group][arm_name] -> lists of (seed, tv_lcb95, cl_acc, probe_ret, rev_loss, e2e_net_gain)
        per_probe = {
            gn: {an: {"acc": [], "tv_lcb": [], "probe_ret": [], "rev_loss": [], "net_gain": []} for an in ARM_NAMES}
            for gn in ("q_rivals", "non_q_rivals")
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
            menu_aligned = [np.ascontiguousarray(menu_list[idx_map[p]], dtype=np.int64) for p in range(len(ARM_NAMES))]

            # Matched always_keep baseline under stationary and adaptive rivals
            uk_b0, Qk0, prk0, pak0, ock0, lgk0, bsk0, stk0 = _ext_roll_init(PI1, PI2, m, S, delta, 0, 0, g1, Q2, g2, s0, B, 21_000_000 + seed)
            uk_r0 = _ext_roll_state(PI1, PI2, m, S, delta, 0, 0, g1, Qk0, prk0, pak0, ock0, lgk0, bsk0, g2, stk0, rem, 22_000_000 + seed, B)
            uk_full0 = (B * uk_b0 + rem * uk_r0) / float(H)

            uk_full_ad, uk_r_ad = {}, {}
            for rt, _, dl in q_group + non_q_group:
                ub, Qk, prk, pak, ock, lgk, bsk, stk = _ext_roll_init(PI1, PI2, m, S, delta, rt, dl, g1, Q2, g2, s0, B, 23_000_000 + seed + rt * 13 + dl)
                ur = _ext_roll_state(PI1, PI2, m, S, delta, rt, dl, g1, Qk, prk, pak, ock, lgk, bsk, g2, stk, rem, 24_000_000 + seed + rt * 13 + dl, B)
                uk_r_ad[rt] = ur
                uk_full_ad[rt] = (B * ub + rem * ur) / float(H)

            for pos, an in enumerate(ARM_NAMES):
                pol = menu_aligned[pos]
                X0 = np.zeros((n_mc, 6), dtype=np.float64)
                for mc in range(n_mc):
                    X0[mc] = _bb_observable_features(PI1, PI2, m, S, delta, 0, 0, pol, Q2, g2, s0, B, 25_000_000 + seed * 500 + pos * 70 + mc)

                up0, Qp0, prp0, pap0, ocp0, lgp0, bsp0, stp0 = _ext_roll_init(PI1, PI2, m, S, delta, 0, 0, pol, Q2, g2, s0, B, 26_000_000 + seed * 31 + pos)
                cont0 = np.array([
                    _ext_roll_state(PI1, PI2, m, S, delta, 0, 0, p_cand, Qp0, prp0, pap0, ocp0, lgp0, bsp0, g2, stp0, rem, 27_000_000 + seed * 31 + c_i, B)
                    for c_i, p_cand in enumerate(menu_aligned)
                ])
                best_k_stat = int(np.argmax(cont0))

                for gn, grp in (("q_rivals", q_group), ("non_q_rivals", non_q_group)):
                    accs, lcb95s, pr_ads, rlosses, gains_5050 = [], [], [], [], []
                    for rt, _, dl in grp:
                        X1 = np.zeros((n_mc, 6), dtype=np.float64)
                        for mc in range(n_mc):
                            X1[mc] = _bb_observable_features(
                                PI1, PI2, m, S, delta, rt, dl, pol, Q2, g2, s0, B, 28_000_000 + seed * 500 + pos * 70 + rt * 19 + dl + mc
                            )
                        lcb95, _, p1, p0 = tv_lcb95_split(X0, X1)
                        acc = 0.5 * (p1 + (1.0 - p0))
                        up1, Qp1, prp1, pap1, ocp1, lgp1, bsp1, stp1 = _ext_roll_init(
                            PI1, PI2, m, S, delta, rt, dl, pol, Q2, g2, s0, B, 29_000_000 + seed * 31 + pos + rt * 7 + dl
                        )
                        cont1 = np.array([
                            _ext_roll_state(PI1, PI2, m, S, delta, rt, dl, p_cand, Qp1, prp1, pap1, ocp1, lgp1, bsp1, g2, stp1, rem, 30_000_000 + seed * 31 + c_i + rt * 7, B)
                            for c_i, p_cand in enumerate(menu_aligned)
                        ])
                        best_k_ad = int(np.argmax(cont1))

                        # Post-revert loss relative to matched keep trajectory (cont_keep = index 0)
                        rloss_stat = max(0.0, (uk_r0 - cont0[0]) / gap0)
                        rloss_ad = max(0.0, (uk_r_ad[rt] - cont1[0]) / gap0)

                        # End-to-end gain using the held-out classifier routing (TPR=p1, FPR=p0)
                        e2e_0 = (B * up0 + rem * ((1.0 - p0) * cont0[best_k_stat] + p0 * cont0[best_k_ad])) / float(H)
                        e2e_1 = (B * up1 + rem * (p1 * cont1[best_k_ad] + (1.0 - p1) * cont1[best_k_stat])) / float(H)
                        net50 = 0.5 * ((e2e_0 - uk_full0) / gap0 + (e2e_1 - uk_full_ad[rt]) / gap0)

                        accs.append(acc)
                        lcb95s.append(lcb95)
                        pr_ads.append((up1 - uk_full_ad[rt]) / gap0)
                        rlosses.append(0.5 * (rloss_stat + rloss_ad))
                        gains_5050.append(net50)

                    per_probe[gn][an]["acc"].append((seed, float(np.mean(accs))))
                    per_probe[gn][an]["tv_lcb"].append((seed, float(np.mean(lcb95s))))
                    per_probe[gn][an]["probe_ret"].append((seed, 0.5 * ((up0 - uk_full0) / gap0 + float(np.mean(pr_ads)))))
                    per_probe[gn][an]["rev_loss"].append((seed, float(np.mean(rlosses))))
                    per_probe[gn][an]["net_gain"].append((seed, float(np.mean(gains_5050))))

            if (idx_s + 1) % 10 == 0 or idx_s + 1 == len(seeds):
                print(f"[stage4 B={B}] {idx_s + 1}/{len(seeds)} seeds done ({time.time() - t0:.1f}s)", flush=True)

        # Summarize probe objectives A (max_id), B (max_probe_reward), C (max_net_value) via cross-fitted / LOO pick
        b_out = {"by_probe": {}, "by_objective": {}}
        for gn in ("q_rivals", "non_q_rivals"):
            b_out["by_probe"][gn] = {}
            md_lines.append(f"## B = {B:,} | Group: {gn}")
            md_lines.append("")
            md_lines.append("| Probe pi | Held-out Acc | TV_LCB95 | Probe Return | Matched Revert Loss | Net E2E Gain vs Keep [95% CI] |")
            md_lines.append("|---|---:|---:|---:|---:|---:|")
            n_used = len(per_probe[gn]["keep (g1)"]["acc"])
            for an in ARM_NAMES:
                d = per_probe[gn][an]
                s_a = np.array([x[0] for x in d["acc"]], dtype=np.int64)
                b_out["by_probe"][gn][an] = {
                    "acc": boot_ci(np.array([x[1] for x in d["acc"]]), s_a),
                    "tv_lcb95": boot_ci(np.array([x[1] for x in d["tv_lcb"]]), s_a),
                    "probe_ret": boot_ci(np.array([x[1] for x in d["probe_ret"]]), s_a),
                    "rev_loss": boot_ci(np.array([x[1] for x in d["rev_loss"]]), s_a),
                    "net_gain": boot_ci(np.array([x[1] for x in d["net_gain"]]), s_a),
                }
                row = b_out["by_probe"][gn][an]
                ng = row["net_gain"]
                md_lines.append(
                    f"| `{an}` | {100*row['acc'][0]:.1f}% | {row['tv_lcb95'][0]:.3f} | {row['probe_ret'][0]:+.3f} | "
                    f"{row['rev_loss'][0]:.3f} | {ng[0]:+.4f} [{ng[1]:+.4f}, {ng[2]:+.4f}] |"
                )

            # LOO comparison of Objectives A, B, C
            obj_gains = {"max_identification": [], "max_probe_reward": [], "max_net_decision_value": []}
            obj_rloss = {"max_identification": [], "max_probe_reward": [], "max_net_decision_value": []}
            obj_picks = {"max_identification": {}, "max_probe_reward": {}, "max_net_decision_value": {}}
            for i_s in range(n_used):
                seed_i = per_probe[gn]["keep (g1)"]["acc"][i_s][0]
                other = [j for j in range(n_used) if j != i_s]
                pick_a = max(ARM_NAMES, key=lambda an: np.mean([per_probe[gn][an]["acc"][j][1] for j in other]))
                pick_b = max(ARM_NAMES, key=lambda an: np.mean([per_probe[gn][an]["probe_ret"][j][1] for j in other]))
                pick_c = max(ARM_NAMES, key=lambda an: np.mean([per_probe[gn][an]["net_gain"][j][1] for j in other]))
                for ok, pk in (("max_identification", pick_a), ("max_probe_reward", pick_b), ("max_net_decision_value", pick_c)):
                    obj_gains[ok].append((seed_i, per_probe[gn][pk]["net_gain"][i_s][1]))
                    obj_rloss[ok].append((seed_i, per_probe[gn][pk]["rev_loss"][i_s][1]))
                    obj_picks[ok][pk] = obj_picks[ok].get(pk, 0) + 1

            s_a = np.array([x[0] for x in obj_gains["max_identification"]], dtype=np.int64)
            b_out["by_objective"][gn] = {
                ok: {
                    "net_gain": boot_ci(np.array([x[1] for x in obj_gains[ok]]), s_a),
                    "rev_loss": boot_ci(np.array([x[1] for x in obj_rloss[ok]]), s_a),
                    "picks": obj_picks[ok],
                }
                for ok in obj_gains
            }
            md_lines.append("")
            md_lines.append(f"**LOO Objective Comparison ({gn}):**")
            for ok, od in b_out["by_objective"][gn].items():
                ci = od["net_gain"]
                md_lines.append(f"- `{ok}`: Net Gain `{ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}]`, Matched Revert Loss `{od['rev_loss'][0]:.3f}`, Picks `{od['picks']}`")
            md_lines.append("")

        results["by_budget"][str(B)] = b_out

    results["elapsed_s"] = round(time.time() - t0, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    if not args.smoke:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text("\n".join(md_lines) + "\n")
    print(f"\n[stage4] Saved -> {out_p} ({results['elapsed_s']}s)")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
