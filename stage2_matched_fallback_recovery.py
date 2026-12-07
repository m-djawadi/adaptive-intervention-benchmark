#!/usr/bin/env python3
"""Stage 2: Matched Counterfactual Fallback-Damage & Recovery Sweep.

Tests cleanly across paired counterfactual worlds starting from identical pre-probe z_0:
  - Arm A: `always_keep` (plays g1 for all H = B + T_rev periods)
  - Arm B: `probe pi` for B steps, then revert to `g1` for T_rev in {100, 1k, 10k, 100k, 500k}
  - Arm E: `deploy pi` continuously for B + T_rev steps (reference)

Measures exact decomposition:
  Total Revert Loss(B, T_rev) = (B / H) * Probe_Window_Loss + (T_rev / H) * Post_Revert_Loss,
across:
  - 9 probe types: const_low, const_high, undercut-1, undercut-2, match, own_myopic,
                   random_action, single_state_s0_dev, periodic_10pct_dev
  - 7 probe durations: B in {10, 50, 100, 300, 1000, 3000, 10000}
  - 6 opponent types: stationary_eps005, q_continuing, q_restart01, fictitious_play,
                      logit_qre_inertia, threshold_retaliator (grim-like trigger)

Outputs:
  - adaptive_intervention_benchmark/results/stage2_matched_fallback.json
  - adaptive_intervention_benchmark/results/stage2_matched_fallback.md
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
from decisive_robust_vs_probe import _argmax_1d, _build_firm_menu_and_passive_est, _init_rival_state  # noqa: E402
from exp5_info_vs_perturbation import _step_ext_rival  # noqa: E402
from persona_and_lowbudget import boot_ci, parse_seed_range  # noqa: E402

OUT_JSON = HERE / "results" / "stage2_matched_fallback.json"
OUT_MD = HERE / "results" / "stage2_matched_fallback.md"

PROBES = (
    "const_low",
    "const_high",
    "undercut-1",
    "undercut-2",
    "match",
    "own_myopic",
    "random_action",
    "single_state_s0",
    "periodic_10pct",
)
DURATIONS = (10, 50, 100, 300, 1_000, 3_000, 10_000)
T_REVERTS = (100, 1_000, 10_000, 100_000, 500_000)
# rtype 8 = threshold_retaliator (switches to Nash/undercut punishment for 500 steps if undercut >= 3 times)
RIVALS = (
    (0, "stationary_eps005"),
    (6, "q_continuing"),
    (7, "q_restart01"),
    (1, "fictitious_play"),
    (2, "logit_qre_inertia"),
    (8, "threshold_retaliator"),
)


@nb.njit(cache=True)
def _step_stage2_rival(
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
    retal_state: np.ndarray,
    a1_keep_ref: int,
) -> int:
    if rtype == 8:
        # Finite-memory threshold retaliator: triggers punishment if focal firm undercuts keep reference >= 3 times
        if retal_state[1] > 0:
            retal_state[1] -= 1
            a2 = max(0, int(g2_ref[st]) - 3)
        else:
            if a1 < a1_keep_ref:
                retal_state[0] += 1
            else:
                retal_state[0] = max(0, retal_state[0] - 1)
            if retal_state[0] >= 3:
                retal_state[1] = 2000  # long persistent punishment regime
                retal_state[0] = 0
                a2 = max(0, int(g2_ref[st]) - 3)
            else:
                a2 = np.random.randint(0, m) if np.random.random() < 0.05 else int(g2_ref[st])
        return a2
    return _step_ext_rival(
        rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, 0
    )


@nb.njit(cache=True)
def _roll_matched_counterfactual(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    g1: np.ndarray,
    probe_pol: np.ndarray,
    probe_mode: int,  # 0=fixed probe_pol, 1=random_action, 2=periodic_10pct (probe_pol when u<0.1 else g1)
    B: int,
    t_rev_edges: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs matched world from (Q2_init, s0):
      - [0, B): plays probe (or keep if mode==-1)
      - [B, B + t_rev_edges[-1]): plays g1 (revert), or probe (deploy)
    Returns (keep_cum_at_B_and_edges, revert_cum_at_B_and_edges, deploy_cum_at_B_and_edges)
    as average payoffs on each segment: idx 0 = [0, B), idx 1..n_e = post-[B, B+T_rev).
    """
    n_e = t_rev_edges.shape[0]
    max_rev = int(t_rev_edges[n_e - 1])
    out = np.zeros((3, 1 + n_e), dtype=np.float64)  # 0=keep, 1=revert, 2=deploy

    for arm_id in range(3):
        np.random.seed(seed)  # Paired CRN across keep vs probe arms
        Q, pi_r, pi_avg, opp_counts, logits, baseline = _init_rival_state(Q2_init, g2_ref, m, S, rtype)
        retal = np.zeros(2, dtype=np.int64)
        st = s0
        tot_b = 0.0
        for t in range(B):
            if arm_id == 0:
                a1 = int(g1[st])
            else:
                if probe_mode == 1:
                    a1 = np.random.randint(0, m)
                elif probe_mode == 2:
                    a1 = int(probe_pol[st]) if np.random.random() < 0.10 else int(g1[st])
                else:
                    a1 = int(probe_pol[st])
            a2 = _step_stage2_rival(
                rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal, int(g1[st])
            )
            tot_b += PI1[a1, a2]
            st = a1 * m + a2
        out[arm_id, 0] = tot_b / float(max(B, 1))

        tot_rev = 0.0
        e_idx = 0
        for dt in range(max_rev):
            t = B + dt
            if arm_id == 0 or arm_id == 1:
                a1 = int(g1[st])
            else:
                if probe_mode == 1:
                    a1 = np.random.randint(0, m)
                elif probe_mode == 2:
                    a1 = int(probe_pol[st]) if np.random.random() < 0.10 else int(g1[st])
                else:
                    a1 = int(probe_pol[st])
            a2 = _step_stage2_rival(
                rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline, retal, int(g1[st])
            )
            tot_rev += PI1[a1, a2]
            st = a1 * m + a2
            if dt + 1 == int(t_rev_edges[e_idx]):
                out[arm_id, 1 + e_idx] = tot_rev / float(dt + 1)
                e_idx += 1
    return out[0], out[1], out[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="700-749", help="Converged sessions (default: 700-749)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    seeds = parse_seed_range("700-703" if args.smoke else args.seeds)
    durations = (50, 300, 1_000) if args.smoke else DURATIONS
    t_revs = (100, 1_000, 10_000, 50_000) if args.smoke else T_REVERTS
    rev_edges = np.array(t_revs, dtype=np.int64)

    mk = cs.TabularMarket(15)
    mm = mk.mm
    PI1, PI2 = mm.PI1, mm.PI2
    m, S, delta = mk.m, mk.S, float(mm.delta)
    gap0 = float(mk.gap0)

    # Storage: results[rname][probe_name][str(B)] -> lists
    store = {
        rn: {
            pn: {
                str(B): {"probe_loss": [], "post_loss": {str(tr): [] for tr in t_revs}, "total_loss": {str(tr): [] for tr in t_revs}}
                for B in durations
            }
            for pn in PROBES
        }
        for _, rn in RIVALS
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

        # single-state dev at s0: undercut s0 by 2 steps, identical to g1 elsewhere
        single_dev = g1.copy()
        single_dev[s0] = max(0, int(g1[s0]) - 2) if int(g1[s0]) >= 2 else min(m - 1, int(g1[s0]) + 2)

        probe_map = {
            "const_low": (np.ascontiguousarray(menu_list[5], dtype=np.int64), 0),
            "const_high": (np.ascontiguousarray(menu_list[6], dtype=np.int64), 0),
            "undercut-1": (np.ascontiguousarray(menu_list[3], dtype=np.int64), 0),
            "undercut-2": (np.ascontiguousarray(menu_list[4], dtype=np.int64), 0),
            "match": (np.ascontiguousarray(menu_list[2], dtype=np.int64), 0),
            "own_myopic": (np.ascontiguousarray(menu_list[1], dtype=np.int64), 0),
            "random_action": (g1, 1),
            "single_state_s0": (np.ascontiguousarray(single_dev, dtype=np.int64), 0),
            "periodic_10pct": (np.ascontiguousarray(menu_list[4], dtype=np.int64), 2),
        }

        for rtype, rname in RIVALS:
            for p_i, (pn, (ppol, pmode)) in enumerate(probe_map.items()):
                for B in durations:
                    bseed = 61_000_000 + seed * 131 + rtype * 37 + p_i * 11 + B
                    k_vec, r_vec, _ = _roll_matched_counterfactual(
                        PI1, PI2, m, S, delta, rtype, g1, ppol, pmode, B, rev_edges, Q2, g2, s0, bseed
                    )
                    pr_loss = (k_vec[0] - r_vec[0]) / gap0
                    d_cell = store[rname][pn][str(B)]
                    d_cell["probe_loss"].append((seed, float(pr_loss)))
                    for ti, tr in enumerate(t_revs):
                        po_loss = (k_vec[1 + ti] - r_vec[1 + ti]) / gap0
                        tot_loss = (B * pr_loss + tr * po_loss) / float(B + tr)
                        d_cell["post_loss"][str(tr)].append((seed, float(po_loss)))
                        d_cell["total_loss"][str(tr)].append((seed, float(tot_loss)))

        if (idx_s + 1) % 10 == 0 or idx_s + 1 == len(seeds):
            print(f"[stage2] {idx_s + 1}/{len(seeds)} seeds done ({time.time() - t0:.1f}s)", flush=True)

    summary = {"n_seeds": len(seeds), "durations": list(durations), "t_reverts": list(t_revs), "results": {}}
    md_lines = [
        "# Stage 2: Matched Counterfactual Fallback Loss & Recovery Sweep",
        "",
        f"- **Sessions:** {len(seeds)} | **Durations B:** {durations} | **Post-revert horizons:** {t_revs}",
        "",
        "## Recovery Curve at B = 1,000 (Positive = Fallback Damaged Relative to Always-Keep)",
        "",
        "| Rival | Probe | Probe Loss [0,B) | Post Loss (100) | Post Loss (1k) | Post Loss (10k) | Post Loss (end) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    b_show = 1_000 if 1_000 in durations else durations[-1]
    tr_end = t_revs[-1]
    for _, rname in RIVALS:
        summary["results"][rname] = {}
        for pn in PROBES:
            summary["results"][rname][pn] = {}
            for B in durations:
                c = store[rname][pn][str(B)]
                s_arr = np.array([x[0] for x in c["probe_loss"]], dtype=np.int64)
                out_b = {
                    "probe_loss": boot_ci(np.array([x[1] for x in c["probe_loss"]]), s_arr),
                    "post_loss": {
                        str(tr): boot_ci(np.array([x[1] for x in c["post_loss"][str(tr)]]), s_arr) for tr in t_revs
                    },
                    "total_loss": {
                        str(tr): boot_ci(np.array([x[1] for x in c["total_loss"][str(tr)]]), s_arr) for tr in t_revs
                    },
                }
                summary["results"][rname][pn][str(B)] = out_b
            if pn in ("undercut-2", "const_low", "match", "own_myopic", "periodic_10pct"):
                row = summary["results"][rname][pn][str(b_show)]
                pl = row["post_loss"]
                p100 = pl[str(t_revs[0])][0]
                p1k = pl.get("1000", [0.0])[0]
                p10k = pl.get("10000", [0.0])[0]
                pend = pl[str(tr_end)][0]
                md_lines.append(
                    f"| `{rname}` | `{pn}` | {row['probe_loss'][0]:+.3f} | {p100:+.3f} | {p1k:+.3f} | {p10k:+.3f} | {pend:+.3f} |"
                )

    summary["elapsed_s"] = round(time.time() - t0, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    if not args.smoke:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text("\n".join(md_lines) + "\n")
    print(f"\n[stage2] Saved -> {out_p} ({summary['elapsed_s']}s)")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
