#!/usr/bin/env python3
"""Round 4 Experiment A: Exact 2x2 Counterfactual State-Restoration Factorial,
Paired CRN Fallback Persistence, Warm-Started Fictitious Play Audit, and Zero-g2 Occupancy.

Directly addresses:
  - Reviewer 1 Priority #1: Separate public game-state displacement (`s_B`) from the
    opponent's hidden optimizer/learning state (`theta_B`) via four paired CRN branches
    at `t = B`: `(keep s_B, keep theta_B)`, `(probe s_B, keep theta_B)`,
    `(keep s_B, probe theta_B)`, and `(probe s_B, probe theta_B)`.
  - Reviewer 2 Issues #4 & #9: Warm-started Fictitious Play at equilibrium rest vs cold
    uniform counts, explicit documentation of re-exploring `q_const_eps005` natural drift,
    and fresh untouched test roots (`1000-1099` default, 30 paired CRN rollouts/cell).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "vendor") not in sys.path:
    sys.path.insert(0, str(HERE / "vendor"))

import candidate_sources as cs  # noqa: E402
from r4_shared import (  # noqa: E402
    ARM_NAMES,
    _init_rival_state_r4,
    _step_any_rival_r4,
    boot_ci,
    default_workers,
    draw_crn_streams,
    holm_bonferroni,
    load_calvano_roots,
    paired_diff_ci,
    parse_seed_range,
)

OUT_JSON = HERE / "results" / "r4_a_mechanism_2x2_and_crn.json"
OUT_MD = HERE / "results" / "r4_a_mechanism_2x2_and_crn.md"

RIVALS_A = (
    (0, "stationary_eps005", 0),
    (1, "fictitious_play", 0),
    (11, "fictitious_play_cold", 0),
    (2, "logit_qre_inertia", 0),
    (3, "wolf_phc", 0),
    (6, "q_continuing", 0),
    (9, "q_const_eps005", 0),
    (5, "delayed_q_d500", 500),
    (4, "reinforce_pg", 0),
    (8, "threshold_retaliator_stoch", 0),
)

PROBES_A = (
    ("keep (g1)", 0),
    ("q1_perturbed", 7),
    ("match", 2),
    ("own_myopic", 1),
    ("const_low", 5),
    ("undercut-2", 4),
)


@nb.njit(cache=True)
def _run_cont_branch(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    delta: float,
    rtype: int,
    delay_D: int,
    g1: np.ndarray,
    g2_ref: np.ndarray,
    st_start: int,
    Q_in: np.ndarray,
    pr_in: np.ndarray,
    pa_in: np.ndarray,
    oc_in: np.ndarray,
    lg_in: np.ndarray,
    bs_in: np.ndarray,
    ret_in: np.ndarray,
    B: int,
    rem_edges: np.ndarray,
    u_eps: np.ndarray,
    u_act: np.ndarray,
) -> np.ndarray:
    Q = Q_in.copy()
    pr = pr_in.copy()
    pa = pa_in.copy()
    oc = oc_in.copy()
    lg = lg_in.copy()
    bs = bs_in.copy()
    ret = ret_in.copy()
    st = int(st_start)
    max_rem = int(rem_edges[-1])
    out = np.zeros(len(rem_edges), dtype=np.float64)
    acc = 0.0
    ei = 0
    for off in range(max_rem):
        t = B + off
        a1 = int(g1[st])
        a2 = _step_any_rival_r4(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pr, pa, oc, lg, bs,
            ret, a1, delay_D, u_eps[t], u_act[t]
        )
        acc += PI1[a1, a2]
        tr = off + 1
        if tr == int(rem_edges[ei]):
            out[ei] = acc / float(tr)
            ei += 1
        st = a1 * m + a2
    return out


@nb.njit(cache=True)
def _paired_2x2_factorial_rollout(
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
    crn_seed: int,
    burn_seed: int,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run [0, B) paired Keep vs Probe, then branch into 4 state-restoration continuations:
      c00: (keep s_B,  keep theta_B)  -> matched always_keep continuation
      c10: (probe s_B, keep theta_B)  -> public game-state displacement only
      c01: (keep s_B,  probe theta_B) -> opponent hidden-learning state only
      c11: (probe s_B, probe theta_B) -> full post-revert continuation
    """
    max_rem = int(rem_edges[-1])
    total = B + max_rem
    u_eps, u_act = draw_crn_streams(total, crn_seed)

    # [0, B) under Keep
    Qk, prk, pak, ock, lgk, bsk, retk = _init_rival_state_r4(
        Q2_init, g1, g2_ref, PI2, m, S, s0, rtype, burn_seed
    )
    sk = int(s0)
    kb = 0.0
    for t in range(B):
        a1 = int(g1[sk])
        a2 = _step_any_rival_r4(
            rtype, t, sk, a1, m, PI2, delta, g2_ref, Qk, prk, pak, ock, lgk, bsk,
            retk, a1, delay_D, u_eps[t], u_act[t]
        )
        kb += PI1[a1, a2]
        sk = a1 * m + a2

    # [0, B) under Probe
    Qp, prp, pap, ocp, lgp, bsp, retp = _init_rival_state_r4(
        Q2_init, g1, g2_ref, PI2, m, S, s0, rtype, burn_seed
    )
    sp = int(s0)
    pb = 0.0
    for t in range(B):
        a1 = int(probe_pol[sp])
        a1_ref = int(g1[sp])
        a2 = _step_any_rival_r4(
            rtype, t, sp, a1, m, PI2, delta, g2_ref, Qp, prp, pap, ocp, lgp, bsp,
            retp, a1_ref, delay_D, u_eps[t], u_act[t]
        )
        pb += PI1[a1, a2]
        sp = a1 * m + a2

    c00 = _run_cont_branch(PI1, PI2, m, delta, rtype, delay_D, g1, g2_ref, sk, Qk, prk, pak, ock, lgk, bsk, retk, B, rem_edges, u_eps, u_act)
    c10 = _run_cont_branch(PI1, PI2, m, delta, rtype, delay_D, g1, g2_ref, sp, Qk, prk, pak, ock, lgk, bsk, retk, B, rem_edges, u_eps, u_act)
    c01 = _run_cont_branch(PI1, PI2, m, delta, rtype, delay_D, g1, g2_ref, sk, Qp, prp, pap, ocp, lgp, bsp, retp, B, rem_edges, u_eps, u_act)
    c11 = _run_cont_branch(PI1, PI2, m, delta, rtype, delay_D, g1, g2_ref, sp, Qp, prp, pap, ocp, lgp, bsp, retp, B, rem_edges, u_eps, u_act)

    return kb / float(B), pb / float(B), c00, c10, c01, c11


@nb.njit(cache=True)
def _collect_observed_keep_states_r4(
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    g1: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    n_steps: int,
    crn_seed: int,
    burn_seed: int,
) -> np.ndarray:
    u_eps, u_act = draw_crn_streams(n_steps, crn_seed)
    Q, pr, pa, oc, lg, bs, ret = _init_rival_state_r4(
        Q2_init, g1, g2_ref, PI2, m, S, s0, 0, burn_seed
    )
    trace = np.empty(n_steps, dtype=np.int64)
    st = int(s0)
    for t in range(n_steps):
        trace[t] = st
        a1 = int(g1[st])
        a2 = _step_any_rival_r4(
            0, t, st, a1, m, PI2, delta, g2_ref, Q, pr, pa, oc, lg, bs,
            ret, a1, 0, u_eps[t], u_act[t]
        )
        st = a1 * m + a2
    return trace


def _occupancy_zero_g2(st_trace: np.ndarray, S: int) -> np.ndarray:
    counts = np.bincount(st_trace, minlength=S).astype(np.float64)
    return counts / max(1.0, float(len(st_trace)))


def _eval_one_root_a(task: tuple) -> dict:
    root_dict, PI1, PI2, m, S, delta, B, rem_edges, n_crn, n_occ_pols = task
    seed = int(root_dict["seed"])
    g1 = root_dict["g1"]
    g2 = root_dict["g2"]
    Q2 = root_dict["Q2"]
    s0 = int(root_dict["s0"])
    gap0 = float(root_dict["gap0"])
    menu = root_dict["menu"]
    burn_seed = 900_000 + seed * 37
    n_e = len(rem_edges)

    drift_out = {}
    cells_out = {}

    for rtype, rname, delay_D in RIVALS_A:
        drift_vals = []
        for pname, p_idx in PROBES_A:
            pol = np.ascontiguousarray(menu[p_idx], dtype=np.int64)
            pr_l, tot_l, pub_l, hid_l, int_l = [], [], [], [], []
            for mc in range(n_crn):
                cseed = 100_000_000 + seed * 5000 + rtype * 300 + p_idx * 40 + mc
                kb, pb, c00, c10, c01, c11 = _paired_2x2_factorial_rollout(
                    PI1, PI2, m, S, delta, rtype, delay_D, g1, pol, Q2, g2, s0, B, rem_edges, cseed, burn_seed
                )
                pr_l.append((kb - pb) / gap0)
                tot_l.append((c00 - c11) / gap0)
                pub_l.append((c00 - c10) / gap0)
                hid_l.append((c00 - c01) / gap0)
                int_l.append(((c00 - c11) - (c00 - c10) - (c00 - c01)) / gap0)
                if p_idx == 0:
                    drift_vals.append((c00[-1] - kb) / gap0)
            cells_out[f"{rname}||{pname}"] = {
                "probe_loss": float(np.mean(pr_l)),
                "total_loss": np.mean(tot_l, axis=0).tolist(),
                "public_s_loss": np.mean(pub_l, axis=0).tolist(),
                "hidden_theta_loss": np.mean(hid_l, axis=0).tolist(),
                "interaction_loss": np.mean(int_l, axis=0).tolist(),
            }
        drift_out[rname] = float(np.mean(drift_vals))

    # Zero-g2 observed-state occupancy audit
    st_trace = _collect_observed_keep_states_r4(PI2, m, S, delta, g1, Q2, g2, s0, 2000, 140_000_000 + seed, burn_seed)
    occ = _occupancy_zero_g2(st_trace, S)
    rng_pol = np.random.default_rng(150_000_000 + seed)
    occ_edges = np.array([2500], dtype=np.int64)
    occ_records = []
    for k in range(n_occ_pols):
        frac = float(rng_pol.choice([0.05, 0.15, 0.35, 0.70]))
        n_mut = max(1, int(round(frac * S)))
        pol_r = g1.copy()
        mut_idx = rng_pol.choice(S, size=n_mut, replace=False)
        for idx_s in mut_idx:
            pol_r[idx_s] = int(rng_pol.integers(0, m))
        l1_u = float(np.mean(pol_r != g1))
        occ_d = float(np.sum(occ * (pol_r != g1)))
        _, _, c00_d, _, _, c11_d = _paired_2x2_factorial_rollout(
            PI1, PI2, m, S, delta, 6, 0, g1, pol_r, Q2, g2, s0, 500, occ_edges, 160_000_000 + seed * 100 + k, burn_seed
        )
        _, _, c00_c, _, _, c11_c = _paired_2x2_factorial_rollout(
            PI1, PI2, m, S, delta, 9, 0, g1, pol_r, Q2, g2, s0, 500, occ_edges, 170_000_000 + seed * 100 + k, burn_seed
        )
        occ_records.append((l1_u, occ_d, float((c00_d[0] - c11_d[0]) / gap0), float((c00_c[0] - c11_c[0]) / gap0)))

    return {
        "seed": seed,
        "periods": int(root_dict["periods"]),
        "drift": drift_out,
        "cells": cells_out,
        "occ_records": occ_records,
    }


def run_r4_a(seeds: list[int], n_crn: int, B: int, rem_horizons: tuple[int, ...], workers: int):
    t0 = time.time()
    mk, roots = load_calvano_roots(seeds, workers=workers)
    mm = mk.mm
    PI1, PI2, m, S, delta = mm.PI1, mm.PI2, mk.m, mk.S, float(mm.delta)
    rem_edges = np.asarray(rem_horizons, dtype=np.int64)
    n_occ_pols = max(8, min(25, 2000 // max(len(roots), 1)))

    tasks = [
        (
            {
                "seed": r.seed,
                "g1": r.g1,
                "g2": r.g2,
                "Q2": r.Q2,
                "s0": r.s0,
                "gap0": r.gap0,
                "periods": r.periods,
                "menu": r.menu,
            },
            PI1,
            PI2,
            m,
            S,
            delta,
            B,
            rem_edges,
            n_crn,
            n_occ_pols,
        )
        for r in roots
    ]

    if workers <= 1 or len(tasks) <= 2:
        per_root = [_eval_one_root_a(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            per_root = list(ex.map(_eval_one_root_a, tasks))

    root_ids = np.array([r["seed"] for r in per_root], dtype=np.int64)
    conv_periods = [r["periods"] for r in per_root]

    # Drift summary
    drift_summary = {}
    for _, rname, _ in RIVALS_A:
        arr = np.array([r["drift"][rname] for r in per_root], dtype=np.float64)
        drift_summary[rname] = boot_ci(arr, root_ids)

    # 2x2 and CRN cell summary
    summary_cells = []
    max_null_err = 0.0
    idx_1k = int(np.argmin(np.abs(rem_edges - 1000)))
    idx_10k = int(np.argmin(np.abs(rem_edges - 10000)))

    for _, rname, _ in RIVALS_A:
        keep_end = np.array([r["cells"][f"{rname}||keep (g1)"]["total_loss"][-1] for r in per_root], dtype=np.float64)
        raw_pvals, cell_objs = [], []
        for pname, _ in PROBES_A:
            key = f"{rname}||{pname}"
            pr_arr = np.array([r["cells"][key]["probe_loss"] for r in per_root], dtype=np.float64)
            tot_mat = np.array([r["cells"][key]["total_loss"] for r in per_root], dtype=np.float64)
            pub_mat = np.array([r["cells"][key]["public_s_loss"] for r in per_root], dtype=np.float64)
            hid_mat = np.array([r["cells"][key]["hidden_theta_loss"] for r in per_root], dtype=np.float64)
            int_mat = np.array([r["cells"][key]["interaction_loss"] for r in per_root], dtype=np.float64)

            if pname == "keep (g1)":
                max_null_err = max(
                    max_null_err,
                    float(np.max(np.abs(tot_mat))),
                    float(np.max(np.abs(pub_mat))),
                    float(np.max(np.abs(hid_mat))),
                )

            post_cis, pub_cis, hid_cis, int_cis = {}, {}, {}, {}
            for hi, hval in enumerate(rem_horizons):
                hk = str(hval)
                post_cis[hk] = boot_ci(tot_mat[:, hi], root_ids)
                pub_cis[hk] = boot_ci(pub_mat[:, hi], root_ids)
                hid_cis[hk] = boot_ci(hid_mat[:, hi], root_ids)
                int_cis[hk] = boot_ci(int_mat[:, hi], root_ids)

            tot_1k_mu = float(np.mean(tot_mat[:, idx_1k]))
            hid_1k_mu = float(np.mean(hid_mat[:, idx_1k]))
            tot_10k_mu = float(np.mean(tot_mat[:, idx_10k]))
            hid_10k_mu = float(np.mean(hid_mat[:, idx_10k]))
            hid_share_1k = float(hid_1k_mu / tot_1k_mu) if abs(tot_1k_mu) > 0.005 else None
            hid_share_10k = float(hid_10k_mu / tot_10k_mu) if abs(tot_10k_mu) > 0.005 else None

            diff_10k = tot_mat[:, idx_10k] - np.array([r["cells"][f"{rname}||keep (g1)"]["total_loss"][idx_10k] for r in per_root])
            if pname == "keep (g1)" or np.allclose(diff_10k, 0.0):
                pv = 1.0
            else:
                try:
                    pv = float(wilcoxon(diff_10k).pvalue)
                except ValueError:
                    pv = 1.0
            raw_pvals.append(pv)

            cell_objs.append(
                {
                    "rival": rname,
                    "probe": pname,
                    "probe_window_loss_ci": boot_ci(pr_arr, root_ids),
                    "total_post_loss_ci": post_cis,
                    "public_state_sB_loss_ci": pub_cis,
                    "hidden_thetaB_loss_ci": hid_cis,
                    "interaction_loss_ci": int_cis,
                    "hidden_theta_share_1k": round(hid_share_1k, 4) if hid_share_1k is not None else None,
                    "hidden_theta_share_10k": round(hid_share_10k, 4) if hid_share_10k is not None else None,
                    "diff_vs_keep_end_ci": paired_diff_ci(tot_mat[:, -1], keep_end, root_ids),
                    "wilcoxon_10k_p_raw": round(pv, 6),
                }
            )

        non_keep = [i for i, c in enumerate(cell_objs) if c["probe"] != "keep (g1)"]
        adj = holm_bonferroni([raw_pvals[i] for i in non_keep])
        for rank_i, idx_c in enumerate(non_keep):
            cell_objs[idx_c]["wilcoxon_10k_p_holm"] = round(adj[rank_i], 6)
        for c in cell_objs:
            if "wilcoxon_10k_p_holm" not in c:
                c["wilcoxon_10k_p_holm"] = 1.0
            summary_cells.append(c)

    # Occupancy audit
    all_occ = [rec for r in per_root for rec in r["occ_records"]]
    arr_occ = np.asarray(all_occ, dtype=np.float64)
    rho_l1_d, p_l1_d = spearmanr(arr_occ[:, 0], arr_occ[:, 2])
    rho_oc_d, p_oc_d = spearmanr(arr_occ[:, 1], arr_occ[:, 2])
    rho_l1_c, p_l1_c = spearmanr(arr_occ[:, 0], arr_occ[:, 3])
    rho_oc_c, p_oc_c = spearmanr(arr_occ[:, 1], arr_occ[:, 3])

    out = {
        "experiment": "r4_a_mechanism_2x2_and_crn",
        "n_sessions": len(per_root),
        "seeds": [int(s) for s in root_ids.tolist()],
        "calvano_convergence_periods": {
            "min": int(min(conv_periods)) if conv_periods else 0,
            "median": int(np.median(conv_periods)) if conv_periods else 0,
            "max": int(max(conv_periods)) if conv_periods else 0,
        },
        "n_crn_per_cell": n_crn,
        "B": B,
        "rem_horizons": list(rem_horizons),
        "null_control_max_abs_error": round(max_null_err, 12),
        "baseline_natural_drift_ci": drift_summary,
        "occupancy_vs_l1_audit_zero_g2": {
            "n_policies": int(len(arr_occ)),
            "decay_q_spearman_l1": round(float(rho_l1_d), 4),
            "decay_q_spearman_occ_obs": round(float(rho_oc_d), 4),
            "const_eps_q_spearman_l1": round(float(rho_l1_c), 4),
            "const_eps_q_spearman_occ_obs": round(float(rho_oc_c), 4),
            "p_occ_decay": float(p_oc_d),
            "p_occ_const": float(p_oc_c),
        },
        "summary_cells": summary_cells,
        "per_root_records": [
            {"seed": r["seed"], "periods": r["periods"], "drift": r["drift"], "cells": r["cells"]}
            for r in per_root
        ],
        "elapsed_s": round(time.time() - t0, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))

    hk_1k = str(rem_horizons[idx_1k])
    hk_10k = str(rem_horizons[idx_10k])
    hk_end = str(rem_horizons[-1])
    lines = [
        "# Round 4 Exp A: Exact 2x2 State-Restoration Factorial & Paired CRN Persistence",
        "",
        f"- **Fresh Test Roots:** {len(per_root)} (`{seeds[0]}-{seeds[-1]}`) | **CRN pairs/cell:** {n_crn} | **B:** {B} | **Elapsed:** {out['elapsed_s']}s",
        f"- **Null control max |error| across all 4 factorial branches:** `{max_null_err:.8f}`",
        f"- **Warm-start FP drift check:** warm `fictitious_play` drift `{drift_summary['fictitious_play'][0]:+.4f}` vs cold uniform `fictitious_play_cold` `{drift_summary['fictitious_play_cold'][0]:+.4f}`",
        f"- **Zero-g2 occupancy audit (N={len(arr_occ)}):** Q_decay L1={rho_l1_d:+.4f} vs occ={rho_oc_d:+.4f}; Q_const L1={rho_l1_c:+.4f} vs occ={rho_oc_c:+.4f}",
        "",
        f"## 2x2 State-Restoration Decomposition at T_rev = {hk_1k} and {hk_10k} (`own_myopic` & `undercut-2`)",
        "",
        f"| Rival | Probe | Total ({hk_1k}) | Public s_B ({hk_1k}) | Hidden theta_B ({hk_1k}) | Hidden Share ({hk_1k}) | Total ({hk_10k}) [95% CI] | Post ({hk_end}) [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in summary_cells:
        if c["probe"] not in ("keep (g1)", "own_myopic", "undercut-2", "const_low"):
            continue
        t1 = c["total_post_loss_ci"][hk_1k]
        p1 = c["public_state_sB_loss_ci"][hk_1k]
        h1 = c["hidden_thetaB_loss_ci"][hk_1k]
        t10 = c["total_post_loss_ci"][hk_10k]
        te = c["total_post_loss_ci"][hk_end]
        sh = f"{100.0 * c['hidden_theta_share_1k']:.1f}%" if c["hidden_theta_share_1k"] is not None else "n/a"
        lines.append(
            f"| `{c['rival']}` | `{c['probe']}` | {t1[0]:+.4f} | {p1[0]:+.4f} | {h1[0]:+.4f} | {sh} | "
            f"{t10[0]:+.4f} [{t10[1]:+.4f}, {t10[2]:+.4f}] | {te[0]:+.4f} [{te[1]:+.4f}, {te[2]:+.4f}] |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="1000-1099")
    ap.add_argument("--mc-crn", type=int, default=30)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_r4_a([1000, 1001, 1002, 1003], n_crn=2, B=250, rem_horizons=(250, 1000, 5000), workers=1)
    else:
        run_r4_a(
            parse_seed_range(args.seeds),
            n_crn=args.mc_crn,
            B=args.B,
            rem_horizons=(250, 1_000, 5_000, 10_000, 50_000, 199_000),
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
