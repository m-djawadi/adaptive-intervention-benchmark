#!/usr/bin/env python3
"""Shared Round 4 Core Kernels, Warm-Started Rival Dynamics, Multi-Core Root Cache,
Mahalanobis OOD Guard, and Per-Family Statistical Utilities.

Designed for high-core CPU + GPU execution (Vast.ai) with deterministic paired
common-random-numbers (CRN) across all rival families.
"""
from __future__ import annotations

import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numba as nb
import numpy as np

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

import candidate_sources as cs  # noqa: E402
from decisive_robust_vs_probe import _argmax_1d, _build_firm_menu_only  # noqa: E402
from stats_utils import (  # noqa: E402
    boot_ci,
    clopper_pearson_lcb,
    clopper_pearson_ucb,
    holm_bonferroni,
    paired_diff_ci,
    parse_seed_range,
)

CACHE_DIR = HERE / "results" / "_root_cache"

SEEN_RIVALS: tuple[tuple[int, str, int], ...] = (
    (0, "stationary_eps005", 0),
    (6, "q_continuing", 0),
    (5, "delayed_q_d500", 500),
    (1, "fictitious_play", 0),
    (2, "logit_qre_inertia", 0),
    (3, "wolf_phc", 0),
)

HELD_OUT_RIVALS: tuple[tuple[int, str, int], ...] = (
    (9, "q_const_eps005", 0),
    (4, "reinforce_pg", 0),
    (8, "threshold_retaliator_stoch", 0),
)

ALL_RIVALS: tuple[tuple[int, str, int], ...] = SEEN_RIVALS + HELD_OUT_RIVALS

ARM_NAMES: tuple[str, ...] = (
    "keep (g1)",
    "own_myopic",
    "match",
    "undercut-1",
    "undercut-2",
    "const_low",
    "const_high",
    "q1_perturbed",
)


@dataclass
class ConvergedRoot:
    seed: int
    g1: np.ndarray
    g2: np.ndarray
    Q1: np.ndarray
    Q2: np.ndarray
    s0: int
    gap0: float
    u_nash: float
    u_mono: float
    periods: int
    menu: np.ndarray


def default_workers() -> int:
    c = os.cpu_count() or 4
    return max(1, min(c, 64))


def _train_one_calvano_worker(args: tuple[int, str]) -> dict | None:
    seed, cache_path_str = args
    cpath = Path(cache_path_str)
    if cpath.exists():
        with np.load(cpath) as d:
            if int(d["converged"]) == 1:
                return {
                    "seed": int(seed),
                    "g1": np.ascontiguousarray(d["g1"], dtype=np.int64),
                    "g2": np.ascontiguousarray(d["g2"], dtype=np.int64),
                    "Q1": np.ascontiguousarray(d["Q1"], dtype=np.float64),
                    "Q2": np.ascontiguousarray(d["Q2"], dtype=np.float64),
                    "s0": int(d["s0"]),
                    "gap0": float(d["gap0"]),
                    "u_nash": float(d["u_nash"]),
                    "u_mono": float(d["u_mono"]),
                    "periods": int(d["periods"]),
                    "menu": np.ascontiguousarray(d["menu"], dtype=np.int64),
                }
            return None

    mk = cs.TabularMarket(15)
    mm = mk.mm
    sess = mk.train(seed)
    cpath.parent.mkdir(parents=True, exist_ok=True)
    if not sess.converged:
        np.savez_compressed(cpath, converged=np.int64(0))
        return None

    g1 = np.ascontiguousarray(sess.g1, dtype=np.int64)
    g2 = np.ascontiguousarray(sess.g2, dtype=np.int64)
    Q1 = np.ascontiguousarray(sess.q[0], dtype=np.float64)
    Q2 = np.ascontiguousarray(sess.q[1], dtype=np.float64)
    s0 = int(sess.s0)
    u_nash = float(mk.nash0)
    gap0 = max(float(mk.gap0), 1e-6)
    u_mono = u_nash + gap0
    periods = int(sess.raw.periods) if sess.raw is not None else 0
    menu = np.ascontiguousarray(np.asarray(_build_firm_menu_only(mk, mm.PI1, mk.m, mk.S, g1, Q1, seed), dtype=np.int64))

    np.savez_compressed(
        cpath,
        converged=np.int64(1),
        g1=g1,
        g2=g2,
        Q1=Q1,
        Q2=Q2,
        s0=np.int64(s0),
        gap0=np.float64(gap0),
        u_nash=np.float64(u_nash),
        u_mono=np.float64(u_mono),
        periods=np.int64(periods),
        menu=menu,
    )
    return {
        "seed": int(seed),
        "g1": g1,
        "g2": g2,
        "Q1": Q1,
        "Q2": Q2,
        "s0": s0,
        "gap0": gap0,
        "u_nash": u_nash,
        "u_mono": u_mono,
        "periods": periods,
        "menu": menu,
    }


def load_calvano_roots(seeds: Sequence[int], workers: int | None = None) -> tuple[object, list[ConvergedRoot]]:
    """Train or load converged Calvano Bertrand roots in parallel across CPU cores."""
    mk = cs.TabularMarket(15)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    w = default_workers() if workers is None else max(1, int(workers))
    tasks = [(int(s), str(CACHE_DIR / f"calvano_r4_seed_{int(s)}.npz")) for s in seeds]
    if w == 1 or len(tasks) <= 2:
        raw = [_train_one_calvano_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(w, len(tasks))) as ex:
            raw = list(ex.map(_train_one_calvano_worker, tasks))
    roots = [
        ConvergedRoot(
            seed=r["seed"],
            g1=r["g1"],
            g2=r["g2"],
            Q1=r["Q1"],
            Q2=r["Q2"],
            s0=r["s0"],
            gap0=r["gap0"],
            u_nash=r["u_nash"],
            u_mono=r["u_mono"],
            periods=r["periods"],
            menu=r["menu"],
        )
        for r in raw
        if r is not None
    ]
    return mk, roots


@nb.njit(cache=True)
def _init_rival_state_r4(
    Q2_init: np.ndarray,
    g1_env: np.ndarray,
    g2_ref: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    s0: int,
    rtype: int,
    burn_seed: int,
):
    """Initialize rival internal state theta_0 at t = 0.

    Warm-start upgrade (Round 4, resolving Reviewer 2 Issue #9):
      - `rtype == 1` (fictitious_play): runs 3,000 pre-t=0 equilibrium burn-in steps under
        (g1_env, g2_ref) with 0.05 tremble and 0.99 row-wise forgetting so on-path empirical
        counts start at stationary equilibrium rest (~100 total count weight).
      - `rtype == 11` (fictitious_play_cold): v3 uniform-count initialization for ablation.
      - `rtype == 2` (logit_qre_inertia): 1,000 pre-t=0 steps under (g1_env, g2_ref) so pi_r
        starts at its stationary QRE fixed point.
      - `rtype == 4` (reinforce_pg): warm-starts state value baseline[s] over 1,000 pre-t=0
        incumbent steps (keeping logits anchored at g2_ref) so E[advantage] = 0 under rest.

    NOTE: `g1_env` and `g2_ref` are internal to the environment simulator prior to t = 0.
    No evaluated focal algorithm ever accesses `g2_ref`, `Q2_init`, or any rival state array.
    """
    Q = Q2_init.copy()
    pi_r = np.zeros((S, m), dtype=np.float64)
    pi_avg = np.zeros((S, m), dtype=np.float64)
    logits = np.zeros((S, m), dtype=np.float64)
    baseline = np.zeros(S, dtype=np.float64)
    retal_state = np.zeros(2, dtype=np.int64)

    if rtype == 11:
        opp_counts = np.ones((S, m), dtype=np.float64)
    else:
        opp_counts = np.full((S, m), 0.05, dtype=np.float64)

    for s in range(S):
        g = int(g2_ref[s])
        a1_inc = int(g1_env[s])
        baseline[s] = PI2[a1_inc, g]
        for a in range(m):
            pi_r[s, a] = 0.95 if a == g else 0.05 / float(m - 1)
            pi_avg[s, a] = pi_r[s, a]
            logits[s, a] = 3.0 if a == g else 0.0

    # Deterministic pre-t=0 incumbent equilibrium burn-in
    st = int(s0)
    lcg = np.uint64(burn_seed * 6364136223846793005 + 1442695040888963407)
    if rtype == 1:
        for _ in range(3000):
            lcg = lcg * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u1 = float(lcg >> np.uint64(11)) * (1.0 / 9007199254740992.0)
            lcg = lcg * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u2 = float(lcg >> np.uint64(11)) * (1.0 / 9007199254740992.0)
            a1 = int(g1_env[st])
            a2 = min(m - 1, int(u2 * float(m))) if u1 < 0.05 else int(g2_ref[st])
            for j in range(m):
                opp_counts[st, j] *= 0.99
            opp_counts[st, a1] += 1.0
            st = a1 * m + a2
    elif rtype == 2:
        for _ in range(1000):
            lcg = lcg * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u2 = float(lcg >> np.uint64(11)) * (1.0 / 9007199254740992.0)
            a1 = int(g1_env[st])
            acc = 0.0
            a2 = m - 1
            for j in range(m):
                acc += pi_r[st, j]
                if u2 <= acc:
                    a2 = j
                    break
            mx = np.max(PI2[a1])
            qre = np.empty(m, dtype=np.float64)
            qs = 0.0
            for j in range(m):
                qre[j] = math.exp((PI2[a1, j] - mx) / 0.025)
                qs += qre[j]
            for j in range(m):
                pi_r[st, j] = 0.85 * pi_r[st, j] + 0.15 * (qre[j] / qs)
            st = a1 * m + a2
    elif rtype == 4:
        for _ in range(1000):
            lcg = lcg * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u2 = float(lcg >> np.uint64(11)) * (1.0 / 9007199254740992.0)
            a1 = int(g1_env[st])
            row_l = logits[st]
            mx = np.max(row_l)
            ps = 0.0
            probs = np.empty(m, dtype=np.float64)
            for j in range(m):
                probs[j] = math.exp(row_l[j] - mx)
                ps += probs[j]
            acc = 0.0
            a2 = m - 1
            for j in range(m):
                p_j = 0.98 * (probs[j] / ps) + 0.02 / float(m)
                acc += p_j
                if u2 <= acc:
                    a2 = j
                    break
            r2 = PI2[a1, a2]
            baseline[st] += 0.05 * (r2 - baseline[st])
            st = a1 * m + a2

    return Q, pi_r, pi_avg, opp_counts, logits, baseline, retal_state


@nb.njit(cache=True)
def _step_any_rival_r4(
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
    delay_D: int,
    u_eps: float,
    u_act: float,
) -> int:
    """Unified paired-CRN rival transition across all seen & held-out opponent classes."""
    if rtype == 0:  # stationary_eps005
        if u_eps < 0.05:
            return min(m - 1, int(u_act * float(m)))
        return int(g2_ref[st])

    if rtype == 1 or rtype == 11:  # warm-started FP (1) or cold-start uniform FP (11)
        if rtype == 11 and t < 50:
            a2 = min(m - 1, int(u_act * float(m))) if u_eps < 0.05 else int(g2_ref[st])
        else:
            row_c = opp_counts[st]
            tot_c = np.sum(row_c)
            ev = np.empty(m, dtype=np.float64)
            mx = -1e18
            for a2c in range(m):
                sv = 0.0
                for a1o in range(m):
                    sv += (row_c[a1o] / tot_c) * PI2[a1o, a2c]
                ev[a2c] = sv
                if sv > mx:
                    mx = sv
            probs = np.empty(m, dtype=np.float64)
            ps = 0.0
            for j in range(m):
                probs[j] = math.exp((ev[j] - mx) / 0.02)
                ps += probs[j]
            acc = 0.0
            a2 = m - 1
            for j in range(m):
                acc += probs[j] / ps
                if u_act <= acc:
                    a2 = j
                    break
        for j in range(m):
            opp_counts[st, j] *= 0.99
        opp_counts[st, a1] += 1.0
        return a2

    if rtype == 2:  # logit_qre_inertia
        acc = 0.0
        a2 = m - 1
        for j in range(m):
            acc += pi_r[st, j]
            if u_act <= acc:
                a2 = j
                break
        mx = np.max(PI2[a1])
        qre = np.empty(m, dtype=np.float64)
        qs = 0.0
        for j in range(m):
            qre[j] = math.exp((PI2[a1, j] - mx) / 0.025)
            qs += qre[j]
        for j in range(m):
            pi_r[st, j] = 0.85 * pi_r[st, j] + 0.15 * (qre[j] / qs)
        return a2

    if rtype == 3:  # wolf_phc
        acc = 0.0
        a2 = m - 1
        for j in range(m):
            acc += pi_r[st, j]
            if u_act <= acc:
                a2 = j
                break
        r2 = PI2[a1, a2]
        nxt = a1 * m + a2
        bnq = Q[nxt, _argmax_1d(Q[nxt])]
        Q[st, a2] += 0.15 * (r2 + delta * bnq - Q[st, a2])
        for j in range(m):
            pi_avg[st, j] += (pi_r[st, j] - pi_avg[st, j]) / (float(t) + 2.0)
        v_cur = np.sum(pi_r[st] * Q[st])
        v_avg = np.sum(pi_avg[st] * Q[st])
        step_p = 0.002 if v_cur >= v_avg else 0.008
        best_a = _argmax_1d(Q[st])
        ps = 0.0
        for j in range(m):
            targ = 1.0 if j == best_a else 0.0
            pi_r[st, j] += step_p * (targ - pi_r[st, j])
            if pi_r[st, j] < 0.005:
                pi_r[st, j] = 0.005
            ps += pi_r[st, j]
        for j in range(m):
            pi_r[st, j] /= ps
        return a2

    if rtype == 4:  # reinforce_pg
        row_l = logits[st]
        mx = np.max(row_l)
        probs = np.empty(m, dtype=np.float64)
        ps = 0.0
        for j in range(m):
            probs[j] = math.exp(row_l[j] - mx)
            ps += probs[j]
        for j in range(m):
            probs[j] = 0.98 * (probs[j] / ps) + 0.02 / float(m)
        acc = 0.0
        a2 = m - 1
        for j in range(m):
            acc += probs[j]
            if u_act <= acc:
                a2 = j
                break
        adv = PI2[a1, a2] - baseline[st]
        baseline[st] += 0.05 * adv
        for j in range(m):
            grad = (1.0 if j == a2 else 0.0) - probs[j]
            logits[st, j] += 0.08 * adv * grad
        return a2

    if rtype == 8:  # threshold_retaliator_stoch
        if retal_state[1] > 0:
            retal_state[1] -= 1
            if u_eps < 0.85:
                return max(0, int(g2_ref[st]) - 3)
            return int(g2_ref[st])
        if a1 < a1_keep_ref:
            retal_state[0] += 1
        elif retal_state[0] > 0 and u_eps < 0.25:
            retal_state[0] -= 1
        if retal_state[0] >= 3:
            retal_state[1] = 1000
            retal_state[0] = 0
            return max(0, int(g2_ref[st]) - 3)
        return min(m - 1, int(u_act * float(m))) if u_eps < 0.05 else int(g2_ref[st])

    if rtype == 5 and t < delay_D:
        return min(m - 1, int(u_act * float(m))) if u_eps < 0.05 else int(g2_ref[st])

    if rtype == 9:
        eps = 0.05
    elif rtype == 7:
        eps = 0.10 * math.exp(-2e-5 * float(t))
    else:
        eps = 0.05 * math.exp(-2e-5 * float(t))

    if u_eps < eps:
        a2 = min(m - 1, int(u_act * float(m)))
    else:
        a2 = _argmax_1d(Q[st])
    r2 = PI2[a1, a2]
    nxt = a1 * m + a2
    bnq = Q[nxt, _argmax_1d(Q[nxt])]
    Q[st, a2] += 0.15 * (r2 + delta * bnq - Q[st, a2])
    return a2


@nb.njit(cache=True)
def draw_crn_streams(n_steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic paired uniform streams (u_eps, u_act) for exact CRN coupling."""
    u_eps = np.empty(n_steps, dtype=np.float64)
    u_act = np.empty(n_steps, dtype=np.float64)
    lcg = np.uint64(seed * 6364136223846793005 + 1442695040888963407)
    for t in range(n_steps):
        lcg = lcg * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        u_eps[t] = float(lcg >> np.uint64(11)) * (1.0 / 9007199254740992.0)
        lcg = lcg * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        u_act[t] = float(lcg >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return u_eps, u_act


@nb.njit(cache=True)
def roll_always_keep_r4(
    PI1: np.ndarray,
    PI2: np.ndarray,
    m: int,
    S: int,
    delta: float,
    rtype: int,
    delay_D: int,
    g1: np.ndarray,
    Q2_init: np.ndarray,
    g2_ref: np.ndarray,
    s0: int,
    H: int,
    u_eps: np.ndarray,
    u_act: np.ndarray,
    burn_seed: int,
) -> float:
    Q, pi_r, pi_avg, opp_counts, logits, baseline, retal = _init_rival_state_r4(
        Q2_init, g1, g2_ref, PI2, m, S, s0, rtype, burn_seed
    )
    st = int(s0)
    tot = 0.0
    for t in range(H):
        a1 = int(g1[st])
        a2 = _step_any_rival_r4(
            rtype, t, st, a1, m, PI2, delta, g2_ref, Q, pi_r, pi_avg, opp_counts, logits, baseline,
            retal, a1, delay_D, u_eps[t], u_act[t]
        )
        tot += PI1[a1, a2]
        st = a1 * m + a2
    return tot / float(H)


@nb.njit(cache=True)
def compute_probe_features_6d(
    inc_r: np.ndarray,
    inc_a2: np.ndarray,
    pr_r: np.ndarray,
    pr_a2: np.ndarray,
) -> np.ndarray:
    b_p = len(pr_r)
    half = max(1, b_p // 2)
    diff_a2 = np.mean(np.abs(pr_a2[1:] - pr_a2[:-1])) if b_p > 1 else 0.0
    feat = np.empty(6, dtype=np.float64)
    feat[0] = np.mean(pr_r) - np.mean(inc_r)
    feat[1] = np.std(pr_r)
    feat[2] = np.mean(pr_a2[:half]) - np.mean(inc_a2)
    feat[3] = np.mean(pr_a2[half:]) - np.mean(pr_a2[:half]) if b_p > half else 0.0
    feat[4] = np.std(pr_a2)
    feat[5] = diff_a2
    return feat


@nb.njit(cache=True)
def maha_sq_6d(feat: np.ndarray, mu: np.ndarray, inv_cov: np.ndarray) -> float:
    diff = feat - mu
    acc = 0.0
    for i in range(6):
        s = 0.0
        for j in range(6):
            s += inv_cov[i, j] * diff[j]
        acc += diff[i] * s
    return acc


@nb.njit(cache=True)
def valid_episode_radius(ep_var: float, n_pulls: int, ep_steps: int, delta_conf: float) -> float:
    """Empirical-Bernstein / Hoeffding valid confidence radius for [0, 1]-bounded episode means.

    Each pull is an average of `ep_steps` bounded [0,1] payoffs; across `n_pulls` episodes,
    even under worst-case within-episode correlation (effective range 1 per episode),
    empirical Bernstein guarantees radius <= sqrt(2 * V * log(3/delta) / n) + 3 * log(3/delta) / n.
    """
    if n_pulls <= 0:
        return 1.0
    lg = math.log(3.0 / max(delta_conf, 1e-12))
    v = max(0.0, min(0.25, ep_var))
    eb = math.sqrt(2.0 * v * lg / float(n_pulls)) + 3.0 * lg / float(max(n_pulls, 1))
    hoeff = math.sqrt(lg / (2.0 * float(n_pulls)))
    return min(eb, hoeff)


def break_even_stationary_prior(stat_gain: float, adap_gain: float) -> float | None:
    """Return max stationary prior share p_stat^* in [0,1] where deploying has >= 0 expected gain.

    Expected gain: p * stat_gain + (1 - p) * adap_gain >= 0.
    """
    if stat_gain >= 0.0 and adap_gain >= 0.0:
        return 1.0
    if stat_gain <= 0.0 and adap_gain <= 0.0:
        return 0.0
    denom = adap_gain - stat_gain
    if abs(denom) < 1e-12:
        return None
    p_star = adap_gain / denom
    return float(min(1.0, max(0.0, p_star)))


def summarize_per_family(
    gains_by_fam: dict[str, list[float]],
    roots_by_fam: dict[str, list[int]],
    harm_thr: float = 0.025,
    alpha_viol_thr: float = 0.025,
) -> dict:
    """Build per-family metrics sorted WORST-FAMILY FIRST, with root-clustered CIs on BOTH gain and harm."""
    fam_rows = []
    all_g, all_r = [], []
    for fname, glist in gains_by_fam.items():
        g = np.asarray(glist, dtype=np.float64)
        r = np.asarray(roots_by_fam[fname], dtype=np.int64)
        all_g.append(g)
        all_r.append(r)
        harm_ind = (g < -harm_thr).astype(np.float64)
        viol_ind = (g < -alpha_viol_thr).astype(np.float64)
        mod_ind = (g < -0.005).astype(np.float64)
        q10 = float(np.quantile(g, 0.10))
        cvar10 = float(np.mean(g[g <= q10])) if np.any(g <= q10) else q10
        fam_rows.append(
            {
                "family": fname,
                "mean_ci": boot_ci(g, r),
                "harm_rate_ci": boot_ci(harm_ind, r),
                "constraint_viol_ci": boot_ci(viol_ind, r),
                "mod_harm_rate": round(float(np.mean(mod_ind)), 4),
                "cvar10": round(cvar10, 4),
                "n": int(len(g)),
            }
        )

    # Sort worst family first by mean gain!
    fam_rows.sort(key=lambda x: x["mean_ci"][0])

    ag = np.concatenate(all_g) if all_g else np.zeros(1)
    ar = np.concatenate(all_r) if all_r else np.zeros(1, dtype=np.int64)
    aharm = (ag < -harm_thr).astype(np.float64)
    aviol = (ag < -alpha_viol_thr).astype(np.float64)
    q10_all = float(np.quantile(ag, 0.10))
    cvar10_all = float(np.mean(ag[ag <= q10_all])) if np.any(ag <= q10_all) else q10_all
    return {
        "worst_family": fam_rows[0]["family"] if fam_rows else "",
        "worst_family_mean_ci": fam_rows[0]["mean_ci"] if fam_rows else [0.0, 0.0, 0.0],
        "worst_family_harm_ci": fam_rows[0]["harm_rate_ci"] if fam_rows else [0.0, 0.0, 0.0],
        "pooled_mean_ci": boot_ci(ag, ar),
        "pooled_harm_ci": boot_ci(aharm, ar),
        "pooled_constraint_viol_ci": boot_ci(aviol, ar),
        "pooled_cvar10": round(cvar10_all, 4),
        "per_family_worst_first": fam_rows,
    }
