"""Numerical self-checks of the oracle, run by ``counterplay selfcheck`` and in CI.

They mirror the paper's checks (Appendix D, C1–C10), add two checks of the shared-rival
bounds and the tie verdict (C11, C12), and add regression tests
against every number in the paper that is deterministic given the market:
the Nash and joint-profit prices, κ, the prior-only gain of grim trigger, and
the closed-form outcomes of Proposition 5 (Table 8).
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .games import calvano_game, logit_profits, prisoners_dilemma, random_game
from .learners import (
    NUMBA_AVAILABLE,
    Exp3Config,
    QLearningConfig,
    new_state,
    run_qlearning,
    train_exp3_vs_fixed,
)
from .oracle import (
    best_response,
    deviation_gain,
    evaluate,
    exploitability,
    hoeffding_box,
    robust_bounds,
    sflat_closed_form,
    shared_bounds,
    tie_range,
)
from .policies import epsilon_soften, mode_policy, uniform_policy
from .zoo.families import calibrate_epsilon, grim_trigger

__all__ = ["Check", "run_selfcheck", "PAPER_VALUES"]

# Deterministic values reported in the paper (Table 8 and Section 4).
PAPER_VALUES = {
    "J": [
        ("baseline, 15 prices", {"m": 15}, 0.2288),
        ("baseline, 25 prices", {"m": 25}, 0.2612),
        ("baseline, 50 prices", {"m": 50}, 0.2534),
        ("mu = 0.5", {"m": 15, "mu": 0.5}, 0.0518),
        ("xi = 0.5", {"m": 15, "xi": 0.5}, 0.2135),
        ("c2 = 1.05", {"m": 15, "c": (1.0, 1.05)}, 0.2086),
        ("mu = 0.1", {"m": 15, "mu": 0.1}, 0.3338),
    ],
    "p_nash": 1.473,
    "p_monopoly": 1.925,
    "kappa_15": 59.0,
    "grim_prior_gain": [(0.25, 0.118), (0.5, 0.020)],
}


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str
    seconds: float = 0.0
    skipped: bool = False


def _timed(name, fn) -> Check:
    t = time.time()
    skipped = False
    try:
        res = fn()
        if isinstance(res, tuple) and len(res) == 3:
            ok, skipped, detail = res
        else:
            ok, detail = res
    except Exception as exc:  # noqa: BLE001 - report any failure as a failed check
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    return Check(name, bool(ok), detail, time.time() - t, bool(skipped))


def _bruteforce():
    g = calvano_game(m=3)
    rng = np.random.default_rng(0)
    sigma = rng.dirichlet(np.ones(3), size=g.n_states)
    br = best_response(g, 0, sigma)
    worst = -np.inf
    for pol in itertools.product(range(3), repeat=g.n_states):
        worst = max(worst, float((evaluate(g, 0, np.array(pol), sigma) - br.value).max()))
    gap = float(np.abs(evaluate(g, 0, br.policy, sigma) - br.value).max())
    return (
        worst <= 1e-12 and gap <= 1e-12,
        f"3^9 policies: max excess {worst:.1e}; BR value gap {gap:.1e}",
    )


def _grim():
    g = calvano_game(m=15)
    g0, g1 = grim_trigger(g)
    e0 = float(np.abs(deviation_gain(g, 0, g0, g1)).max())
    e1 = float(np.abs(deviation_gain(g, 1, g1, g0)).max())
    return max(e0, e1) == 0.0, f"max |η| = {max(e0, e1):.1e} for both firms"


def _tie_range(quick: bool):
    viol = 0.0
    n_rules = 0
    for seed in range(8 if quick else 30):
        g = random_game(3, seed=seed, discount=(0.5, 0.95)[seed % 2])
        rng = np.random.default_rng(seed)
        S, m = g.n_states, 3
        mask = rng.random((S, m)) < 0.5
        mask[np.arange(S), rng.integers(0, m, S)] = True
        pol = rng.integers(0, m, S)
        tr = tie_range(g, 1, pol, mask)
        sets = [np.flatnonzero(mask[s]) for s in range(S)]
        total = int(np.prod([len(x) for x in sets]))
        rules = (
            itertools.product(*sets)
            if total <= 512
            else (tuple(rng.choice(x) for x in sets) for _ in range(300))
        )
        for r in rules:
            eta = deviation_gain(g, 1, pol, np.array(r))
            viol = max(viol, float((tr.eta_lo - eta).max()), float((eta - tr.eta_hi).max()))
            n_rules += 1
        if not np.allclose(best_response(g, 1, tr.rule_v_plus).value, tr.v_plus, atol=1e-9):
            return False, f"v+ not attained (seed {seed})"
    return viol <= 1e-9, f"{n_rules} deterministic rules; largest violation {viol:.1e}"


def _robust():
    g = calvano_game(m=5)
    rng = np.random.default_rng(3)
    S, m = g.n_states, 5
    sigma = rng.dirichlet(np.full(m, 0.5), size=S)
    pol = rng.integers(0, m, S)
    counts = rng.multinomial(64, sigma)
    lo, hi = hoeffding_box(counts, 0.05)
    elo, ehi = robust_bounds(g, 0, pol, lo, hi)
    eta = deviation_gain(g, 0, pol, sigma)
    contains = bool(np.all(elo <= eta + 1e-10) and np.all(eta <= ehi + 1e-10))
    zlo, zhi = robust_bounds(g, 0, pol, sigma, sigma)
    collapse = float(max(np.abs(zlo - eta).max(), np.abs(zhi - eta).max()))
    return (
        contains and collapse < 1e-8,
        f"truth inside bounds: {contains}; zero-width gap {collapse:.1e}",
    )


def _closed_form():
    worst = 0.0
    parts = []
    for label, kw, target in PAPER_VALUES["J"]:
        j = sflat_closed_form(calvano_game(**kw)).joint_gain
        worst = max(worst, abs(j - target))
        parts.append(f"{label}: {j:.4f}")
    return worst < 5e-5, "; ".join(parts)


def _paper_constants():
    g = calvano_game(m=15)
    pn, pm = g.benchmarks.nash_action[0], g.benchmarks.collusive_action[0]
    kappa = g.kappa(0)
    gains = []
    for mu, target in PAPER_VALUES["grim_prior_gain"]:
        gm = calvano_game(m=15, mu=mu)
        g0, _ = grim_trigger(gm)
        gains.append((exploitability(gm, 0, g0, uniform_policy(gm.n_states, 15)), target))
    ok = (
        abs(pn - PAPER_VALUES["p_nash"]) < 5e-4
        and abs(pm - PAPER_VALUES["p_monopoly"]) < 5e-4
        and abs(kappa - PAPER_VALUES["kappa_15"]) < 1.0
        and all(abs(v - t) < 5e-4 for v, t in gains)
    )
    return (
        ok,
        f"pN={pn:.4f} pM={pm:.4f} κ={kappa:.2f} grim prior gains={[round(v, 4) for v, _ in gains]}",
    )


def _market_optimality():
    g = calvano_game(m=15, c=(1.0, 1.05))
    a, c, a0, mu = np.array([2.0, 2.0]), np.array([1.0, 1.05]), 0.0, 0.25
    pn = np.array(g.benchmarks.nash_action)
    res = []
    for i in (0, 1):
        grid = np.linspace(pn[i] - 0.05, pn[i] + 0.05, 20001)
        p = np.tile(pn, (len(grid), 1))
        p[:, i] = grid
        res.append(abs(grid[np.argmax(logit_profits(p, a, c, a0, mu)[:, i])] - pn[i]))
    pm = np.array(g.benchmarks.collusive_action)
    opt = minimize(
        lambda p: -logit_profits(p, a, c, a0, mu).sum(),
        x0=pm + 0.1,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 5000},
    )
    ok = max(res) <= 1e-5 and np.abs(opt.x - pm).max() < 1e-5
    return (
        ok,
        f"Nash grid-search deviation {max(res):.1e}; joint optimum error {np.abs(opt.x - pm).max():.1e}",
    )


def _exp3_floor():
    g = calvano_game(m=15)
    g0, _ = grim_trigger(g)
    cfg = Exp3Config()
    pol, _ = train_exp3_vs_fixed(g, 1, g0, cfg, periods=20_000, seed=0)
    floor = cfg.gamma / 15
    return float(
        pol.min()
    ) >= floor - 1e-12, f"min executed probability {pol.min():.5f} ≥ γ/m = {floor:.5f}"


def _kernel_parity():
    if not NUMBA_AVAILABLE:
        return True, True, "numba not installed; parity check skipped"
    g = calvano_game(m=7)
    cfg = (QLearningConfig(beta=2e-5), QLearningConfig(beta=2e-5))
    outs = []
    for use in (False, True):
        st = new_state(g, cfg, 0)
        run_qlearning(g, st, cfg, periods=30_000, rng=np.random.default_rng(1), use_numba=use)
        outs.append((st.q[0].copy(), st.q[1].copy(), st.state))
    same = (
        np.array_equal(outs[0][0], outs[1][0])
        and np.array_equal(outs[0][1], outs[1][1])
        and outs[0][2] == outs[1][2]
    )
    return (
        same,
        "interpreted and compiled kernels give identical Q-tables" if same else "kernels differ",
    )


def _calibration():
    g = calvano_game(m=15)
    g0, g1 = grim_trigger(g)
    eps = calibrate_epsilon(g, 0, g0, g1, 0.015)
    rival = epsilon_soften(g1, eps, 15)
    hit = exploitability(g, 0, g0, rival)
    greedy_gain = exploitability(g, 0, g0, mode_policy(rival))
    ok = abs(hit - 0.015) < 1e-8 and greedy_gain == 0.0
    return ok, f"ε={eps:.6f} gives exact gain {hit:.8f}; greedy projection gain {greedy_gain:.1e}"


def _tie_verdict():
    # Every rule gives gain 0, yet Proposition 2's enclosure is [0, 2]: the diagnostic must
    # not report that the verdict depends on the rule.
    g = prisoners_dilemma(discount=0.05)
    S = g.n_states
    pol = np.ones(S, dtype=np.int64)
    tr = tie_range(g, 0, pol, np.ones((S, 2), dtype=bool))
    lo, hi = tr.mean_range()
    worst = max(float(e.mean()) for e in tr.witness_eta)
    ok = (
        abs(hi - 2.0) < 1e-9
        and worst == 0.0
        and tr.exhaustive
        and tr.verdict(0.025) == "always_below"
        and not tr.verdict_depends_on_rule(0.025)
    )
    return ok, (
        f"enclosure [{lo:.0f}, {hi:.0f}], all {len(tr.witness_rules)} rules give gain {worst:.0f}, "
        f"verdict {tr.verdict(0.025)}"
    )


def _shared(quick: bool):
    rng = np.random.default_rng(11)
    viol, ratios = 0.0, []
    for seed in range(8 if quick else 30):
        m = int(rng.integers(2, 4))
        g = random_game(m, seed=seed, discount=(0.5, 0.95)[seed % 2])
        S = g.n_states
        pol = rng.integers(0, m, S)
        center = rng.dirichlet(np.ones(m), S)
        rad = 0.05 + 0.3 * rng.random()
        lo, hi = np.clip(center - rad, 0, 1), np.clip(center + rad, 0, 1)
        s_lo, s_hi = robust_bounds(g, 1, pol, lo, hi)
        a_lo, a_hi = shared_bounds(g, 1, pol, lo, hi)
        viol = max(viol, float((s_lo - a_lo).max()), float((a_hi - s_hi).max()))
        for _ in range(40):
            t = rng.random((S, 1))
            sig = np.clip((1 - t) * center + t * np.where(rng.random((S, m)) < 0.5, lo, hi), lo, hi)
            sig /= sig.sum(axis=1, keepdims=True)
            if np.any(sig < lo - 1e-12) or np.any(sig > hi + 1e-12):
                continue
            eta = deviation_gain(g, 1, pol, sig)
            viol = max(viol, float((a_lo - eta).max()), float((eta - a_hi).max()))
        ratios.append(float((a_hi - a_lo).mean() / max((s_hi - s_lo).mean(), 1e-12)))
    return viol <= 1e-9, (
        f"largest violation {max(viol, 0.0):.1e}; mean width {np.mean(ratios):.2f} of the "
        "separate-value bound"
    )


def run_selfcheck(quick: bool = False) -> list[Check]:
    checks = [
        ("C1 best response = brute-force enumeration (3^9 policies)", _bruteforce),
        ("C2 grim trigger has exactly zero gain", _grim),
        ("C3 Proposition 2 bounds hold for every tie rule", lambda: _tie_range(quick)),
        ("C4 robust bounds are valid and collapse at zero width", _robust),
        ("C5 Proposition 5 closed form = paper Table 8", _closed_form),
        ("C6 pN, pM, κ and grim prior-only gains = paper", _paper_constants),
        ("C7 Nash and joint-profit prices are optimal", _market_optimality),
        ("C8 EXP3 keeps its floor on every price", _exp3_floor),
        ("C9 compiled and interpreted kernels agree", _kernel_parity),
        ("C10 calibrated rival hits its target; greedy projection has gain 0", _calibration),
        ("C11 tie verdict needs witnesses (prisoner's dilemma, δ = 0.05)", _tie_verdict),
        ("C12 shared-rival bounds are valid and never wider", lambda: _shared(quick)),
    ]
    return [_timed(name, fn) for name, fn in checks]
