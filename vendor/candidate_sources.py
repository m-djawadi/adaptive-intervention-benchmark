"""Does the frozen audit's error depend on how the candidate policy was chosen, and on the horizon?

The paper's Claim 1 plays the deviation a frozen-policy audit recommends, firm 1's exact best
response to the rival's frozen greedy policy, against a rival that keeps learning. That deviation
is selected on the frozen forecast, so the frozen forecast is optimistic for it by construction
(the optimizer's curse). This script gives firm 1 candidate policies chosen in other ways and
measures each forecast's error by candidate source and by horizon, with everything else as in
the paper's live test (Table 2).

Candidate sources, per session (study "sources"):
  audit              firm 1's exact best response to the frozen rival (the paper's deviation)
  audit-1state       the learned policy with the audit's price at one state: the first state of
                     the audit's frozen path where the two differ (a small, selected change)
  random             the learned policy with K = S/9 states re-priced at random, always including
                     the state play resumes from, with a different price there (no selection)
  best-frozen-N      of the first N such random candidates, the one with the highest frozen forecast
  best-follower-N    of the same N candidates, the one with the highest follower forecast
  follower-search    local search from best-follower-100 that keeps any one-state change raising
                     the follower forecast (a policy optimized for a best-responding rival)
  population-br      firm 1's exact best response to the average policy of 100 rivals from other
                     sessions (chosen before the rival is known; the same for every session)
  sandbox            firm 1's greedy policy after both firms keep learning from the session's
                     tables for 2M periods in a simulator (rule "continues, eps0 = 0.1", own seed)
  match, undercut    charge the rival's last price, or one step below it
  const-low, const-high   the first grid price above the Nash price, the last below the monopoly price

Study "adaptation" plays audit, random and best-frozen-100 against a grid of live rivals that
differ in learning rate, in a delay before they start adapting, and in how often they refresh
the policy they act on (see ADAPTATION_GRID).

Every candidate of a session faces the same live rival with the same seed: the paper's six Table 2
rules with the paper's seeds in study "sources". Each rule has one control leg (firm 1 keeps its
learned policy) shared by all candidates, so for the audit candidate the rows equal the paper's
Table 2 rows (checked on the first sessions), and a second control leg run with the deviation
leg's seed (``*_crn`` columns). Firm 1's profit is recorded over the first 10, 100, ..., 2M
periods and discounted, and the frozen and follower forecasts are computed for the same windows
along the deterministic paths they assume, so forecast and realized gain use one definition.

Markets: m15 and m25 (the paper's, one period of memory) and shocks (two observed demand
states, :mod:`counterplay.shocks`).

Usage (from the repository root; a 15-price session takes about 20 s on one core):
    python experiments/candidate_sources.py --seeds 0-99 --workers 2 --out artifacts/cs_m15_0-99
    python experiments/candidate_sources.py --seeds 100-999 --workers 32 --out artifacts/cs_m15_100-999
    python experiments/candidate_sources.py --summarize artifacts/cs_m15_100-999
A run can be stopped and started again with the same --out: sessions already written are skipped.
With --shard I/N a job runs every N-th session of --seeds, starting at the I-th, so N jobs (for
example a scheduler's array) can each write their own --out; --summarize merges the folders.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from counterplay.memory import (
    best_response,
    cycle_gain,
    memory_market,
    rival_at_best_response,
    tabular_rows,
    train_tabular,
)
from counterplay.memory._tabular import get_memory_kernel
from counterplay.paper.claim1 import ARMS, TABLE2_ARMS
from counterplay.paper.core import greedy
from counterplay.paper.market import PAPER_DEFAULTS

T, TAIL = 2_000_000, 200_000
EDGES = np.array([10, 100, 1_000, 10_000, 100_000, 1_000_000, 2_000_000], dtype=np.int64)
HORIZONS = [f"w{n}" for n in ("10", "100", "1k", "10k", "100k", "1M", "2M")] + ["tail", "disc"]
N_DRAWS = 100  # random candidates drawn per session
SELECT = (10, 100)  # best-of-N selection levels
DRAW_TAG = 20261124  # second word of the random candidates' seed
SEARCH_BUDGET = 1500  # follower forecasts evaluated by follower-search
SEARCH_EXTRA = 20  # random states added to the path states searched in each pass
POOL_FIRST, POOL_SIZE = 2_000_000_000, 100  # training seeds of the population's rivals
SANDBOX_TAG, SANDBOX_RULE = 97, "warm-exp-0.1"  # sandbox seed: seed * 100,003 + 97
CHECK_SEEDS = 2  # sessions on which the audit rows are checked against the paper's Table 2 rows
SOURCES = (
    ["audit", "audit-1state", "random"]
    + [f"best-frozen-{n}" for n in SELECT]
    + [f"best-follower-{n}" for n in SELECT]
    + [
        "follower-search",
        "population-br",
        "sandbox",
        "match",
        "undercut",
        "const-low",
        "const-high",
    ]
)
ADAPTATION_SOURCES = ["audit", "random", "best-frozen-100"]


# --------------------------------------------------------------------------------------- rules
@dataclass(frozen=True)
class Rule:
    """A live rival: one of the paper's rules, optionally slowed down (see live_rival_kx)."""

    name: str
    start: str  # "warm": the converged table; "fresh": the initial one
    explore: int  # 0 Calvano's schedule, 1 slow decay, 2 count-based (never-ending)
    step: int  # 0 constant step, 1 Robbins-Monro
    eps0: float
    pw: float
    alpha: float
    delay: int  # periods before the rival starts adapting
    refresh: int  # the policy it acts on is refreshed every `refresh` periods
    index: int  # live-test seed: seed * 100,003 + 10 * index + leg

    def describe(self) -> dict:
        return dict(
            rule=self.name, alpha=self.alpha, eps0=self.eps0, delay=self.delay, refresh=self.refresh
        )


def table2_rules() -> list[Rule]:
    order = list(ARMS)
    return [
        Rule(
            name,
            *ARMS[name],
            alpha=PAPER_DEFAULTS["alpha"],
            delay=0,
            refresh=1,
            index=order.index(name),
        )
        for name in TABLE2_ARMS
    ]


ADAPTATION_GRID = dict(
    alpha=(0.05, 0.15, 0.5), eps0=(0.0, 0.1), delay=(0, 100_000), refresh=(1, 10_000)
)


def adaptation_rules() -> list[Rule]:
    """The rule "continues" with its learning rate, exploration, delay and refresh period varied."""
    rules, j = [], 0
    for alpha in ADAPTATION_GRID["alpha"]:
        for eps0 in ADAPTATION_GRID["eps0"]:
            for delay in ADAPTATION_GRID["delay"]:
                for refresh in ADAPTATION_GRID["refresh"]:
                    name = f"a{alpha:g}-e{eps0:g}-d{delay // 1000}k-r{refresh}"
                    rules.append(Rule(name, "warm", 0, 0, eps0, 0.0, alpha, delay, refresh, 10 + j))
                    j += 1
    return rules


STUDIES = {
    "sources": dict(rules=table2_rules, sources=SOURCES),
    "adaptation": dict(rules=adaptation_rules, sources=ADAPTATION_SOURCES),
}


# -------------------------------------------------------------------------------------- market
@dataclass
class Session:
    g1: np.ndarray
    g2: np.ndarray
    s0: int
    q: tuple
    q_initial: tuple
    converged: bool
    raw: object = field(default=None, repr=False)


class TabularMarket:
    """The paper's market with one period of memory, and everything the study asks of a market."""

    def __init__(self, m: int = 15):
        self.mm = mm = memory_market(m, k=1)
        self.name = f"m{m}"
        self.m, self.S, self.delta = mm.m, mm.S, mm.delta
        b = mm.game.benchmarks
        self.nash0 = float(b.nash_profit[0])
        self.gap0 = float(b.collusive_profit[0] - b.nash_profit[0])
        p = mm.prices
        self.const_low = int(np.argmax(p > b.nash_action[0]))
        self.const_high = int(np.where(p < b.collusive_action[0])[0].max())
        self.last_rival = (mm.last_pair % mm.m).astype(np.int64)
        self.K = max(2, round(self.S / 9))
        # next state for (s, a1, a2), for best responses to a randomizing rival
        a1 = np.arange(self.m)[None, :, None]
        a2 = np.arange(self.m)[None, None, :]
        self.NS3 = (a1 * self.m + a2) * mm.P + mm.base[:, None, None]

    # training and exact oracles
    def train(self, seed: int) -> Session:
        sess = train_tabular(self.mm, seed)
        return Session(
            g1=np.asarray(sess.greedy[0], np.int64), g2=np.asarray(sess.greedy[1], np.int64),
            s0=int(sess.state), q=sess.q, q_initial=sess.q_initial, converged=bool(sess.converged), raw=sess,
        )  # fmt: skip

    def br(self, focal: int, g) -> np.ndarray:
        return best_response(self.mm, focal, g)[0]

    def br_mixed(self, prob: np.ndarray, tol: float = 1e-11) -> np.ndarray:
        """Firm 1's exact best response to a rival that plays price b in state s w.p. prob[s, b]."""
        R = np.einsum("sb,ab->sa", prob, self.mm.PI1)
        V = np.zeros(self.S)
        for _ in range(100_000):
            Q = R + self.delta * np.einsum("sb,sab->sa", prob, V[self.NS3])
            Vn = Q.max(1)
            if np.abs(Vn - V).max() < tol:
                V = Vn
                break
            V = Vn
        Q = R + self.delta * np.einsum("sb,sab->sa", prob, V[self.NS3])
        return Q.argmax(1).astype(np.int64)

    def long_run(self, g1, g2, s0: int) -> float:
        return cycle_gain(self.mm, g1, g2, s0)[0]

    def profile(self, g1, g2, s0: int) -> tuple[np.ndarray, float]:
        """Firm 1's total profit over the first EDGES periods of deterministic play, and discounted."""
        mm, seen, path, s = self.mm, {}, [], int(s0)
        while s not in seen:
            seen[s] = len(path)
            path.append(s)
            s = mm.next_state(s, g1[s], g2[s])
        pay = np.array([mm.PI1[g1[x], g2[x]] for x in path])
        pre, cyc = pay[: seen[s]], pay[seen[s] :]
        return _profile_from_cycle(pre, cyc, self.delta)

    def frozen_path_changes(self, h, g1, g2, s0: int) -> bool:
        """Whether ``h`` differs from ``g1`` on a state that frozen play of ``(h, g2)`` visits."""
        seen, s = set(), int(s0)
        while s not in seen:
            seen.add(s)
            if h[s] != g1[s]:
                return True
            s = self.mm.next_state(s, h[s], g2[s])
        return False

    def path_states(self, h, g, s0: int) -> list[int]:
        seen, s = [], int(s0)
        while s not in seen:
            seen.append(s)
            s = self.mm.next_state(s, h[s], g[s])
        return seen

    def first_difference_on_path(self, h, g1, g2, s0: int) -> int | None:
        for s in self.path_states(h, g2, s0):
            if h[s] != g1[s]:
                return s
        return None

    def rival_at_br(self, g_final, h, s_final: int) -> bool:
        return bool(rival_at_best_response(self.mm, g_final, h, s_final))

    # learning runs
    def live(self, sess: Session, rule: Rule, seed: int, leg: int, h) -> dict:
        kernel = get_memory_kernel("live_rival_kx")
        Q = (sess.q[1] if rule.start == "warm" else sess.q_initial[1]).copy()
        cum = np.zeros(len(EDGES))
        mm = self.mm
        u1, _u2, sf, _n, _last, _nt, disc = kernel(
            int(seed) * 100_003 + 10 * rule.index + leg, Q, np.ascontiguousarray(h, dtype=np.int64),
            rule.alpha, mm.delta, float(rule.eps0), float(PAPER_DEFAULTS["beta"]), int(rule.explore),
            int(rule.step), float(rule.pw), mm.PI1, mm.PI2, mm.m, mm.P, mm.S, sess.s0, T, TAIL,
            int(rule.delay), int(rule.refresh), EDGES, cum,
        )  # fmt: skip
        return dict(
            tail=float((u1 - self.nash0) / self.gap0),
            cum=cum,
            disc=float(disc),
            s_final=int(sf),
            Q=Q,
        )

    def sandbox(self, sess: Session, seed: int) -> np.ndarray:
        _start, _explore, _step, eps0, _pw = ARMS[SANDBOX_RULE]
        Q1, Q2 = sess.q[0].copy(), sess.q[1].copy()
        mm = self.mm
        get_memory_kernel("co_learn_k")(
            int(seed) * 100_003 + SANDBOX_TAG, Q1, Q2, PAPER_DEFAULTS["alpha"], mm.delta, float(eps0),
            float(PAPER_DEFAULTS["beta"]), mm.PI1, mm.PI2, mm.m, mm.P, mm.S, sess.s0, T,
        )  # fmt: skip
        return greedy(Q1)

    def table2_check(self, seed: int, sess: Session, rules: list[Rule]) -> dict:
        names = [r.name for r in rules if r.name in TABLE2_ARMS]
        return {r["arm"]: r for r in tabular_rows(self.mm, seed, arms=names, session=sess.raw)}


class GameMarket(TabularMarket):
    """A non-pricing domain (:mod:`counterplay.domains`) with one period of memory.

    Everything but the construction is :class:`TabularMarket`: the training loop, the live
    kernels and the exact audits are generic over the stage game. Actions are ordered from most
    aggressive to most accommodating, so ``match`` is tit for tat and ``undercut`` moves one step
    more aggressive than the rival's last action.
    """

    def __init__(self, name: str):
        from counterplay.domains import CONST_ACTIONS, make_domain
        from counterplay.memory import MemoryMarket

        self.mm = mm = MemoryMarket(game=make_domain(name), k=1)
        self.name = name
        self.m, self.S, self.delta = mm.m, mm.S, mm.delta
        b = mm.game.benchmarks
        self.nash0 = float(b.nash_profit[0])
        self.gap0 = float(b.collusive_profit[0] - b.nash_profit[0])
        self.const_low, self.const_high = CONST_ACTIONS[name]
        self.last_rival = (mm.last_pair % mm.m).astype(np.int64)
        self.K = max(2, round(self.S / 9))
        a1 = np.arange(self.m)[None, :, None]
        a2 = np.arange(self.m)[None, None, :]
        self.NS3 = (a1 * self.m + a2) * mm.P + mm.base[:, None, None]


def _profile_from_cycle(pre: np.ndarray, cyc: np.ndarray, delta: float) -> tuple[np.ndarray, float]:
    L0, C = len(pre), len(cyc)
    cpre = np.concatenate([[0.0], np.cumsum(pre)])
    ccyc = np.concatenate([[0.0], np.cumsum(cyc)])
    cum = np.empty(len(EDGES))
    for j, n in enumerate(EDGES):
        if n <= L0:
            cum[j] = cpre[n]
        else:
            q, rem = divmod(int(n) - L0, C)
            cum[j] = cpre[L0] + q * ccyc[C] + ccyc[rem]
    disc = float(np.sum(pre * delta ** np.arange(L0)))
    disc += delta**L0 * float(np.sum(cyc * delta ** np.arange(C))) / (1 - delta**C)
    return cum, disc


def make_market(name: str):
    if name in ("m15", "m25"):
        return TabularMarket(int(name[1:]))
    if name == "shocks":
        from counterplay.shocks import ShockMarket

        return ShockMarket()
    from counterplay.domains import GAMES

    if name in GAMES:
        return GameMarket(name)
    raise ValueError(f"unknown market {name!r}")


# ------------------------------------------------------------------------------------ forecasts
class Forecaster:
    """Frozen and follower forecasts of firm 1's gain from switching from g1 to h.

    ``__call__`` gives the long-run gains (the paper's: cycle averages); ``horizons`` gives the
    gains over the windows of EDGES and discounted, along the same deterministic paths.
    """

    def __init__(self, market, g1, g2, s0):
        self.market, self.g1, self.g2, self.s0 = market, g1, g2, s0
        b1 = market.br(1, g1)
        self.keep = market.long_run(g1, g2, s0)
        self.follow_ctl = market.long_run(g1, b1, s0)
        self.prof_keep = market.profile(g1, g2, s0)
        self.prof_follow_ctl = market.profile(g1, b1, s0)

    def __call__(self, h):
        mk = self.market
        frozen = mk.long_run(h, self.g2, self.s0) - self.keep
        follower = mk.long_run(h, mk.br(1, h), self.s0) - self.follow_ctl
        return frozen, follower

    def follower(self, h) -> float:
        mk = self.market
        return mk.long_run(h, mk.br(1, h), self.s0) - self.follow_ctl

    def horizons(self, h) -> dict:
        mk = self.market
        out = {}
        for name, g, ref in (
            ("frozen", self.g2, self.prof_keep),
            ("follower", mk.br(1, h), self.prof_follow_ctl),
        ):
            cum, disc = mk.profile(h, g, self.s0)
            out[name] = _gains(cum - ref[0], disc - ref[1], mk)
        return out


def _gains(dcum: np.ndarray, ddisc: float, mk) -> dict:
    """Gains in Δ per period over each window of EDGES, and discounted."""
    g = {HORIZONS[j]: float(dcum[j] / (EDGES[j] * mk.gap0)) for j in range(len(EDGES))}
    g["disc"] = float((1 - mk.delta) * ddisc / mk.gap0)
    return g


# ------------------------------------------------------------------------------------ candidates
def random_draws(mk, g1, s0: int, seed: int, n: int = N_DRAWS):
    """The random candidates of a session: K states re-priced, always including s0."""
    m, S, K = mk.m, mk.S, mk.K
    rng = np.random.default_rng([int(seed), DRAW_TAG])
    others = np.array([x for x in range(S) if x != s0])
    draws = []
    for _ in range(n):
        h = np.array(g1, dtype=np.int64)
        idx = rng.choice(others, K - 1, replace=False)
        h[idx] = rng.integers(0, m, K - 1)
        h[s0] = (g1[s0] + rng.integers(1, m)) % m  # a different price where play resumes
        draws.append(h)
    return draws


def follower_search(mk, fc: Forecaster, h0, g2, s0: int, seed: int) -> tuple[np.ndarray, int]:
    """First-improvement local search over one-state price changes on the follower forecast."""
    rng = np.random.default_rng([int(seed), DRAW_TAG, 1])
    h, best, evals = np.array(h0, dtype=np.int64), fc.follower(h0), 0
    improved = True
    while improved and evals < SEARCH_BUDGET:
        improved = False
        states = set(mk.path_states(h, mk.br(1, h), s0)) | set(mk.path_states(h, g2, s0))
        states |= set(rng.choice(mk.S, min(SEARCH_EXTRA, mk.S), replace=False).tolist())
        for s in rng.permutation(sorted(states)):
            for a in rng.permutation(mk.m):
                if a == h[s]:
                    continue
                h2 = h.copy()
                h2[s] = a
                v = fc.follower(h2)
                evals += 1
                if v > best + 1e-12:
                    h, best, improved = h2, v, True
                    break
                if evals >= SEARCH_BUDGET:
                    break
            if improved or evals >= SEARCH_BUDGET:
                break
    return h, evals


def population_candidate(mk, pool_g2: list[np.ndarray]) -> np.ndarray:
    """Firm 1's best response to the state-wise average of the pool's rival policies."""
    prob = np.zeros((mk.S, mk.m))
    for g in pool_g2:
        prob[np.arange(mk.S), g] += 1.0 / len(pool_g2)
    return mk.br_mixed(prob)


def candidate_set(mk, sess: Session, seed: int, fc: Forecaster, sources, population=None):
    """The session's candidates (only those in ``sources``), which draw each picked, and the draws' forecasts."""
    g1, g2, s0 = sess.g1, sess.g2, sess.s0
    cands: dict[str, np.ndarray] = {}
    picked: dict[str, int] = {}
    audit = mk.br(0, g2)
    if "audit" in sources:
        cands["audit"] = audit
    if "audit-1state" in sources:
        h = np.array(g1, dtype=np.int64)
        s_star = mk.first_difference_on_path(audit, g1, g2, s0)
        if s_star is not None:
            h[s_star] = audit[s_star]
        cands["audit-1state"] = h
    need_draws = any(
        s == "random" or s.startswith("best-") or s == "follower-search" for s in sources
    )
    draws_fc = dict(frozen=[], follower=[])
    if need_draws:
        draws = random_draws(mk, g1, s0, seed)
        need_follower = any(
            s.startswith("best-follower") or s == "follower-search" for s in sources
        )
        for h in draws:
            if need_follower:
                f_frozen, f_follow = fc(h)
            else:
                f_frozen, f_follow = mk.long_run(h, g2, s0) - fc.keep, float("nan")
            draws_fc["frozen"].append(f_frozen)
            draws_fc["follower"].append(f_follow)
        picked["random"] = 0
        for n in SELECT:
            picked[f"best-frozen-{n}"] = int(np.argmax(draws_fc["frozen"][:n]))
            if need_follower:
                picked[f"best-follower-{n}"] = int(np.argmax(draws_fc["follower"][:n]))
        for src, i in picked.items():
            if src in sources:
                cands[src] = draws[i]
        if "follower-search" in sources:
            h, evals = follower_search(
                mk, fc, draws[picked[f"best-follower-{SELECT[-1]}"]], g2, s0, seed
            )
            cands["follower-search"] = h
            picked["follower-search-evals"] = evals
    if "population-br" in sources:
        if population is None:
            raise ValueError("population-br needs the population candidate")
        cands["population-br"] = np.asarray(population, dtype=np.int64)
    if "sandbox" in sources:
        cands["sandbox"] = mk.sandbox(sess, seed)
    if "match" in sources:
        cands["match"] = mk.last_rival.copy()
    if "undercut" in sources:
        cands["undercut"] = np.maximum(mk.last_rival - 1, 0)
    if "const-low" in sources:
        cands["const-low"] = np.full(mk.S, mk.const_low, dtype=np.int64)
    if "const-high" in sources:
        cands["const-high"] = np.full(mk.S, mk.const_high, dtype=np.int64)
    return {s: cands[s] for s in sources}, picked, draws_fc


# ------------------------------------------------------------------------------------- sessions
def run_session(task: dict) -> dict:
    t0 = time.time()
    seed, study = int(task["seed"]), task["study"]
    mk = make_market(task["market"])
    rules = STUDIES[study]["rules"]()
    sources = STUDIES[study]["sources"]
    sess = mk.train(seed)
    fc = Forecaster(mk, sess.g1, sess.g2, sess.s0)
    cands, picked, draws_fc = candidate_set(mk, sess, seed, fc, sources, task.get("population"))
    pred = {src: fc(h) for src, h in cands.items()}
    hor = {src: fc.horizons(h) for src, h in cands.items()}

    rows = []
    for rule in rules:
        ctl = mk.live(sess, rule, seed, 1, sess.g1)
        ctl_crn = mk.live(sess, rule, seed, 0, sess.g1)
        for src in sources:
            h = cands[src]
            dev = mk.live(sess, rule, seed, 0, h)
            realized_h = _gains(dev["cum"] - ctl["cum"], dev["disc"] - ctl["disc"], mk)
            realized_crn_h = _gains(dev["cum"] - ctl_crn["cum"], dev["disc"] - ctl_crn["disc"], mk)
            realized_h["tail"] = dev["tail"] - ctl["tail"]
            realized_crn_h["tail"] = dev["tail"] - ctl_crn["tail"]
            fz_h, fl_h = dict(hor[src]["frozen"]), dict(hor[src]["follower"])
            fz_h["tail"], fl_h["tail"] = float(pred[src][0]), float(pred[src][1])
            rows.append(dict(
                market=mk.name, study=study, seed=seed, source=src, converged=sess.converged, **rule.describe(),
                frozen=float(pred[src][0]), follower=float(pred[src][1]),
                realized=realized_h["tail"], realized_crn=realized_crn_h["tail"],
                tail_dev=dev["tail"], tail_ctl=ctl["tail"], tail_ctl_crn=ctl_crn["tail"],
                frozen_h=fz_h, follower_h=fl_h, realized_h=realized_h, realized_crn_h=realized_crn_h,
                frozen_path_changes=mk.frozen_path_changes(h, sess.g1, sess.g2, sess.s0),
                states_changed=int(np.sum(h != sess.g1)), draw=picked.get(src, -1),
                rival_br_dev=mk.rival_at_br(greedy(dev["Q"]), h, dev["s_final"]),
            ))  # fmt: skip
    checks = []
    if seed < CHECK_SEEDS and study == "sources" and type(mk) is TabularMarket:  # noqa: E721 - the audit check needs the pricing market
        ref = mk.table2_check(seed, sess, rules)
        for r in rows:
            if r["source"] == "audit" and r["rule"] in ref:
                a = ref[r["rule"]]
                ok = (r["frozen"] == a["frozen_pred"] and r["follower"] == a["follower_pred"]
                      and r["realized"] == a["realized"] and float(r["rival_br_dev"]) == a["rival_br_dev"])  # fmt: skip
                checks.append(
                    [
                        f"{mk.name} seed {seed} {r['rule']}: audit row equals the paper's Table 2 row",
                        bool(ok),
                    ]
                )
    return dict(
        seed=seed, rows=rows, checks=checks, seconds=time.time() - t0,
        draws=dict(seed=seed, converged=sess.converged, search_evals=picked.get("follower-search-evals"), **draws_fc),
    )  # fmt: skip


def train_pool_rival(args) -> list[int]:
    market, seed = args
    return make_market(market).train(seed).g2.tolist()


# ----------------------------------------------------------------------------------- summaries
def load(folder: Path, name: str = "rows.jsonl") -> list[dict]:
    with open(folder / name) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_rows(folders) -> list[dict]:
    folders = [Path(folders)] if isinstance(folders, (str, Path)) else [Path(f) for f in folders]
    merged: dict[tuple, dict] = {}
    for folder in folders:
        for r in load(folder):
            merged[(r.get("market", "m15"), r["seed"], r["rule"], r["source"])] = r
    return list(merged.values())


def _other_half(rows, key, fn):
    """``fn`` of the rows of the other half of the sessions (seed parity), per ``key``."""
    out, groups = {}, {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    for k, rs in groups.items():
        for parity in (0, 1):
            out[(k, parity)] = fn([x for x in rs if x["seed"] % 2 != parity])
    return out


def add_benchmarks(rows: list[dict], target: str = "realized") -> None:
    """Add the cross-fitted median and calibrated-follower forecasts to each row.

    median_same:  median realized gain of the other half of the sessions, same source and rule
    median_audit: the same median taken from the audit candidate (what an auditor has on file)
    calibrated:   a + b * follower, fitted on the audit candidate's other half, same rule
    """
    med_same = _other_half(rows, lambda r: (r["source"], r["rule"]),
                           lambda rs: float(np.median([x[target] for x in rs])) if rs else 0.0)  # fmt: skip
    audit = [r for r in rows if r["source"] == "audit"]
    med_audit = _other_half(audit, lambda r: r["rule"],
                            lambda rs: float(np.median([x[target] for x in rs])) if rs else 0.0)  # fmt: skip

    def fit(rs):
        if len(rs) < 3:
            return (0.0, 1.0)
        x = np.array([r["follower"] for r in rs])
        y = np.array([r[target] for r in rs])
        b = float(np.cov(x, y, bias=True)[0, 1] / x.var()) if x.var() > 0 else 0.0
        return (float(y.mean() - b * x.mean()), b)

    cal = _other_half(audit, lambda r: r["rule"], fit)
    for r in rows:
        p = r["seed"] % 2
        r["median_same"] = med_same[((r["source"], r["rule"]), p)]
        r["median_audit"] = med_audit.get((r["rule"], p), 0.0)
        a, b = cal.get((r["rule"], p), (0.0, 1.0))
        r["calibrated"] = a + b * r["follower"]


FORECASTS = ("frozen", "follower", "median_audit", "calibrated", "median_same")
SHORT = {"frozen": "frozen", "follower": "follower", "median_audit": "med(audit)",
         "calibrated": "calibrated", "median_same": "med(own)"}  # fmt: skip


def boot_mean(values: np.ndarray, seeds: np.ndarray, reps: int = 2000, rng_seed: int = 0):
    """Mean over sessions, a 95% interval from resampling whole sessions, and the resampled means' SD."""
    uniq, inv = np.unique(seeds, return_inverse=True)
    per = np.bincount(inv, weights=values) / np.bincount(inv)
    rng = np.random.default_rng(rng_seed)
    bs = per[rng.integers(0, len(per), size=(reps, len(per)))].mean(axis=1)
    return (
        float(per.mean()),
        float(np.percentile(bs, 2.5)),
        float(np.percentile(bs, 97.5)),
        float(bs.std()),
    )


def source_stats(rs: list[dict], target: str = "realized") -> dict:
    sd = np.array([r["seed"] for r in rs])
    re = np.array([r[target] for r in rs])
    best = np.maximum(re, 0.0)
    out = dict(n=len(rs), sessions=len(set(sd.tolist())), realized=boot_mean(re, sd),
               path_changes=float(np.mean([r["frozen_path_changes"] for r in rs])),
               rival_br=float(np.mean([r["rival_br_dev"] for r in rs])))  # fmt: skip
    for f in FORECASTS:
        fcst = np.array([r[f] for r in rs])
        out[f] = dict(
            mean=boot_mean(fcst, sd),
            bias=boot_mean(fcst - re, sd),
            mae=float(np.abs(fcst - re).mean()),
            regret=float(np.mean(best - np.where(fcst > 0, re, 0.0))),
            decision=float(np.mean((fcst > 0) == (re > 0))),
        )
    return out


def horizon_stats(rs: list[dict], target: str = "realized") -> dict:
    """Bias and sign agreement of the frozen and follower forecasts over each horizon."""
    sd = np.array([r["seed"] for r in rs])
    key = "realized_h" if target == "realized" else "realized_crn_h"
    out = {}
    for hz in HORIZONS:
        re = np.array([r[key][hz] for r in rs])
        d = dict(realized=boot_mean(re, sd))
        for f in ("frozen", "follower"):
            fc = np.array([r[f"{f}_h"][hz] for r in rs])
            d[f] = dict(mean=boot_mean(fc, sd), bias=boot_mean(fc - re, sd), mae=float(np.abs(fc - re).mean()),
                        sign=float(np.mean((fc > 0) == (re > 0))))  # fmt: skip
        out[hz] = d
    return out


def horizon_contrast(
    rows: list[dict], source: str, f: str, h_a: str, h_b: str, target: str = "realized"
) -> dict:
    """Forecast ``f`` on ``source``: bias over horizon ``h_a`` minus bias over ``h_b``, and the same for the
    share of rows where the forecast has the realized gain's sign; paired by row, intervals over sessions."""
    key = "realized_h" if target == "realized" else "realized_crn_h"
    rs = [r for r in rows if r["source"] == source]
    sd = np.array([r["seed"] for r in rs])
    bias = np.array(
        [(r[f"{f}_h"][h_a] - r[key][h_a]) - (r[f"{f}_h"][h_b] - r[key][h_b]) for r in rs]
    )
    sign = np.array([float((r[f"{f}_h"][h_a] > 0) == (r[key][h_a] > 0)) - float((r[f"{f}_h"][h_b] > 0) == (r[key][h_b] > 0))
                     for r in rs])  # fmt: skip
    return dict(bias=boot_mean(bias, sd), sign=boot_mean(sign, sd))


def paired_bias_difference(
    rows: list[dict], f: str, a: str, b: str, target: str = "realized", rules=None
):
    """Bias of forecast ``f`` on source ``a`` minus its bias on source ``b``, paired by session and rule.

    Both sources share the session's control leg, so the control cancels: the difference is
    ``(f_a - f_b) - (tail_dev_a - tail_dev_b)``.
    """
    idx = {(r["seed"], r["rule"], r["source"]): r for r in rows}
    d, sd, rl = [], [], []
    for (seed, rule, s), r in idx.items():
        other = idx.get((seed, rule, b))
        if s != a or other is None:
            continue
        d.append((r[f] - r[target]) - (other[f] - other[target]))
        sd.append(seed)
        rl.append(rule)
    if not d:
        return None
    d, sd, rl = np.array(d), np.array(sd), np.array(rl)
    return dict(
        pooled=boot_mean(d, sd),
        by_rule={rule: float(d[rl == rule].mean()) for rule in sorted(set(rl))},
    )


SELECTION_PAIRS = (
    [("frozen", f"best-frozen-{n}", "random") for n in SELECT]
    + [("frozen", "audit-1state", "random"), ("frozen", "audit", "random")]
    + [("follower", f"best-follower-{n}", "random") for n in SELECT]
    + [("follower", "follower-search", "random")]
)
# Stronger selection, more optimism: each candidate against the next weaker selection.
ORDERINGS = [
    ("frozen", "best-frozen-100", "best-frozen-10"),
    ("frozen", "audit", "best-frozen-100"),
    ("follower", "best-follower-100", "best-follower-10"),
    ("follower", "follower-search", "best-follower-100"),
]
UNSELECTED = ("random", "match", "undercut", "const-low", "const-high")
TEACHING = ("match", "undercut")
H3_MARGIN = 0.10  # Delta per period
H5_MIN_SOURCES = 6  # of the nine sources of the first plan other than the audit candidate
PLAN1_SOURCES = ["audit", "random", "best-frozen-10", "best-frozen-100", "best-follower-10",
                 "best-follower-100", "match", "undercut", "const-low", "const-high"]  # fmt: skip


def selection_effects(rows: list[dict], target: str = "realized") -> dict:
    out = {}
    present = {r["source"] for r in rows}
    for f, a, b in SELECTION_PAIRS + ORDERINGS:
        if a in present and b in present:
            res = paired_bias_difference(rows, f, a, b, target)
            if res is not None:
                out[f"{f}: {a} - {b}"] = res
    return out


N_HYPOTHESES = 13  # H1-H7, the two replications, A1-A2 and M1-M2 of revision_plan.md
Z_BONFERRONI = 2.89  # one-sided normal quantile at 0.025 / 13


def _lower_ok(t, z=Z_BONFERRONI) -> bool:
    return bool(t[0] - z * t[3] > 0)


def _upper_ok(t, bound, z=Z_BONFERRONI) -> bool:
    return bool(t[0] + z * t[3] < bound)


def prespecified(
    rows: list[dict], stats: dict, sel: dict, hz: dict, target: str = "realized"
) -> list[dict]:
    """The criteria of revision_plan.md, computed on the rows given.

    ``met`` uses the 95% interval; ``met_bonferroni`` the same criterion with a normal interval at
    the Bonferroni level for the plan's 13 hypotheses (mean -/+ 2.89 bootstrap SDs).
    """
    out = []

    def add(name, text, ok, value, ok_bonf):
        out.append(
            dict(
                hypothesis=name,
                criterion=text,
                met=bool(ok),
                value=value,
                met_bonferroni=bool(ok_bonf),
            )
        )

    def lower(name, key):
        if key in sel:
            t = sel[key]["pooled"]
            add(name, f"{key}: lower 95% limit above 0", t[1] > 0, t[1], _lower_ok(t))
        else:
            add(name, f"{key}: lower 95% limit above 0", False, float("nan"), False)

    for key in ("frozen: best-frozen-10 - random", "frozen: best-frozen-100 - random", "frozen: audit - random",
                "frozen: best-frozen-100 - best-frozen-10", "frozen: audit - best-frozen-100"):  # fmt: skip
        lower("H1", key)
    for key in ("follower: best-follower-10 - random", "follower: best-follower-100 - random",
                "follower: best-follower-100 - best-follower-10"):  # fmt: skip
        lower("H2", key)
    for src in UNSELECTED:
        t = stats[src]["frozen"]["bias"] if src in stats else (np.nan,) * 4
        add("H3", f"frozen bias, {src}: upper 95% limit below +{H3_MARGIN:.2f}", t[2] < H3_MARGIN, t[2],
            _upper_ok(t, H3_MARGIN))  # fmt: skip
    for src in TEACHING:
        if src not in stats:
            continue
        r, f = stats[src]["realized"], stats[src]["frozen"]["mean"]
        add("H4", f"{src}: realized gain's lower 95% limit above 0", r[1] > 0, r[1], _lower_ok(r))
        add(
            "H4",
            f"{src}: frozen forecast's upper 95% limit below 0",
            f[2] < 0,
            f[2],
            _upper_ok(f, 0.0),
        )
    wins = [
        src for src in PLAN1_SOURCES
        if src != "audit" and src in stats
        and stats[src]["calibrated"]["regret"] < min(stats[src]["frozen"]["regret"], stats[src]["follower"]["regret"])
    ]  # fmt: skip
    ok5 = len(wins) >= H5_MIN_SOURCES
    add("H5", f"calibrated regret below frozen's and follower's for at least {H5_MIN_SOURCES} of 9 sources",
        ok5, len(wins), ok5)  # fmt: skip
    for key in ("frozen: audit-1state - random", "follower: follower-search - best-follower-100"):
        lower("H6", key)
    if any(r["source"] == "audit" for r in rows):
        d = horizon_contrast(rows, "audit", "frozen", "tail", "w100", target)["bias"]
        add("H7", "audit: frozen bias in the tail minus over the first 100 periods, lower 95% limit above 0",
            d[1] > 0, d[1], _lower_ok(d))  # fmt: skip
        d = horizon_contrast(rows, "audit", "frozen", "disc", "tail", target)["sign"]
        add("H7", "audit: frozen sign right, discounted minus tail (share of rows), lower 95% limit above 0",
            d[1] > 0, d[1], _lower_ok(d))  # fmt: skip
    return out


def _fmt_ci(t):
    return f"{t[0]:>+8.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def summarize(folders, target: str = "realized") -> tuple[str, dict]:
    """Tables over the converged sessions in one or more output folders (shards are merged)."""
    rows = [r for r in load_rows(folders) if r["converged"]]
    if not rows:
        return "no converged sessions", {}
    study = rows[0].get("study", "sources")
    if study == "adaptation":
        return summarize_adaptation(rows, target)
    add_benchmarks(rows, target)
    seeds = sorted({r["seed"] for r in rows})
    rules = list(dict.fromkeys(r["rule"] for r in rows))
    sources = [s for s in SOURCES if any(r["source"] == s for r in rows)]
    stats = {src: source_stats([r for r in rows if r["source"] == src], target) for src in sources}
    by_rule = {rule: {src: source_stats([r for r in rows if r["source"] == src and r["rule"] == rule], target)
                      for src in sources} for rule in rules}  # fmt: skip
    hz = {src: horizon_stats([r for r in rows if r["source"] == src], target) for src in sources}
    sel = selection_effects(rows, target)
    pre = prespecified(rows, stats, sel, hz, target)
    markets = sorted({r.get("market", "m15") for r in rows})
    labels = {r: TABLE2_ARMS.get(r, r) for r in rules}
    L = [f"Candidate sources, market {', '.join(markets)}: {len(seeds)} converged sessions x {len(rules)} rules; "
         f"realized gain = '{target}'", ""]  # fmt: skip
    L.append(
        "A. Pooled over the rules. Delta per period, long run (last 200k of 2M periods). Bias = forecast -"
    )
    L.append("   realized, mean over sessions, with a 95% interval that resamples whole sessions.")
    L.append(
        f"{'source':<18}{'path':>6}{'frozen':>9}{'follower':>10}{'realized':>10}{'frozen bias':>28}{'follower bias':>28}"
    )
    for src in sources:
        s = stats[src]
        L.append(f"{src:<18}{s['path_changes']:>6.0%}{s['frozen']['mean'][0]:>+9.3f}{s['follower']['mean'][0]:>+10.3f}"
                 f"{s['realized'][0]:>+10.3f}  {_fmt_ci(s['frozen']['bias'])}  {_fmt_ci(s['follower']['bias'])}")  # fmt: skip
    for what, title in (("mae", "B. Mean absolute error"), ("regret", "C. Regret of 'deploy if the forecast is positive'"),
                        ("decision", "D. Share of deploy decisions that match the realized gain's sign")):  # fmt: skip
        L += ["", title + " (pooled over rules)"]
        L.append(f"{'source':<18}" + "".join(f"{SHORT[f]:>12}" for f in FORECASTS))
        for src in sources:
            fmt = "{:>12.0%}" if what == "decision" else "{:>12.3f}"
            L.append(f"{src:<18}" + "".join(fmt.format(stats[src][f][what]) for f in FORECASTS))
    for letter, f in (("E", "frozen"), ("F", "follower")):
        L += ["", f"{letter}. {f.capitalize()} forecast bias by source and rule"]
        L.append(f"{'source':<18}" + "".join(f"{labels[r][:21]:>23}" for r in rules))
        for src in sources:
            L.append(
                f"{src:<18}" + "".join(f"{by_rule[r][src][f]['bias'][0]:>+23.3f}" for r in rules)
            )
    L += [
        "",
        "G. Selection effects: bias of the more strongly selected candidate minus bias of the other,",
    ]
    L.append(
        "   paired by session and rule; pooled with a 95% session-resampling interval, then by rule"
    )
    L.append(
        f"{'forecast: candidates':<50}{'pooled':>26}"
        + "".join(f"{labels[r][:13]:>15}" for r in rules)
    )
    for key, v in sel.items():
        L.append(
            f"{key:<50}{_fmt_ci(v['pooled']):>26}"
            + "".join(f"{v['by_rule'].get(r, np.nan):>+15.3f}" for r in rules)
        )
    L += ["", "H. Rival at its best response to the candidate after 2M periods (share of sessions)"]
    L.append(f"{'source':<18}" + "".join(f"{labels[r][:21]:>23}" for r in rules))
    for src in sources:
        L.append(f"{src:<18}" + "".join(f"{by_rule[r][src]['rival_br']:>23.0%}" for r in rules))
    L += [
        "",
        "J. By horizon, pooled over rules: mean bias of the frozen | follower forecast. w100 = the first 100",
    ]
    L.append(
        "   periods, ..., w2M = all 2M; tail = the last 200k; disc = discounted at the market's delta"
    )
    L.append(f"{'source':<18}" + "".join(f"{hz_:>16}" for hz_ in HORIZONS))
    for src in sources:
        L.append(
            f"{src:<18}"
            + "".join(
                f"{hz[src][h]['frozen']['bias'][0]:>+8.2f}|{hz[src][h]['follower']['bias'][0]:<+7.2f}"
                for h in HORIZONS
            )
        )
    L += [
        "",
        "K. By horizon, audit candidate: realized gain, and the share of sessions where each forecast has its sign",
    ]
    if "audit" in hz:
        L.append(f"{'':<18}" + "".join(f"{hz_:>16}" for hz_ in HORIZONS))
        L.append(
            f"{'realized':<18}"
            + "".join(f"{hz['audit'][h]['realized'][0]:>+16.3f}" for h in HORIZONS)
        )
        for f in ("frozen", "follower"):
            L.append(
                f"{f + ' forecast':<18}"
                + "".join(f"{hz['audit'][h][f]['mean'][0]:>+16.3f}" for h in HORIZONS)
            )
            L.append(
                f"{f + ' sign right':<18}"
                + "".join(f"{hz['audit'][h][f]['sign']:>16.0%}" for h in HORIZONS)
            )
    L += [
        "",
        "path: share of rows whose candidate changes frozen play from the state play resumes in.",
        "Regret: Delta per period lost against deploying exactly when the realized gain is positive.",
        "med(audit): median realized gain of the audit candidate in the other half of the sessions (seed",
        "parity), same rule. calibrated: a + b * follower fitted on the audit candidate's other half, same",
        "rule. med(own): the median of the same source's other half, which needs live tests of that source.",
        "",
        "I. Prespecified criteria (experiments/revision_plan.md; decisive only on the sessions it names)",
    ]
    L.append("    95%      Bonferroni    value  criterion")
    for c in pre:
        v = c["value"]
        shown = f"{v:+.3f}" if isinstance(v, float) else str(v)
        L.append(f"{c['hypothesis']}  {'met    ' if c['met'] else 'NOT met'}  {'met    ' if c['met_bonferroni'] else 'NOT met'}"
                 f"  {shown:>8}  {c['criterion']}")  # fmt: skip
    js = dict(target=target, markets=markets, sessions=len(seeds), pooled=stats, by_rule=by_rule,
              horizons=hz, selection=sel, prespecified=pre)  # fmt: skip
    return "\n".join(L), js


def summarize_adaptation(rows: list[dict], target: str = "realized") -> tuple[str, dict]:
    add_benchmarks(rows, target)
    seeds = sorted({r["seed"] for r in rows})
    rules = list(dict.fromkeys(r["rule"] for r in rows))
    stats = {}
    for rule in rules:
        rr = [r for r in rows if r["rule"] == rule]
        st = {src: source_stats([r for r in rr if r["source"] == src], target)
              for src in ADAPTATION_SOURCES if any(r["source"] == src for r in rr)}  # fmt: skip
        st["selection"] = paired_bias_difference(rr, "frozen", "audit", "random", target)
        st["horizons"] = horizon_stats([r for r in rr if r["source"] == "audit"], target)
        stats[rule] = st
    L = [
        f"Adaptation map: {len(seeds)} converged sessions x {len(rules)} live rules; realized gain = '{target}'",
        "",
    ]
    L.append(
        "Audit candidate (long run), random candidate (long run), and the frozen forecast's selection effect"
    )
    L.append(f"{'rule':<26}{'realized':>10}{'frozen bias':>13}{'follower bias':>15}{'frozen-better':>15}"
             f"{'random: fz bias':>17}{'fl bias':>9}{'selection':>11}{'bias w1k':>10}{'w100k':>8}")  # fmt: skip
    for rule in rules:
        st = stats[rule]
        a, rnd = st["audit"], st["random"]
        rr = [r for r in rows if r["rule"] == rule and r["source"] == "audit"]
        better = np.mean(
            [abs(r["frozen"] - r[target]) < abs(r["follower"] - r[target]) for r in rr]
        )
        hz = st["horizons"]
        L.append(f"{rule:<26}{a['realized'][0]:>+10.3f}{a['frozen']['bias'][0]:>+13.3f}{a['follower']['bias'][0]:>+15.3f}"
                 f"{better:>15.0%}{rnd['frozen']['bias'][0]:>+17.3f}{rnd['follower']['bias'][0]:>+9.3f}"
                 f"{st['selection']['pooled'][0]:>+11.3f}{hz['w1k']['frozen']['bias'][0]:>+10.3f}"
                 f"{hz['w100k']['frozen']['bias'][0]:>+8.3f}")  # fmt: skip
    crit = []
    for rule in rules:
        st = stats[rule]
        crit.append(("A1", rule, st["selection"]["pooled"]))
        crit.append(("A2", rule, st["audit"]["frozen"]["bias"]))
    L.append("")
    for name, text in (("A1", "the frozen selection effect (audit - random), lower 95% limit above 0"),
                       ("A2", "the audit's long-run frozen bias, lower 95% limit above 0")):  # fmt: skip
        ts = [t for n, _, t in crit if n == name]
        met, met_b = sum(t[1] > 0 for t in ts), sum(_lower_ok(t) for t in ts)
        L.append(f"{name}  95%: {'met    ' if met == len(ts) else 'NOT met'} in {met}/{len(ts)} rules;  Bonferroni: "
                 f"{'met    ' if met_b == len(ts) else 'NOT met'} in {met_b}/{len(ts)}.  {text}")  # fmt: skip
    L += ["", "frozen-better: share of sessions where the frozen forecast is closer to the realized gain than",
          "the follower forecast. selection: frozen bias of audit minus frozen bias of random, paired.",
          "bias w1k, w100k: the audit candidate's frozen bias over the first 1,000 and 100,000 periods."]  # fmt: skip
    prespec = [dict(hypothesis=n, rule=r, value=t[1], met=bool(t[1] > 0), met_bonferroni=_lower_ok(t))
               for n, r, t in crit]  # fmt: skip
    return "\n".join(L), dict(
        target=target, sessions=len(seeds), by_rule=stats, prespecified=prespec
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--study", default="sources", choices=list(STUDIES))
    ap.add_argument(
        "--market", default="m15", choices=["m15", "m25", "shocks", "pd", "chicken", "congestion"]
    )
    ap.add_argument("--seeds", default="0-99")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="artifacts/candidate_sources")
    ap.add_argument(
        "--shard",
        default="0/1",
        metavar="I/N",
        help="run only the I-th of N interleaved parts of --seeds",
    )
    ap.add_argument(
        "--summarize", nargs="+", metavar="FOLDER", help="only summarize the rows in these folders"
    )
    ap.add_argument("--target", default="realized", choices=["realized", "realized_crn"])
    args = ap.parse_args()
    if args.summarize:
        text, js = summarize(args.summarize, args.target)
        print(text)
        (Path(args.summarize[0]) / f"summary_{args.target}.json").write_text(
            json.dumps(js, indent=1)
        )
        (Path(args.summarize[0]) / f"summary_{args.target}.txt").write_text(text + "\n")
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    i_shard, n_shard = (int(x) for x in args.shard.split("/"))
    seeds = parse_seeds(args.seeds)[i_shard::n_shard]
    done = {r["seed"] for r in load(out)} if (out / "rows.jsonl").exists() else set()
    todo = [s for s in seeds if s not in done]
    sources = STUDIES[args.study]["sources"]
    (out / "config.json").write_text(json.dumps(dict(
        study=args.study, market=args.market, seeds=args.seeds, shard=args.shard,
        rules=[r.describe() | dict(index=r.index) for r in STUDIES[args.study]["rules"]()], sources=list(sources),
        edges=EDGES.tolist(), n_draws=N_DRAWS, select=list(SELECT), search_budget=SEARCH_BUDGET, T=T, tail=TAIL,
        pool=[POOL_FIRST, POOL_SIZE], sandbox=[SANDBOX_TAG, SANDBOX_RULE], check_seeds=CHECK_SEEDS, draw_tag=DRAW_TAG,
    ), indent=1))  # fmt: skip
    print(
        f"{len(todo)} sessions to run ({len(done)} already in {out}) on {args.workers} workers",
        flush=True,
    )
    failed, t0 = 0, time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        population = None
        if "population-br" in sources and todo:
            pfile = out / "population.json"
            if pfile.exists():
                population = json.loads(pfile.read_text())["candidate"]
            else:
                jobs = [(args.market, POOL_FIRST + j) for j in range(POOL_SIZE)]
                pool_g2 = [np.array(g, np.int64) for g in pool.map(train_pool_rival, jobs)]
                population = population_candidate(make_market(args.market), pool_g2).tolist()
                pfile.write_text(
                    json.dumps(dict(seeds=[POOL_FIRST, POOL_SIZE], candidate=population))
                )
            print(f"population candidate ready ({time.time() - t0:.0f}s)", flush=True)
        with open(out / "rows.jsonl", "a") as f_rows, open(out / "checks.jsonl", "a") as f_chk, \
                open(out / "draws.jsonl", "a") as f_draws:  # fmt: skip
            tasks = [
                dict(seed=s, study=args.study, market=args.market, population=population)
                for s in todo
            ]
            futures = {pool.submit(run_session, t): t["seed"] for t in tasks}
            for i, fut in enumerate(as_completed(futures), 1):
                res = fut.result()
                f_draws.write(json.dumps(res["draws"]) + "\n")
                for name, ok in res["checks"]:
                    f_chk.write(json.dumps(dict(check=name, ok=ok)) + "\n")
                    failed += not ok
                for r in res[
                    "rows"
                ]:  # rows last: a session counts as done once its rows are written
                    f_rows.write(json.dumps(r) + "\n")
                for f in (f_rows, f_draws, f_chk):
                    f.flush()
                if i % 10 == 0 or i == len(todo):
                    print(f"[{i}/{len(todo)}] {time.time() - t0:.0f}s elapsed", flush=True)
    if failed:
        print(f"{failed} checks FAILED; see {out / 'checks.jsonl'}")
    if (out / "rows.jsonl").exists():
        text, js = summarize(out)
        print(text)
        (out / "summary_realized.json").write_text(json.dumps(js, indent=1))
        (out / "summary_realized.txt").write_text(text + "\n")
    return 1 if failed else 0


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


if __name__ == "__main__":
    sys.exit(main())
