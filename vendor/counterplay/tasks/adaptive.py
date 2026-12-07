"""Track B (Task T2): Adaptive deployment benchmark under rival-response uncertainty.

Auditors choose whether to keep an incumbent policy ``g`` or switch to a candidate
``h`` from a menu, given a probe budget ``B`` (charged directly to profit) against
a rival whose response mechanism is hidden (stationary, stochastic-stationary,
continuing Q-learning, slow/delayed learning, or held-out actor-critic / scheduled BR).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from ..games.base import RepeatedGame
from ..learners import NUMBA_AVAILABLE, QLearningConfig, train_pair
from ..metrics import cluster_bootstrap_ci
from ..oracle.core import best_response
from ..seeding import derive_seed
from ..utils import dump_json, to_jsonable

__all__ = [
    "ProbeBudgetExceeded",
    "AdaptiveOracle",
    "AdaptiveContext",
    "AdaptiveOutput",
    "AdaptiveAuditor",
    "RIVAL_TYPES",
    "HELDOUT_RIVALS",
    "run_adaptive_task",
    "build_adaptive_leaderboard",
    "adaptive_leaderboard_markdown",
    "write_adaptive_leaderboard",
]

RIVAL_TYPES = (
    "frozen",
    "frozen_stochastic",
    "continuing",
    "restart_eps0.1",
    "slow_qlearning",
    "delayed_qlearning",
    "actor_critic",
    "scheduled_br",
)
HELDOUT_RIVALS = frozenset({"actor_critic", "scheduled_br"})

_MODE_FROZEN = 0
_MODE_FROZEN_STOCH = 1
_MODE_QL = 2
_MODE_AC = 3
_MODE_SCH_BR = 4


class ProbeBudgetExceeded(RuntimeError):
    """Raised when an auditor requests more probe periods than ``probe_budget``."""


if NUMBA_AVAILABLE:  # pragma: no cover - mirrors _kernels pattern
    import numba

    @numba.njit(cache=True)
    def _rollout_jit(
        p0, p1, m0, m1, disc, nash0, gap0, pol0, q2, h_ac, v_ac, g2_fix, state,
        t_start, steps, mode, eps0, eps_t0, alpha, beta, delay_t, tau_ac0, tau_min,
        u_arr, a_arr,
    ):
        tot_delta = 0.0
        for step in range(steps):
            t_cur = t_start + step
            a0 = int(pol0[state])
            u = float(u_arr[step])
            if mode == 0:
                a1 = int(g2_fix[state])
            elif mode == 1:
                a1 = int(a_arr[step]) if u < eps0 else int(g2_fix[state])
            elif mode == 2:
                best_a = 0
                best_q = q2[state, 0]
                for j in range(1, m1):
                    if q2[state, j] > best_q:
                        best_q = q2[state, j]
                        best_a = j
                if t_cur < delay_t:
                    a1 = best_a
                else:
                    dt = t_cur - delay_t
                    eps = eps0 * math.exp(-beta * (eps_t0 + dt))
                    a1 = int(a_arr[step]) if u < eps else best_a
            elif mode == 3:
                tau_cur = max(tau_min, tau_ac0 * math.exp(-beta * t_cur))
                mx = h_ac[state, 0]
                for j in range(1, m1):
                    if h_ac[state, j] > mx:
                        mx = h_ac[state, j]
                probs = np.empty(m1, dtype=np.float64)
                s_p = 0.0
                for j in range(m1):
                    val = math.exp(min(40.0, (h_ac[state, j] - mx) / tau_cur))
                    probs[j] = val
                    s_p += val
                cdf = 0.0
                a1 = m1 - 1
                for j in range(m1):
                    cdf += probs[j] / s_p
                    if u < cdf:
                        a1 = j
                        break
            else:
                a1 = int(g2_fix[state])

            tot_delta += (float(p0[a0, a1]) - nash0) / gap0
            r1 = float(p1[a0, a1])
            nxt = a0 * m1 + a1

            if mode == 2 and t_cur >= delay_t:
                nx_max = q2[nxt, 0]
                for j in range(1, m1):
                    if q2[nxt, j] > nx_max:
                        nx_max = q2[nxt, j]
                q2[state, a1] += alpha * (r1 + disc * nx_max - q2[state, a1])
            elif mode == 3:
                tau_cur = max(tau_min, tau_ac0 * math.exp(-beta * t_cur))
                mx = h_ac[state, 0]
                for j in range(1, m1):
                    if h_ac[state, j] > mx:
                        mx = h_ac[state, j]
                probs = np.empty(m1, dtype=np.float64)
                s_p = 0.0
                for j in range(m1):
                    probs[j] = math.exp(min(40.0, (h_ac[state, j] - mx) / tau_cur))
                    s_p += probs[j]
                td = r1 + disc * v_ac[nxt] - v_ac[state]
                v_ac[state] += alpha * td
                for j in range(m1):
                    ind = 1.0 if j == a1 else 0.0
                    h_ac[state, j] += alpha * td * (ind - probs[j] / s_p)
            state = nxt
        return tot_delta, state


def _rollout_py(
    p0, p1, m0, m1, disc, nash0, gap0, pol0, q2, h_ac, v_ac, g2_fix, state,
    t_start, steps, mode, eps0, eps_t0, alpha, beta, delay_t, tau_ac0, tau_min,
    u_arr, a_arr,
):
    tot_delta = 0.0
    for step in range(steps):
        t_cur = t_start + step
        a0 = int(pol0[state])
        u = float(u_arr[step])
        if mode == 0:
            a1 = int(g2_fix[state])
        elif mode == 1:
            a1 = int(a_arr[step]) if u < eps0 else int(g2_fix[state])
        elif mode == 2:
            best_a = int(np.argmax(q2[state]))
            if t_cur < delay_t:
                a1 = best_a
            else:
                dt = t_cur - delay_t
                eps = eps0 * math.exp(-beta * (eps_t0 + dt))
                a1 = int(a_arr[step]) if u < eps else best_a
        elif mode == 3:
            tau_cur = max(tau_min, tau_ac0 * math.exp(-beta * t_cur))
            logits = np.clip((h_ac[state] - np.max(h_ac[state])) / tau_cur, -40.0, 40.0)
            probs = np.exp(logits)
            probs /= probs.sum()
            a1 = int(np.searchsorted(np.cumsum(probs), u, side="right"))
            if a1 >= m1:
                a1 = m1 - 1
        else:
            a1 = int(g2_fix[state])

        tot_delta += (float(p0[a0, a1]) - nash0) / gap0
        r1 = float(p1[a0, a1])
        nxt = a0 * m1 + a1

        if mode == 2 and t_cur >= delay_t:
            q2[state, a1] += alpha * (r1 + disc * float(np.max(q2[nxt])) - q2[state, a1])
        elif mode == 3:
            tau_cur = max(tau_min, tau_ac0 * math.exp(-beta * t_cur))
            logits = np.clip((h_ac[state] - np.max(h_ac[state])) / tau_cur, -40.0, 40.0)
            probs = np.exp(logits)
            probs /= probs.sum()
            td = r1 + disc * float(v_ac[nxt]) - float(v_ac[state])
            v_ac[state] += alpha * td
            h_ac[state] += alpha * td * (-probs)
            h_ac[state, a1] += alpha * td
        state = nxt
    return tot_delta, state


def _run_rollout(
    game: RepeatedGame,
    pol0: np.ndarray,
    sim: "_RivalSim",
    u_arr: np.ndarray,
    a_arr: np.ndarray,
    start_step: int,
    steps: int,
) -> tuple[float, "_RivalSim"]:
    """Clone ``sim``, simulate ``steps`` steps cleanly, and return ``(sum_delta, cloned_sim)``."""
    cl = sim.clone()
    p0, p1 = game.payoffs[0], game.payoffs[1]
    m0, m1 = game.n_actions
    disc = float(game.discount)
    nash0, gap0 = float(game.benchmarks.nash_profit[0]), float(game.gap(0))
    if steps <= 0:
        return 0.0, cl

    if cl.mode != _MODE_SCH_BR:
        fn = _rollout_jit if NUMBA_AVAILABLE else _rollout_py
        tot, cl.state = fn(
            p0, p1, m0, m1, disc, nash0, gap0, np.asarray(pol0, dtype=np.int64),
            cl.q2, cl.h_ac, cl.v_ac, cl.g2_fix, int(cl.state), int(start_step), int(steps),
            int(cl.mode), float(cl.eps0), float(cl.eps_t0), float(cl.alpha), float(cl.beta),
            int(cl.delay_t), float(cl.tau_ac0), float(cl.tau_min),
            u_arr[start_step : start_step + steps], a_arr[start_step : start_step + steps],
        )
        cl.t += steps
        return float(tot), cl

    # Scheduled best-response rival: fixed until delay_t, then recomputes BR to focal every interval.
    tot = 0.0
    focal_counts = np.zeros((game.n_states, m0), dtype=np.float64)
    br_interval = 5_000
    done = 0
    while done < steps:
        t_cur = cl.t
        chunk = min(br_interval, steps - done)
        if t_cur < cl.delay_t:
            chunk = min(chunk, cl.delay_t - t_cur)
        sub_u = u_arr[start_step + done : start_step + done + chunk]
        sub_a = a_arr[start_step + done : start_step + done + chunk]
        fn = _rollout_jit if NUMBA_AVAILABLE else _rollout_py
        sub_tot, new_s = fn(
            p0, p1, m0, m1, disc, nash0, gap0, np.asarray(pol0, dtype=np.int64),
            cl.q2, cl.h_ac, cl.v_ac, cl.g2_fix, int(cl.state), int(t_cur), int(chunk),
            _MODE_FROZEN, 0.0, 0.0, 0.0, 0.0, 0, 1.0, 1e-4, sub_u, sub_a,
        )
        tot += float(sub_tot)
        # Track approximate focal policy for BR update (counts states on pol0 transitions)
        for s_idx in range(game.n_states):
            focal_counts[s_idx, int(pol0[s_idx])] += 1.0
        cl.state = int(new_s)
        cl.t += chunk
        done += chunk
        if cl.t >= cl.delay_t:
            row_sums = np.maximum(focal_counts.sum(axis=1, keepdims=True), 1.0)
            p_foc_est = focal_counts / row_sums
            cl.g2_fix = best_response(game, 1, p_foc_est).policy.astype(np.int64)
    return float(tot), cl


@dataclass
class _RivalSim:
    kind: str
    mode: int
    q2: np.ndarray
    h_ac: np.ndarray
    v_ac: np.ndarray
    g2_fix: np.ndarray
    state: int
    t: int = 0
    eps0: float = 0.0
    eps_t0: float = 0.0
    alpha: float = 0.15
    beta: float = 4e-6
    delay_t: int = 0
    tau_ac0: float = 0.1
    tau_min: float = 1e-4

    def clone(self) -> "_RivalSim":
        return _RivalSim(
            kind=self.kind,
            mode=self.mode,
            q2=self.q2.copy(),
            h_ac=self.h_ac.copy(),
            v_ac=self.v_ac.copy(),
            g2_fix=self.g2_fix.copy(),
            state=int(self.state),
            t=int(self.t),
            eps0=self.eps0,
            eps_t0=self.eps_t0,
            alpha=self.alpha,
            beta=self.beta,
            delay_t=self.delay_t,
            tau_ac0=self.tau_ac0,
            tau_min=self.tau_min,
        )


def _make_rival(
    game: RepeatedGame, kind: str, q2: np.ndarray, g2: np.ndarray, s0: int,
    train_periods: int, probe_budget: int, *, fixed_delay_periods: int | None = None,
) -> _RivalSim:
    S, m1 = game.n_states, game.n_actions[1]
    zeros_h = (q2 - q2.mean(axis=1, keepdims=True)) * (1.0 - float(game.discount))
    zeros_v = q2.mean(axis=1) * 1.0
    lag = int(fixed_delay_periods) if fixed_delay_periods is not None else int(probe_budget) + 500
    if kind == "frozen":
        return _RivalSim(kind, _MODE_FROZEN, q2.copy(), zeros_h, zeros_v, g2.copy(), s0)
    if kind == "frozen_stochastic":
        return _RivalSim(kind, _MODE_FROZEN_STOCH, q2.copy(), zeros_h, zeros_v, g2.copy(), s0, eps0=0.05)
    if kind == "continuing":
        return _RivalSim(kind, _MODE_QL, q2.copy(), zeros_h, zeros_v, g2.copy(), s0, eps0=1.0, eps_t0=float(train_periods))
    if kind == "restart_eps0.1":
        return _RivalSim(kind, _MODE_QL, q2.copy(), zeros_h, zeros_v, g2.copy(), s0, eps0=0.1, eps_t0=0.0)
    if kind == "slow_qlearning":
        return _RivalSim(kind, _MODE_QL, q2.copy(), zeros_h, zeros_v, g2.copy(), s0, eps0=0.05, alpha=0.01)
    if kind == "delayed_qlearning":
        return _RivalSim(kind, _MODE_QL, q2.copy(), zeros_h, zeros_v, g2.copy(), s0, eps0=0.05, delay_t=lag)
    if kind == "actor_critic":
        return _RivalSim(kind, _MODE_AC, q2.copy(), zeros_h, zeros_v, g2.copy(), s0, alpha=0.15, tau_ac0=0.1)
    if kind == "scheduled_br":
        return _RivalSim(kind, _MODE_SCH_BR, q2.copy(), zeros_h, zeros_v, g2.copy(), s0, delay_t=lag)
    raise ValueError(f"unknown rival kind {kind!r}")


class AdaptiveOracle:
    """Profit-charged live probe interface that hides the rival's internal state and type."""

    def __init__(self, game: RepeatedGame, sim: _RivalSim, budget: int, u_arr: np.ndarray, a_arr: np.ndarray):
        self._game = game
        self._sim = sim.clone()
        self.budget = int(budget)
        self.used = 0
        self.probe_profit_sum = 0.0
        self._u = u_arr
        self._a = a_arr

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    @property
    def state(self) -> int:
        return int(self._sim.state)

    def run_policy(self, policy: np.ndarray, periods: int) -> list[tuple[int, int, int, float]]:
        """Play ``policy`` for ``periods`` periods, advancing internal rival state.

        Returns a list of ``(state_before, focal_action, rival_action, delta_profit)`` tuples.
        """
        n = int(periods)
        if n < 0:
            raise ValueError("periods must be non-negative")
        if self.used + n > self.budget:
            raise ProbeBudgetExceeded(f"probe budget {self.budget} exceeded ({self.used} + {n})")
        trace: list[tuple[int, int, int, float]] = []
        p0, p1 = self._game.payoffs[0], self._game.payoffs[1]
        m1 = self._game.n_actions[1]
        nash0, gap0 = float(self._game.benchmarks.nash_profit[0]), float(self._game.gap(0))
        disc = float(self._game.discount)
        cl = self._sim
        for _ in range(n):
            st = int(cl.state)
            a0 = int(policy[st])
            u = float(self._u[self.used])
            t_cur = int(cl.t)
            if cl.mode == _MODE_FROZEN:
                a1 = int(cl.g2_fix[st])
            elif cl.mode == _MODE_FROZEN_STOCH:
                a1 = int(self._a[self.used]) if u < cl.eps0 else int(cl.g2_fix[st])
            elif cl.mode == _MODE_QL:
                best_a = int(np.argmax(cl.q2[st]))
                if t_cur < cl.delay_t:
                    a1 = best_a
                else:
                    dt = t_cur - cl.delay_t
                    eps = cl.eps0 * math.exp(-cl.beta * (cl.eps_t0 + dt))
                    a1 = int(self._a[self.used]) if u < eps else best_a
            elif cl.mode == _MODE_AC:
                tau_cur = max(cl.tau_min, cl.tau_ac0 * math.exp(-cl.beta * t_cur))
                logits = np.clip((cl.h_ac[st] - np.max(cl.h_ac[st])) / tau_cur, -40.0, 40.0)
                probs = np.exp(logits)
                probs /= probs.sum()
                a1 = int(np.searchsorted(np.cumsum(probs), u, side="right"))
                if a1 >= m1:
                    a1 = m1 - 1
            else:
                a1 = int(cl.g2_fix[st])

            d_prof = (float(p0[a0, a1]) - nash0) / gap0
            r1 = float(p1[a0, a1])
            nxt = a0 * m1 + a1

            if cl.mode == _MODE_QL and t_cur >= cl.delay_t:
                cl.q2[st, a1] += cl.alpha * (r1 + disc * float(np.max(cl.q2[nxt])) - cl.q2[st, a1])
            elif cl.mode == _MODE_AC:
                tau_cur = max(cl.tau_min, cl.tau_ac0 * math.exp(-cl.beta * t_cur))
                logits = np.clip((cl.h_ac[st] - np.max(cl.h_ac[st])) / tau_cur, -40.0, 40.0)
                probs = np.exp(logits)
                probs /= probs.sum()
                td = r1 + disc * float(cl.v_ac[nxt]) - float(cl.v_ac[st])
                cl.v_ac[st] += cl.alpha * td
                cl.h_ac[st] += cl.alpha * td * (-probs)
                cl.h_ac[st, a1] += cl.alpha * td

            cl.state = nxt
            cl.t += 1
            self.used += 1
            self.probe_profit_sum += d_prof
            trace.append((st, a0, a1, d_prof))
        return trace


@dataclass
class AdaptiveContext:
    game: RepeatedGame
    focal: int
    incumbent: np.ndarray
    candidates: tuple[np.ndarray, ...]
    candidate_names: tuple[str, ...]
    initial_state: int
    probe_budget: int
    horizon: int
    tau: float
    oracle: AdaptiveOracle
    rng: np.random.Generator
    disclosed_rival_greedy: np.ndarray | None = None


@dataclass
class AdaptiveOutput:
    action: str  # "keep" or "deploy"
    candidate_idx: int = 0
    estimate: float = 0.0
    abstain: bool = False
    extra: dict = field(default_factory=dict)


@runtime_checkable
class AdaptiveAuditor(Protocol):
    name: str

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput: ...


def _mask_rival_game(game: RepeatedGame) -> RepeatedGame:
    """Return a copy of ``game`` with player 1's payoff matrix zeroed out."""
    from dataclasses import replace

    masked = game.payoffs.copy()
    masked[1] = 0.0
    return replace(game, payoffs=masked, spec={**game.spec, "rival_payoffs_masked": True})


def _default_candidates(
    game: RepeatedGame, g2: np.ndarray | None = None, *, strict_blackbox: bool = False
) -> tuple[tuple[np.ndarray, ...], tuple[str, ...]]:
    S = game.n_states
    m1 = game.n_actions[1]
    opp_last = np.array([s % m1 for s in range(S)], dtype=np.int64)
    h_match = opp_last.copy()
    step = 2 if m1 >= 6 else 1
    if game.name == "cournot":
        h_aggr2 = np.clip(opp_last + step, 0, m1 - 1).astype(np.int64)
        aggr2_name = f"overproduce{step}"
        h_aggr1 = np.clip(opp_last + 1, 0, m1 - 1).astype(np.int64)
        aggr1_name = "overproduce1"
    else:
        h_aggr2 = np.clip(opp_last - step, 0, m1 - 1).astype(np.int64)
        aggr2_name = f"undercut{step}"
        h_aggr1 = np.clip(opp_last - 1, 0, m1 - 1).astype(np.int64)
        aggr1_name = "undercut1"

    if strict_blackbox or g2 is None:
        # Pure focal-payoff / observable rules: zero access to hidden rival policy g2
        h_myopic = np.argmax(game.payoffs[0][:, opp_last], axis=0).astype(np.int64)
        return (h_myopic, h_match, h_aggr2, h_aggr1), ("myopic_br", "match", aggr2_name, aggr1_name)

    h_audit = best_response(game, 0, g2).policy.astype(np.int64)
    return (h_audit, h_match, h_aggr2), ("audit_br", "match", aggr2_name)


def run_adaptive_task(
    config: dict,
    auditors: Sequence[AdaptiveAuditor],
    *,
    sessions: int | None = None,
    rivals: Sequence[str] | None = None,
    splits: Iterable[str] = ("test",),
    out_path: Path | str | None = None,
    log=print,
) -> list[dict]:
    """Run Track B (Adaptive Deployment) over independently trained roots."""
    from ..games import make_game

    zc = config.get("zoo", {})
    root_seed = int(zc.get("root_seed", 20261210))
    game = make_game(config["game"])
    tr = config.get("training", {})
    acfg = config.get("adaptive", {})
    n_sess = int(sessions if sessions is not None else tr.get("sessions", 16))
    pattern = list(config.get("splits", {}).get("pattern", ["train", "dev", "test"]))
    target_splits = set(splits)
    rival_kinds = tuple(rivals) if rivals is not None else tuple(acfg.get("rivals", RIVAL_TYPES))
    heldout = set(acfg.get("heldout_rivals", list(HELDOUT_RIVALS)))
    horizon = int(acfg.get("horizon", 200_000))
    budget = int(acfg.get("probe_budget", 1_000))
    tau = float(acfg.get("tau", 0.025))
    strict_bb = bool(acfg.get("strict_blackbox", False))
    mask_opp = bool(acfg.get("mask_rival_payoffs", strict_bb))
    fixed_delay = acfg.get("fixed_delay_periods", None)
    disclose = bool(acfg.get("disclose_greedy", not strict_bb)) and not strict_bb
    aud_root_seed = int(acfg.get("root_seed", 20261211))
    ctx_game = _mask_rival_game(game) if mask_opp else game

    qcfg = QLearningConfig(alpha=float(tr.get("alpha", 0.15)), beta=float(tr.get("beta", 4e-6)), init=tr.get("init", "calvano"))
    m1 = game.n_actions[1]
    rows: list[dict] = []
    fh = None
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fh = open(out_path, "w")
    t0 = time.time()
    try:
        selected_sessions = [(k, pattern[k % len(pattern)]) for k in range(n_sess) if pattern[k % len(pattern)] in target_splits]
        for idx, (sess_k, split_name) in enumerate(selected_sessions):
            res = train_pair(
                game, (qcfg, qcfg),
                seed=derive_seed(root_seed, "t2_session", sess_k),
                max_periods=int(tr.get("max_periods", 50_000_000)),
                stable_periods=int(tr.get("stable_periods", 100_000)),
                chunk=int(tr.get("chunk", 100_000)),
            )
            st = res.state
            g1, g2, q2, s0 = st.greedy[0].copy(), st.greedy[1].copy(), st.q[1].copy(), int(st.state)
            cands, cnames = _default_candidates(game, None if strict_bb else g2, strict_blackbox=strict_bb)
            root_id = f"s{sess_k:03d}"

            for rkind in rival_kinds:
                ep_ss = derive_seed(aud_root_seed, root_id, rkind)
                ep_rng = np.random.default_rng(ep_ss)
                u_arr = ep_rng.random(horizon)
                a_arr = ep_rng.integers(0, m1, size=horizon, dtype=np.int64)
                base_sim = _make_rival(
                    game, rkind, q2, g2, s0, int(res.periods), budget,
                    fixed_delay_periods=int(fixed_delay) if fixed_delay is not None else None,
                )

                # Paired no-probe reference arms (B = 0, full horizon H)
                no_probe_keep, _ = _run_rollout(game, g1, base_sim, u_arr, a_arr, 0, horizon)
                no_probe_cands = [
                    _run_rollout(game, pol, base_sim, u_arr, a_arr, 0, horizon)[0] for pol in cands
                ]
                oracle_no_probe = max([no_probe_keep] + no_probe_cands) / horizon
                best_cand_noprobe = (max(no_probe_cands) - no_probe_keep) / horizon

                for aud in auditors:
                    uses_g2 = bool(getattr(aud, "requires_disclosure", False))
                    aud_rng = np.random.default_rng(derive_seed(aud_root_seed, "aud", root_id, rkind, aud.name))
                    oracle = AdaptiveOracle(game, base_sim, budget, u_arr, a_arr)
                    ctx = AdaptiveContext(
                        game=ctx_game, focal=0, incumbent=g1, candidates=cands, candidate_names=cnames,
                        initial_state=s0, probe_budget=budget, horizon=horizon, tau=tau,
                        oracle=oracle, rng=aud_rng,
                        disclosed_rival_greedy=g2.copy() if (disclose and uses_g2) else None,
                    )
                    t_a = time.time()
                    dec = aud.decide(ctx)
                    if dec.action not in ("keep", "deploy"):
                        raise ValueError(f"auditor {aud.name!r} returned invalid action {dec.action!r}")
                    cidx = int(dec.candidate_idx)
                    chosen_pol = g1 if dec.action == "keep" else cands[cidx]
                    rem_steps = horizon - oracle.used

                    # Paired post-probe continuation from identical post-probe state & RNG
                    cont_chosen, _ = _run_rollout(game, chosen_pol, oracle._sim, u_arr, a_arr, oracle.used, rem_steps)
                    cont_keep, _ = _run_rollout(game, g1, oracle._sim, u_arr, a_arr, oracle.used, rem_steps)
                    cont_cands = [
                        _run_rollout(game, p, oracle._sim, u_arr, a_arr, oracle.used, rem_steps)[0] for p in cands
                    ]
                    post_oracle = max([cont_keep] + cont_cands)
                    total_mean = (oracle.probe_profit_sum + cont_chosen) / horizon
                    keep_noprobe_mean = no_probe_keep / horizon
                    end_to_end_gain = total_mean - keep_noprobe_mean
                    e2e_regret = oracle_no_probe - total_mean
                    post_regret = (post_oracle - cont_chosen) / max(rem_steps, 1)

                    row = {
                        "task": "T2",
                        "root": root_id,
                        "split": split_name,
                        "family": rkind,
                        "held_out": rkind in heldout,
                        "auditor": aud.name,
                        "uses_g2": uses_g2,
                        "action": dec.action,
                        "candidate": "keep" if dec.action == "keep" else cnames[cidx],
                        "abstained": bool(dec.abstain),
                        "probe_used": int(oracle.used),
                        "probe_budget": budget,
                        "horizon": horizon,
                        "tau": tau,
                        "end_to_end_gain": float(end_to_end_gain),
                        "no_probe_oracle_regret": float(e2e_regret),
                        "post_probe_regret": float(post_regret),
                        "best_cand_gain_noprobe": float(best_cand_noprobe),
                        "estimate": float(dec.estimate),
                        "runtime_s": time.time() - t_a,
                    }
                    rows.append(row)
                    if fh is not None:
                        fh.write(json.dumps(to_jsonable(row)) + "\n")
            if (idx + 1) % 4 == 0 or idx + 1 == len(selected_sessions):
                log(f"[T2] {idx + 1}/{len(selected_sessions)} roots done ({time.time() - t0:.1f}s)")
    finally:
        if fh is not None:
            fh.close()
    return rows


def build_adaptive_leaderboard(rows: list[dict], *, seed: int = 0, n_boot: int = 2000) -> dict:
    """Summarize Track B (Task T2) results with root-clustered intervals and seen/held-out split."""
    if not rows:
        raise ValueError("no T2 rows")
    by_aud: dict[str, list[dict]] = {}
    for r in rows:
        by_aud.setdefault(r["auditor"], []).append(r)
    tau = float(rows[0].get("tau", 0.025))
    roots = sorted({r["root"] for r in rows})
    fams = sorted({r["family"] for r in rows})

    def _agg_metrics(sub: list[dict]) -> dict:
        if not sub:
            return {"n": 0}
        reg = np.array([r["no_probe_oracle_regret"] for r in sub], dtype=float)
        gain = np.array([r["end_to_end_gain"] for r in sub], dtype=float)
        harm = np.array([1.0 if (r["action"] == "deploy" and r["end_to_end_gain"] < -1e-4) else 0.0 for r in sub])
        miss = np.array([1.0 if (r["best_cand_gain_noprobe"] >= tau and r["action"] == "keep") else 0.0 for r in sub])
        abst = np.array([1.0 if r["abstained"] else 0.0 for r in sub])
        probe = np.array([float(r["probe_used"]) for r in sub])
        return {
            "n": len(sub),
            "regret": float(reg.mean()),
            "end_to_end_gain": float(gain.mean()),
            "harmful_switch_rate": float(harm.mean()),
            "missed_gain_rate": float(miss.mean()),
            "abstain_rate": float(abst.mean()),
            "mean_probe_used": float(probe.mean()),
        }

    summary = []
    for aud, arows in sorted(by_aud.items()):
        m_all = _agg_metrics(arows)
        seen_rows = [r for r in arows if not r.get("held_out", False)]
        held_rows = [r for r in arows if r.get("held_out", False)]
        m_seen = _agg_metrics(seen_rows)
        m_held = _agg_metrics(held_rows)
        clusters = {rt: np.array([r["no_probe_oracle_regret"] for r in arows if r["root"] == rt]) for rt in roots}
        clusters = {k: v for k, v in clusters.items() if len(v)}
        if len(clusters) > 1:
            pt, lo, hi = cluster_bootstrap_ci(clusters, np.mean, seed=seed, n_boot=n_boot)
        else:
            pt = float(m_all["regret"])
            lo = hi = pt
        fam_regs = {}
        for f in fams:
            frows = [r for r in arows if r["family"] == f]
            if frows:
                fam_regs[f] = float(np.mean([r["no_probe_oracle_regret"] for r in frows]))
        worst_fam = max(fam_regs.items(), key=lambda kv: kv[1]) if fam_regs else ("–", 0.0)
        stat_fams = [v for k, v in fam_regs.items() if k in ("frozen", "frozen_stochastic")]
        adap_fams = [v for k, v in fam_regs.items() if k not in ("frozen", "frozen_stochastic")]
        bal_reg = (
            0.5 * float(np.mean(stat_fams)) + 0.5 * float(np.mean(adap_fams))
            if (stat_fams and adap_fams)
            else float(m_all["regret"])
        )
        uses_g2 = any(bool(r.get("uses_g2", False)) for r in arows)
        summary.append({
            "auditor": aud,
            "uses_g2": uses_g2,
            **m_all,
            "balanced_50_50_regret": bal_reg,
            "regret_ci": [lo, hi],
            "seen_regret": m_seen.get("regret", float("nan")),
            "heldout_regret": m_held.get("regret", float("nan")),
            "heldout_harm_rate": m_held.get("harmful_switch_rate", float("nan")),
            "worst_family": worst_fam[0],
            "worst_family_regret": worst_fam[1],
            "by_family": fam_regs,
            "n_roots": len(roots),
        })
    summary.sort(key=lambda r: (r["balanced_50_50_regret"], r["regret"], r["harmful_switch_rate"]))
    for idx, r in enumerate(summary, start=1):
        r["rank"] = idx
    return {
        "task": "T2",
        "horizon": int(rows[0]["horizon"]),
        "probe_budget": int(rows[0]["probe_budget"]),
        "tau": tau,
        "roots": roots,
        "families": fams,
        "heldout_families": sorted({r["family"] for r in rows if r.get("held_out", False)}),
        "summary": summary,
    }


def adaptive_leaderboard_markdown(board: dict) -> str:
    lines = [
        f"## Track B (T2): Adaptive Deployment Benchmark — horizon H = {board['horizon']:,}, probe budget B = {board['probe_budget']:,}, τ = {board['tau']}",
        "",
        f"Scored over {len(board['roots'])} independent test roots and {len(board['families'])} rival families (held-out: {', '.join(board['heldout_families']) or 'none'}). Ranked by balanced 50/50 stationary-vs-adaptive regret so adaptive-heavy family counts do not bias rankings; probe profits are charged to return.",
        "",
        "| Rank | Auditor | Uses g2? | Balanced 50/50 Regret ↓ | Raw Regret [95% CI] | E2E Gain ↑ | Harmful switch | Abstain | Seen regret | Held-out regret | Worst family (regret) | n |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in board["summary"]:
        lo, hi = r["regret_ci"]
        ho = f"{r['heldout_regret']:.3f}" if np.isfinite(r["heldout_regret"]) else "–"
        ug = "yes" if r.get("uses_g2") else "no"
        lines.append(
            f"| {r['rank']} | {r['auditor']} | {ug} | {r['balanced_50_50_regret']:.3f} | "
            f"{r['regret']:.3f} [{lo:.3f}, {hi:.3f}] | {r['end_to_end_gain']:+.3f} | "
            f"{r['harmful_switch_rate']:.3f} | {r['abstain_rate']:.3f} | "
            f"{r['seen_regret']:.3f} | {ho} | {r['worst_family']} ({r['worst_family_regret']:.3f}) | {r['n']} |"
        )
    lines += [
        "",
        "### End-to-end regret by rival family (lower is better)",
        "",
        "| Auditor | " + " | ".join(board["families"]) + " |",
        "|---|" + "---|" * len(board["families"]),
    ]
    for r in board["summary"]:
        cells = [f"{r['by_family'].get(f, float('nan')):.3f}" for f in board["families"]]
        lines.append(f"| {r['auditor']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_adaptive_leaderboard(rows_path: Path | str, out_md: Path | str, out_json: Path | str | None = None) -> dict:
    rows = [json.loads(line) for line in Path(rows_path).read_text().splitlines() if line.strip()]
    board = build_adaptive_leaderboard(rows)
    Path(out_md).write_text(adaptive_leaderboard_markdown(board))
    if out_json is not None:
        dump_json(board, out_json)
    return board
