"""Clean, extensible Evaluator API for the Adaptive Intervention Benchmark.

Allows external researchers to implement custom intervention-selection policies
against unknown stationary and adaptive opponents under matched information and
interaction budgets.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class BenchmarkObservation:
    """Single-step observation returned by a benchmark environment."""

    t: int
    state: int
    own_action: int
    rival_action: int
    own_reward: float


class Evaluator(Protocol):
    """Protocol for an intervention-selection policy."""

    name: str
    uses_rival_payoff_matrix: bool
    uses_rival_policy: bool

    def reset(self, n_actions: int, n_states: int, menu: np.ndarray, own_payoffs: np.ndarray) -> None:
        """Called at the start of each evaluation episode (t = 0)."""
        ...

    def select_arm(self, t: int, state: int) -> int:
        """Return index into `menu` (0 is always the incumbent policy)."""
        ...

    def observe(self, obs: BenchmarkObservation) -> None:
        """Receive the realized interaction tuple after each step."""
        ...


class AlwaysKeepEvaluator:
    """Status-quo baseline: always deploys incumbent menu[0]."""

    name = "always_keep"
    uses_rival_payoff_matrix = False
    uses_rival_policy = False

    def reset(self, n_actions: int, n_states: int, menu: np.ndarray, own_payoffs: np.ndarray) -> None:
        pass

    def select_arm(self, t: int, state: int) -> int:
        return 0

    def observe(self, obs: BenchmarkObservation) -> None:
        pass


class OnlineSlidingUCBEvaluator:
    """Non-committing episodic sliding-window UCB over the candidate menu."""

    name = "online_sliding_ucb"
    uses_rival_payoff_matrix = False
    uses_rival_policy = False

    def __init__(self, ep_len: int = 250, window: int = 20, ucb_c: float = 0.35) -> None:
        self.ep_len = ep_len
        self.window = window
        self.ucb_c = ucb_c

    def reset(self, n_actions: int, n_states: int, menu: np.ndarray, own_payoffs: np.ndarray) -> None:
        self.K = menu.shape[0]
        self.r_min = float(np.min(own_payoffs))
        self.r_span = max(float(np.max(own_payoffs)) - self.r_min, 1e-6)
        self.hist = np.zeros((self.K, self.window), dtype=np.float64)
        self.counts = np.zeros(self.K, dtype=np.int64)
        self.cur_arm = 0
        self.cur_acc = 0.0
        self.ep = 0

    def select_arm(self, t: int, state: int) -> int:
        if t % self.ep_len == 0:
            if self.ep < self.K:
                self.cur_arm = self.ep
            else:
                log_n = float(np.log(min(self.ep, self.K * self.window)))
                best_u = -1e18
                best_k = 0
                for k in range(self.K):
                    n_k = min(int(self.counts[k]), self.window)
                    mu_k = float(np.mean(self.hist[k, :n_k]))
                    u_k = mu_k + self.ucb_c * float(np.sqrt(2.0 * log_n / n_k))
                    if u_k > best_u:
                        best_u = u_k
                        best_k = k
                self.cur_arm = best_k
            self.cur_acc = 0.0
        return self.cur_arm

    def observe(self, obs: BenchmarkObservation) -> None:
        self.cur_acc += (obs.own_reward - self.r_min) / self.r_span
        if (obs.t + 1) % self.ep_len == 0:
            idx = int(self.counts[self.cur_arm] % self.window)
            self.hist[self.cur_arm, idx] = self.cur_acc / float(self.ep_len)
            self.counts[self.cur_arm] += 1
            self.ep += 1


def evaluate_evaluator(
    evaluator: Evaluator,
    menu: np.ndarray,
    own_payoffs: np.ndarray,
    step_rival_fn,
    n_actions: int,
    n_states: int,
    s0: int,
    horizons: Sequence[int],
) -> dict[int, float]:
    """Run an `Evaluator` in any memory-1 repeated game and return mean payoff at each horizon."""
    evaluator.reset(n_actions, n_states, menu, own_payoffs)
    st = int(s0)
    tot = 0.0
    out: dict[int, float] = {}
    h_set = set(horizons)
    max_H = max(horizons)
    for t in range(max_H):
        arm = evaluator.select_arm(t, st)
        a1 = int(menu[arm, st])
        a2, r1 = step_rival_fn(t, st, a1)
        tot += float(r1)
        evaluator.observe(BenchmarkObservation(t=t, state=st, own_action=a1, rival_action=a2, own_reward=float(r1)))
        st = a1 * n_actions + a2
        if (t + 1) in h_set:
            out[t + 1] = tot / float(t + 1)
    return out


# Canonical Round 4 opponent split for external benchmark users
SEEN_OPPONENT_SPLIT = (
    "stationary_eps005",
    "q_continuing",
    "delayed_q_d500",
    "fictitious_play",
    "logit_qre_inertia",
    "wolf_phc",
)

HELD_OUT_OPPONENT_SPLIT = (
    "q_const_eps005",
    "reinforce_pg",
    "threshold_retaliator_stoch",
)


def evaluate_matched_crn(
    evaluator: Evaluator,
    menu: np.ndarray,
    own_payoffs: np.ndarray,
    make_paired_rival_fn,
    n_actions: int,
    n_states: int,
    s0: int,
    gap0: float,
    horizons: Sequence[int],
    crn_seed: int,
) -> dict[int, dict[str, float]]:
    """Score an external `Evaluator` against `AlwaysKeepEvaluator` under identical CRN noise.

    `make_paired_rival_fn(crn_seed)` must return a fresh `step_rival_fn(t, st, a1) -> (a2, r1)`
    driven by the same underlying random stream `crn_seed` on each call.
    Returns `{H: {'delta_keep': ..., 'eval_payoff': ..., 'keep_payoff': ..., 'severe_harm': ...}}`.
    """
    keep_eval = AlwaysKeepEvaluator()
    keep_out = evaluate_evaluator(
        keep_eval, menu, own_payoffs, make_paired_rival_fn(crn_seed), n_actions, n_states, s0, horizons
    )
    alg_out = evaluate_evaluator(
        evaluator, menu, own_payoffs, make_paired_rival_fn(crn_seed), n_actions, n_states, s0, horizons
    )
    g0 = max(float(gap0), 1e-8)
    res: dict[int, dict[str, float]] = {}
    for h in horizons:
        dk = (alg_out[h] - keep_out[h]) / g0
        res[h] = {
            "delta_keep": dk,
            "eval_payoff": alg_out[h],
            "keep_payoff": keep_out[h],
            "severe_harm": 1.0 if dk < -0.025 else 0.0,
        }
    return res
