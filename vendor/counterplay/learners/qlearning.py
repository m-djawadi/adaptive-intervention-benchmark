"""Tabular Q-learning in the style of Calvano et al. (2020), plus the paper's live-rival variants.

Two exploration schedules are supported:

- ``"exp"``: ε_t = ε₀ e^{−βt} (Calvano et al.; total exploration is finite: E_fin),
- ``"count"``: ε = min{1, ε₀ (1 + N(s))^{−p}} with N(s) the visits to the current
  state (never-ending exploration: E_∞ of Proposition 1).

and two step-size rules: constant α, or Robbins–Monro ``α(n) = α (1 + n/1000)^{−0.6}``
with n the earlier updates of the same (state, action) pair.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ..games.base import RepeatedGame
from ..oracle.core import best_response
from ..oracle.cycles import limit_cycle
from ._kernels import get_kernel

__all__ = [
    "QLearningConfig",
    "QLearningState",
    "RunStats",
    "LiveResult",
    "initial_q",
    "new_state",
    "run_qlearning",
    "train_pair",
    "live_gain",
]

_EXPLORE = {"exp": 0, "count": 1}
_STEP = {"constant": 0, "rm": 1}


@dataclass(frozen=True)
class QLearningConfig:
    alpha: float = 0.15
    beta: float = 4e-6
    epsilon0: float = 1.0
    exploration: str = "exp"
    count_power: float = 0.25
    step: str = "constant"
    init: str = "calvano"

    def __post_init__(self) -> None:
        if self.exploration not in _EXPLORE:
            raise ValueError(f"exploration must be one of {sorted(_EXPLORE)}")
        if self.step not in _STEP:
            raise ValueError(f"step must be one of {sorted(_STEP)}")
        if self.init not in ("calvano", "flat"):
            raise ValueError("init must be 'calvano' or 'flat'")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must lie in (0, 1]")
        if self.epsilon0 < 0:
            raise ValueError("epsilon0 must be non-negative")


def initial_q(game: RepeatedGame, player: int, init: str = "calvano") -> np.ndarray:
    """Initial Q-table of shape ``(S, m_player)``.

    ``"calvano"``: the discounted payoff against a uniformly random rival, the
    same in every state. ``"flat"``: every entry equal to the mean of those
    values, so every greedy choice starts as a tie.
    """
    P, _ = game.focal_view(player)
    base = P.mean(axis=1) / (1.0 - game.discount)
    S = game.n_states
    if init == "calvano":
        return np.tile(base, (S, 1))
    if init == "flat":
        return np.full((S, P.shape[0]), base.mean())
    raise ValueError("init must be 'calvano' or 'flat'")


@dataclass
class QLearningState:
    """Mutable learning state of both players."""

    q: list[np.ndarray]
    greedy: list[np.ndarray]
    visits: np.ndarray
    nupd: list[np.ndarray]
    state: int
    t: int = 0
    stable: int = 0

    def copy(self) -> QLearningState:
        return copy.deepcopy(self)

    def restart_clock(self, players=(0, 1)) -> None:
        """Restart exploration time and counts, as when a rival resumes learning."""
        self.t = 0
        self.stable = 0
        self.visits[:] = 0
        for i in players:
            self.nupd[i][:] = 0


def new_state(game: RepeatedGame, configs, s0: int) -> QLearningState:
    q = [initial_q(game, i, configs[i].init) for i in (0, 1)]
    return QLearningState(
        q=q,
        greedy=[np.argmax(q[i], axis=1).astype(np.int64) for i in (0, 1)],
        visits=np.zeros(game.n_states, dtype=np.int64),
        nupd=[np.zeros_like(q[i], dtype=np.int64) for i in (0, 1)],
        state=int(s0),
    )


@dataclass(frozen=True)
class RunStats:
    periods: int
    converged: bool
    mean_profits: np.ndarray | None
    n_recorded: int


def run_qlearning(
    game: RepeatedGame,
    st: QLearningState,
    configs,
    *,
    periods: int,
    rng: np.random.Generator,
    learn=(True, True),
    fixed=(None, None),
    stable_target: int = 0,
    record_last: int = 0,
    chunk: int = 100_000,
    use_numba: bool | None = None,
) -> RunStats:
    """Advance ``st`` by up to ``periods`` periods (in place).

    A player with ``learn[i] = False`` plays ``fixed[i]`` (a deterministic
    policy) and does not update. With ``stable_target > 0`` the run stops once
    neither greedy policy has changed for that many consecutive periods (the
    Calvano et al. stopping rule). Profits are averaged over the last
    ``record_last`` periods of the run.
    """
    kernel = get_kernel("qlearning", use_numba=use_numba)
    S = game.n_states
    m0, m1 = game.n_actions
    fixed_arr = []
    for i in (0, 1):
        if learn[i]:
            fixed_arr.append(np.zeros(S, dtype=np.int64))
        else:
            if fixed[i] is None:
                raise ValueError(f"player {i} does not learn, so it needs a fixed policy")
            fixed_arr.append(np.ascontiguousarray(fixed[i], dtype=np.int64))
    explore_kind = np.array([_EXPLORE[c.exploration] for c in configs], dtype=np.int64)
    eps0 = np.array([c.epsilon0 for c in configs], dtype=float)
    beta = np.array([c.beta for c in configs], dtype=float)
    power = np.array([c.count_power for c in configs], dtype=float)
    step_kind = np.array([_STEP[c.step] for c in configs], dtype=np.int64)
    alpha = np.array([c.alpha for c in configs], dtype=float)
    p0 = np.ascontiguousarray(game.payoffs[0])
    p1 = np.ascontiguousarray(game.payoffs[1])
    rec = np.zeros(2)
    rec_n = 0
    start_t = st.t
    rec_from = start_t + periods - record_last if record_last > 0 else np.iinfo(np.int64).max
    remaining = periods
    converged = stable_target > 0 and st.stable >= stable_target
    while remaining > 0 and not converged:
        n = min(chunk, remaining)
        u_exp = rng.random((n, 2))
        u_act = np.stack([rng.integers(0, m0, n), rng.integers(0, m1, n)], axis=1).astype(np.int64)
        s, done, stable, rec_n = kernel(
            p0, p1, st.q[0], st.q[1], st.greedy[0], st.greedy[1],
            int(learn[0]), int(learn[1]), fixed_arr[0], fixed_arr[1],
            explore_kind, eps0, beta, power, step_kind, alpha,
            st.visits, st.nupd[0], st.nupd[1], u_exp, u_act, game.discount,
            int(st.state), int(st.t), int(st.stable), int(stable_target), int(rec_from), rec, int(rec_n),
        )  # fmt: skip
        st.state = int(s)
        st.t += int(done)
        st.stable = int(stable)
        remaining -= int(done)
        converged = stable_target > 0 and st.stable >= stable_target
    mean = rec / rec_n if rec_n > 0 else None
    return RunStats(
        periods=st.t - start_t, converged=converged, mean_profits=mean, n_recorded=int(rec_n)
    )


@dataclass
class PairResult:
    state: QLearningState
    converged: bool
    periods: int
    seed: int
    configs: tuple = field(default_factory=tuple)


def train_pair(
    game: RepeatedGame,
    configs: tuple[QLearningConfig, QLearningConfig] | None = None,
    *,
    seed: int | np.random.SeedSequence,
    max_periods: int = 20_000_000,
    stable_periods: int = 100_000,
    chunk: int = 100_000,
    s0: int | None = None,
    use_numba: bool | None = None,
) -> PairResult:
    """Train two Q-learners together until the Calvano stopping rule fires or ``max_periods``."""
    if configs is None:
        configs = (QLearningConfig(), QLearningConfig())
    rng = np.random.default_rng(seed)
    start = int(rng.integers(game.n_states)) if s0 is None else int(s0)
    st = new_state(game, configs, start)
    stats = run_qlearning(
        game,
        st,
        configs,
        periods=max_periods,
        rng=rng,
        stable_target=stable_periods,
        chunk=chunk,
        use_numba=use_numba,
    )
    return PairResult(
        state=st,
        converged=stats.converged,
        periods=stats.periods,
        seed=int(seed) if isinstance(seed, (int, np.integer)) else -1,
        configs=tuple(configs),
    )


@dataclass(frozen=True)
class LiveResult:
    """Deviation against a rival that keeps learning, paired with a no-deviation control."""

    delta_deviation: np.ndarray
    delta_control: np.ndarray
    rival_greedy_deviation: np.ndarray
    rival_greedy_control: np.ndarray
    rival_at_br_deviation: bool
    rival_at_br_control: bool
    deviator: int

    @property
    def gain(self) -> float:
        i = self.deviator
        return float(self.delta_deviation[i] - self.delta_control[i])


def _at_best_response(
    game: RepeatedGame, rival: int, leader: np.ndarray, rival_policy: np.ndarray, s0: int
) -> bool:
    """Whether the rival plays its exact best response on the cycle it ends on."""
    br = best_response(game, rival, leader)
    pair = (leader, rival_policy) if rival == 1 else (rival_policy, leader)
    cyc = limit_cycle(game, *pair, s0).cycle
    q = br.q
    best = q.max(axis=1)
    scale = max(1.0, float(np.abs(br.value).max()))
    return all(q[s, rival_policy[s]] >= best[s] - 1e-9 * scale for s in cyc)


def live_gain(
    game: RepeatedGame,
    pair: QLearningState,
    deviator: int,
    deviation: np.ndarray,
    rival_config: QLearningConfig,
    *,
    periods: int,
    record_last: int,
    seed: int | np.random.SeedSequence,
    restart_clock: bool = True,
    rival_table: np.ndarray | None = None,
    use_numba: bool | None = None,
) -> LiveResult:
    """Long-run gain of ``deviation`` against a rival that keeps learning.

    Both legs start from the converged pair: in the deviation leg the deviator
    plays ``deviation``; in the control leg it keeps its learned greedy policy.
    The rival resumes learning with ``rival_config`` (clock restarted by
    default), from its converged table or from ``rival_table``. Both legs use
    the same random stream, so the comparison is paired.
    """
    rival = 1 - deviator
    control = pair.greedy[deviator].copy()
    configs = [rival_config, rival_config]
    out = {}
    for leg, own in (("deviation", np.asarray(deviation, dtype=np.int64)), ("control", control)):
        st = pair.copy()
        if rival_table is not None:
            st.q[rival] = np.array(rival_table, dtype=float, copy=True)
            st.greedy[rival] = np.argmax(st.q[rival], axis=1).astype(np.int64)
        if restart_clock:
            st.restart_clock(players=(rival,))
        rng = np.random.default_rng(seed)
        learn = [False, False]
        learn[rival] = True
        fixed = [None, None]
        fixed[deviator] = own
        stats = run_qlearning(
            game, st, configs, periods=periods, rng=rng, learn=tuple(learn), fixed=tuple(fixed),
            record_last=record_last, use_numba=use_numba,
        )  # fmt: skip
        delta = np.array([game.delta_units(stats.mean_profits[i], i) for i in (0, 1)])
        at_br = _at_best_response(game, rival, own, st.greedy[rival], st.state)
        out[leg] = (delta, st.greedy[rival].copy(), at_br)
    return LiveResult(
        delta_deviation=out["deviation"][0],
        delta_control=out["control"][0],
        rival_greedy_deviation=out["deviation"][1],
        rival_greedy_control=out["control"][1],
        rival_at_br_deviation=out["deviation"][2],
        rival_at_br_control=out["control"][2],
        deviator=deviator,
    )
