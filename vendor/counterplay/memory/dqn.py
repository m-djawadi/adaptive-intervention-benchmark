"""A DQN pricing agent whose greedy policy is read out on every state and audited exactly.

Each firm has its own network (independent learners): one-hot inputs for the last ``k``
price pairs (``2·k·m`` inputs, ``2k`` of them active), one hidden ReLU layer, ``m``
outputs. It learns with experience replay, a target network copied every
``target_every`` periods, the Huber loss and Adam, and explores ε-greedily with
``ε_t = exp(−β t)`` as the paper's Q-learners do. During training the learning rate is
annealed with exploration, ``lr_t = lr · exp(−β t)``: with a constant rate the shared
weights keep moving and the policy read out on unvisited states never settles. A rival
that keeps learning after the audit (:func:`dqn_live_rival`) learns at the full rate
``lr``, as the paper's live Q-learners keep their step size α. The output bias starts at the paper's
initial Q (discounted payoff against a uniformly random rival) and the output weights near
zero, so a network starts where a Q-table does.

Because the input is the same finite state as the Q-learner's, the network's greedy
policy can be evaluated on all ``m^(2k)`` states, which is all the paper's audits need.
Training stops when that read-out policy has not changed for ``stable_checks``
consecutive read-outs ``check_every`` periods apart (100,000 periods by default, the
paper's convergence window), or at ``max_periods``.

All loops are compiled with Numba (required for this module) and are deterministic given
the seed on a given machine.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from ..paper.core import greedy
from ..paper.market import PAPER_DEFAULTS
from .market import MemoryMarket

__all__ = [
    "DQNConfig",
    "DQNAgent",
    "DQNPair",
    "train_dqn_pair",
    "dqn_live_rival",
    "dqn_rows",
    "q_table",
]

try:  # pragma: no cover - depends on the environment
    import numba

    njit = numba.njit(cache=True)
    HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    HAVE_NUMBA = False

    def njit(f):
        return f


@dataclass(frozen=True)
class DQNConfig:
    hidden: int = 64
    lr: float = 3e-4
    batch: int = 32
    buffer: int = 500_000
    learn_start: int = 1_000
    train_every: int = 4
    target_every: int = 1_000
    huber: float = 1.0
    beta: float = PAPER_DEFAULTS["beta"]
    check_every: int = 10_000
    stable_checks: int = 10
    max_periods: int = 5_000_000
    w1_scale: float = 0.5
    w2_scale: float = 0.01
    b1_init: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------- kernels
@njit
def _features(s, k, m, m2, out):
    """Indices of the 2k active one-hot inputs of state ``s`` (newest pair first)."""
    div = 1
    for _ in range(k - 1):
        div *= m2
    for j in range(k):
        pair = (s // div) % m2
        a1 = pair // m
        a2 = pair - a1 * m
        out[2 * j] = j * 2 * m + a1
        out[2 * j + 1] = j * 2 * m + m + a2
        div //= m2


@njit
def _forward(theta, feats, nf, H, m, oW1, ob1, oW2, ob2, hpre, h, q):
    for u in range(H):
        hpre[u] = theta[ob1 + u]
    for i in range(nf):
        base = oW1 + feats[i] * H
        for u in range(H):
            hpre[u] += theta[base + u]
    for u in range(H):
        h[u] = hpre[u] if hpre[u] > 0.0 else 0.0
    for a in range(m):
        q[a] = theta[ob2 + a]
    for u in range(H):
        hu = h[u]
        if hu != 0.0:
            base = oW2 + u * m
            for a in range(m):
                q[a] += hu * theta[base + a]


@njit
def _argmax_first(q, m):
    best = q[0]
    arg = 0
    for j in range(1, m):
        if q[j] > best:
            best = q[j]
            arg = j
    return arg


@njit
def _greedy_action(theta, s, k, m, m2, H, oW1, ob1, oW2, ob2, feats, hpre, h, q):
    _features(s, k, m, m2, feats)
    _forward(theta, feats, 2 * k, H, m, oW1, ob1, oW2, ob2, hpre, h, q)
    return _argmax_first(q, m)


@njit
def _target_value(
    target, tv, tstamp, version, s2, k, m, m2, H, oW1, ob1, oW2, ob2, feats, hpre, h, q
):
    """max_a Q_target(s2, a), computed once per state and target copy (states are discrete)."""
    if tstamp[s2] != version:
        _features(s2, k, m, m2, feats)
        _forward(target, feats, 2 * k, H, m, oW1, ob1, oW2, ob2, hpre, h, q)
        tv[s2] = q[_argmax_first(q, m)]
        tstamp[s2] = version
    return tv[s2]


@njit
def _train_step(
    theta, target, am, av, adam_t, grad, bs, ba, br, bs2, size, batch, k, m, m2, H, delta, lr,
    huber, oW1, ob1, oW2, ob2, feats, hpre, h, q, tv, tstamp, version,
):  # fmt: skip
    """One Adam step on a minibatch drawn uniformly from the first ``size`` transitions."""
    n = theta.shape[0]
    for p in range(n):
        grad[p] = 0.0
    nf = 2 * k
    inv = 1.0 / batch
    for _b in range(batch):
        j = np.random.randint(size)
        s = bs[j]
        a = ba[j]
        y = br[j] + delta * _target_value(target, tv, tstamp, version, bs2[j], k, m, m2, H, oW1, ob1, oW2,
                                           ob2, feats, hpre, h, q)  # fmt: skip
        _features(s, k, m, m2, feats)
        for u in range(H):
            hpre[u] = theta[ob1 + u]
        for i in range(nf):
            base = oW1 + feats[i] * H
            for u in range(H):
                hpre[u] += theta[base + u]
        qa = theta[ob2 + a]
        for u in range(H):
            if hpre[u] > 0.0:
                h[u] = hpre[u]
                qa += hpre[u] * theta[oW2 + u * m + a]
            else:
                h[u] = 0.0
        e = qa - y
        if e > huber:
            e = huber
        elif e < -huber:
            e = -huber
        g = e * inv
        grad[ob2 + a] += g
        for u in range(H):
            if h[u] > 0.0:
                grad[oW2 + u * m + a] += g * h[u]
                dpre = g * theta[oW2 + u * m + a]
                grad[ob1 + u] += dpre
                for i in range(nf):
                    grad[oW1 + feats[i] * H + u] += dpre
    adam_t[0] += 1
    t = adam_t[0]
    b1 = 0.9
    b2 = 0.999
    lr_t = lr * math.sqrt(1.0 - b2**t) / (1.0 - b1**t)
    for p in range(n):
        gp = grad[p]
        if -1e-30 < gp < 1e-30:
            gp = 0.0
        mp = b1 * am[p] + (1.0 - b1) * gp
        vp = b2 * av[p] + (1.0 - b2) * gp * gp
        # flush values that would otherwise decay through the denormal range, which is slow
        if -1e-30 < mp < 1e-30:
            mp = 0.0
        if vp < 1e-60:
            vp = 0.0
        am[p] = mp
        av[p] = vp
        theta[p] -= lr_t * mp / (math.sqrt(vp) + 1e-8)


@njit
def _pair_chunk(
    seed, th1, tg1, am1, av1, th2, tg2, am2, av2, adam_t1, adam_t2, grad, bs, ba1, ba2, br1, br2,
    bs2, bstate, PI1, PI2, k, m, P, H, delta, beta, lr, batch, buf_cap, learn_start, train_every,
    target_every, huber, oW1, ob1, oW2, ob2, s, t0, n, tv1, ts1, tv2, ts2, version,
):  # fmt: skip
    """Both firms act ε-greedily and learn for ``n`` periods from period ``t0``; returns the state.

    ``version[0]`` counts target copies; the cached target values are valid for one copy.
    """
    np.random.seed(seed)
    m2 = m * m
    feats = np.empty(2 * k, np.int64)
    hpre = np.empty(H)
    h = np.empty(H)
    q = np.empty(m)
    for t in range(t0, t0 + n):
        eps = math.exp(-beta * t)
        if np.random.random() < eps:
            a1 = np.random.randint(m)
        else:
            a1 = _greedy_action(th1, s, k, m, m2, H, oW1, ob1, oW2, ob2, feats, hpre, h, q)
        if np.random.random() < eps:
            a2 = np.random.randint(m)
        else:
            a2 = _greedy_action(th2, s, k, m, m2, H, oW1, ob1, oW2, ob2, feats, hpre, h, q)
        s2 = (a1 * m + a2) * P + s // m2
        ptr = bstate[1]
        bs[ptr] = s
        ba1[ptr] = a1
        ba2[ptr] = a2
        br1[ptr] = PI1[a1, a2]
        br2[ptr] = PI2[a1, a2]
        bs2[ptr] = s2
        bstate[1] = (ptr + 1) % buf_cap
        if bstate[0] < buf_cap:
            bstate[0] += 1
        if bstate[0] >= learn_start and t % train_every == 0:
            lr_t = lr * eps
            _train_step(th1, tg1, am1, av1, adam_t1, grad, bs, ba1, br1, bs2, bstate[0], batch, k, m, m2, H,
                        delta, lr_t, huber, oW1, ob1, oW2, ob2, feats, hpre, h, q, tv1, ts1, version[0])  # fmt: skip
            _train_step(th2, tg2, am2, av2, adam_t2, grad, bs, ba2, br2, bs2, bstate[0], batch, k, m, m2, H,
                        delta, lr_t, huber, oW1, ob1, oW2, ob2, feats, hpre, h, q, tv2, ts2, version[0])  # fmt: skip
        if t % target_every == 0:
            tg1[:] = th1
            tg2[:] = th2
            version[0] += 1
        s = s2
    return s


@njit
def _live_chunk(
    seed, th2, tg2, am2, av2, adam_t2, grad, bs, ba2, br2, bs2, bstate, hfix, PI1, PI2, k, m, P, H,
    delta, eps0, beta, lr, batch, buf_cap, learn_start, train_every, target_every, huber, oW1, ob1,
    oW2, ob2, s, T, tail, tv2, ts2, version,
):  # fmt: skip
    """Firm 1 plays ``hfix``; firm 2 keeps learning with ``ε_t = ε0 exp(−β t)`` for ``T`` periods.

    Returns firm 1's and firm 2's average profit over the last ``tail`` periods and the final state.
    """
    np.random.seed(seed)
    m2 = m * m
    feats = np.empty(2 * k, np.int64)
    hpre = np.empty(H)
    h = np.empty(H)
    q = np.empty(m)
    u1 = 0.0
    u2 = 0.0
    for t in range(T):
        eps = eps0 * math.exp(-beta * t)
        if eps > 0.0 and np.random.random() < eps:
            a2 = np.random.randint(m)
        else:
            a2 = _greedy_action(th2, s, k, m, m2, H, oW1, ob1, oW2, ob2, feats, hpre, h, q)
        a1 = hfix[s]
        s2 = (a1 * m + a2) * P + s // m2
        ptr = bstate[1]
        bs[ptr] = s
        ba2[ptr] = a2
        br2[ptr] = PI2[a1, a2]
        bs2[ptr] = s2
        bstate[1] = (ptr + 1) % buf_cap
        if bstate[0] < buf_cap:
            bstate[0] += 1
        if bstate[0] >= learn_start and t % train_every == 0:
            _train_step(th2, tg2, am2, av2, adam_t2, grad, bs, ba2, br2, bs2, bstate[0], batch, k, m, m2, H,
                        delta, lr, huber, oW1, ob1, oW2, ob2, feats, hpre, h, q, tv2, ts2, version[0])  # fmt: skip
        if t % target_every == 0:
            tg2[:] = th2
            version[0] += 1
        if t >= T - tail:
            u1 += PI1[a1, a2]
            u2 += PI2[a1, a2]
        s = s2
    return u1 / tail, u2 / tail, s


@njit
def _q_table(theta, S, k, m, H, oW1, ob1, oW2, ob2):
    m2 = m * m
    Q = np.empty((S, m))
    feats = np.empty(2 * k, np.int64)
    hpre = np.empty(H)
    h = np.empty(H)
    q = np.empty(m)
    for s in range(S):
        _features(s, k, m, m2, feats)
        _forward(theta, feats, 2 * k, H, m, oW1, ob1, oW2, ob2, hpre, h, q)
        for a in range(m):
            Q[s, a] = q[a]
    return Q


# ----------------------------------------------------------------------------- python side
def _offsets(D: int, H: int, m: int) -> tuple[int, int, int, int, int]:
    oW1 = 0
    ob1 = D * H
    oW2 = ob1 + H
    ob2 = oW2 + H * m
    return oW1, ob1, oW2, ob2, ob2 + m


@dataclass
class DQNAgent:
    """One firm's network, its target copy and its Adam state (flat arrays)."""

    theta: np.ndarray
    target: np.ndarray
    adam_m: np.ndarray
    adam_v: np.ndarray
    adam_t: np.ndarray

    def copy(self) -> DQNAgent:
        return DQNAgent(
            *(a.copy() for a in (self.theta, self.target, self.adam_m, self.adam_v, self.adam_t))
        )


@dataclass
class DQNPair:
    """Both firms' agents and the replay buffer they share (each learns from its own price)."""

    mm: MemoryMarket
    cfg: DQNConfig
    agents: list[DQNAgent]
    buf: dict = field(default_factory=dict)
    state: int = 0
    periods: int = 0
    converged: bool = False
    changes: list = field(default_factory=list)

    @property
    def offsets(self):
        return _offsets(2 * self.mm.k * self.mm.m, self.cfg.hidden, self.mm.m)

    def q(self, firm: int) -> np.ndarray:
        oW1, ob1, oW2, ob2, _ = self.offsets
        return _q_table(
            self.agents[firm].theta,
            self.mm.S,
            self.mm.k,
            self.mm.m,
            self.cfg.hidden,
            oW1,
            ob1,
            oW2,
            ob2,
        )

    def greedy(self, firm: int) -> np.ndarray:
        return greedy(self.q(firm))


def q_table(mm: MemoryMarket, cfg: DQNConfig, theta: np.ndarray) -> np.ndarray:
    oW1, ob1, oW2, ob2, _ = _offsets(2 * mm.k * mm.m, cfg.hidden, mm.m)
    return _q_table(theta, mm.S, mm.k, mm.m, cfg.hidden, oW1, ob1, oW2, ob2)


def _init_agent(mm: MemoryMarket, cfg: DQNConfig, firm: int, rng: np.random.Generator) -> DQNAgent:
    m, H, k = mm.m, cfg.hidden, mm.k
    D = 2 * k * m
    oW1, ob1, oW2, ob2, n = _offsets(D, H, m)
    theta = np.zeros(n)
    theta[oW1:ob1] = rng.normal(0.0, cfg.w1_scale / math.sqrt(2 * k), D * H)
    theta[ob1:oW2] = cfg.b1_init
    theta[oW2:ob2] = rng.normal(0.0, cfg.w2_scale, H * m)
    q0 = (mm.PI1.mean(axis=1) if firm == 0 else mm.PI2.mean(axis=0)) / (1 - mm.delta)
    theta[ob2:] = q0
    return DQNAgent(theta, theta.copy(), np.zeros(n), np.zeros(n), np.zeros(1, np.int64))


def _new_buffer(cap: int) -> dict:
    return dict(
        s=np.zeros(cap, np.int64), a1=np.zeros(cap, np.int64), a2=np.zeros(cap, np.int64),
        r1=np.zeros(cap), r2=np.zeros(cap), s2=np.zeros(cap, np.int64), state=np.zeros(2, np.int64),
    )  # fmt: skip


def _copy_buffer(buf: dict) -> dict:
    return {key: v.copy() for key, v in buf.items()}


def train_dqn_pair(mm: MemoryMarket, seed: int, cfg: DQNConfig = DQNConfig()) -> DQNPair:
    """Train both firms' DQNs from the paper's random start state until the read-out policy is stable."""
    if not HAVE_NUMBA:  # pragma: no cover
        raise RuntimeError("the DQN learner needs Numba")
    rng = np.random.default_rng([int(seed), 7_001])
    agents = [_init_agent(mm, cfg, 0, rng), _init_agent(mm, cfg, 1, rng)]
    pair = DQNPair(mm=mm, cfg=cfg, agents=agents, buf=_new_buffer(cfg.buffer))
    pair.state = int(rng.integers(mm.S))
    oW1, ob1, oW2, ob2, n = pair.offsets
    grad = np.zeros(n)
    a1, a2 = agents
    b = pair.buf
    tv1, tv2 = np.zeros(mm.S), np.zeros(mm.S)
    ts1, ts2 = np.full(mm.S, -1, np.int64), np.full(mm.S, -1, np.int64)
    version = np.zeros(1, np.int64)
    prev = (pair.greedy(0), pair.greedy(1))
    stable = 0
    t = 0
    chunk = 0
    while t < cfg.max_periods:
        n_t = min(cfg.check_every, cfg.max_periods - t)
        pair.state = int(_pair_chunk(
            (int(seed) * 1_000_003 + chunk) % 2**32, a1.theta, a1.target, a1.adam_m, a1.adam_v, a2.theta, a2.target,
            a2.adam_m, a2.adam_v, a1.adam_t, a2.adam_t, grad, b["s"], b["a1"], b["a2"], b["r1"], b["r2"],
            b["s2"], b["state"], mm.PI1, mm.PI2, mm.k, mm.m, mm.P, cfg.hidden, mm.delta, cfg.beta, cfg.lr,
            cfg.batch, cfg.buffer, cfg.learn_start, cfg.train_every, cfg.target_every, cfg.huber, oW1, ob1,
            oW2, ob2, pair.state, t, n_t, tv1, ts1, tv2, ts2, version,
        ))  # fmt: skip
        t += n_t
        chunk += 1
        cur = (pair.greedy(0), pair.greedy(1))
        changed = int(np.sum(cur[0] != prev[0]) + np.sum(cur[1] != prev[1]))
        pair.changes.append(changed)
        stable = stable + 1 if changed == 0 else 0
        prev = cur
        if stable >= cfg.stable_checks:
            pair.converged = True
            break
    pair.periods = t
    return pair


def dqn_live_rival(
    pair: DQNPair, seed: int, h: np.ndarray, *, eps0: float, beta: float, T: int, tail: int
) -> tuple[float, float, int, np.ndarray]:
    """Firm 2 keeps learning from a copy of its trained state while firm 1 plays ``h``.

    Returns firm 1's and firm 2's average profit over the last ``tail`` periods, the final
    state and firm 2's greedy policy at the end. The trained pair is left unchanged.
    """
    mm, cfg = pair.mm, pair.cfg
    ag = pair.agents[1].copy()
    b = _copy_buffer(pair.buf)
    oW1, ob1, oW2, ob2, n = pair.offsets
    grad = np.zeros(n)
    u1, u2, sf = _live_chunk(
        int(seed) % 2**32, ag.theta, ag.target, ag.adam_m, ag.adam_v, ag.adam_t, grad, b["s"], b["a2"], b["r2"],
        b["s2"], b["state"], np.ascontiguousarray(h, dtype=np.int64), mm.PI1, mm.PI2, mm.k, mm.m, mm.P,
        cfg.hidden, mm.delta, float(eps0), float(beta), cfg.lr, cfg.batch, cfg.buffer, cfg.learn_start,
        cfg.train_every, cfg.target_every, cfg.huber, oW1, ob1, oW2, ob2, int(pair.state), int(T), int(tail),
        np.zeros(mm.S), np.full(mm.S, -1, np.int64), np.zeros(1, np.int64),
    )  # fmt: skip
    g_final = greedy(q_table(mm, cfg, ag.theta))
    return float(u1), float(u2), int(sf), g_final


def dqn_rows(
    mm: MemoryMarket,
    seed: int,
    arms=("warm-exp-0", "warm-exp-0.1"),
    *,
    cfg: DQNConfig = DQNConfig(),
    T: int = 2_000_000,
    tail: int | None = None,
    live_beta: float = PAPER_DEFAULTS["beta"],
    pair: DQNPair | None = None,
) -> list[dict]:
    """Train a DQN pair and run the paper's follower audit on it; one row per rule.

    The rules are the paper's ``warm-exp-ε0`` rules: firm 2 keeps learning from its trained
    state (network, target, Adam state and replay buffer) with ``ε_t = ε0 exp(−β t)`` and the
    full learning rate, for ``T`` periods, with the paper's seeds.
    """
    from ..paper.claim1 import ARMS
    from .audit import audit_rows

    tail = T // 10 if tail is None else int(tail)
    pair = pair or train_dqn_pair(mm, seed, cfg)
    g1, g2 = pair.greedy(0), pair.greedy(1)
    order = list(ARMS)

    def live(arm, leg_i, h):
        start, explore, step, eps0, _pw = ARMS[arm]
        if start != "warm" or explore != 0 or step != 0:
            raise ValueError(f"DQN rivals support the paper's warm-exp rules only, not {arm}")
        return dqn_live_rival(
            pair, int(seed) * 100_003 + 10 * order.index(arm) + leg_i, h,
            eps0=float(eps0), beta=float(live_beta), T=int(T), tail=int(tail),
        )  # fmt: skip

    base = dict(
        learner="dqn",
        beta=float(cfg.beta),
        converged=float(pair.converged),
        train_periods=int(pair.periods),
        policy_changes_last=int(pair.changes[-1]) if pair.changes else -1,
    )
    return audit_rows(mm, seed, g1, g2, pair.state, live, arms, base=base)
