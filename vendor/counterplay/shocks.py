"""The paper's market with stochastic demand: two demand levels both firms observe, audited exactly.

Each period demand is low or high. Both firms see the current level before they price, and the level
switches with probability ``RHO`` each period, independently of prices: market size follows a symmetric
two-state Markov chain. Profits are the paper's logit profits times the level, ``LEVELS = (0.8, 1.2)``.
The levels average to 1 under the chain's stationary distribution, so the Δ scale (0 at the static Nash
profit, 1 at joint monopoly) is the paper's in expectation. Fluctuating demand of this kind is the
setting of Rotemberg and Saloner (1986), where tacit collusion is hardest to sustain when demand is high.

The state is today's level and last period's prices, ``s = z * m² + a1 * m + a2``: 2 m² = 450 states at
15 prices. Only the level moves at random, so every audit stays exact. A best response is a value
iteration over S × m with the expectation over tomorrow's level. The long-run average profit of two
fixed policies is computed from the recurrent classes of the Markov chain they induce, their stationary
distributions and the probabilities of reaching them, and the expected profit over a window by
propagating the distribution over states. :class:`ShockMarket` offers what
``experiments/candidate_sources.py`` asks of a market, so the candidate-source study runs here unchanged.

The learning loops are the paper's (:mod:`counterplay.memory._tabular`) with the level added to the
state: in training the level is drawn after both prices, from the same generator; in the live tests and
the sandbox it follows a demand path drawn beforehand, shared by every leg and candidate of a rule, so the
deviation and the control face the same demand. Numba is required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .paper._kernels import RM_N0, RM_POW
from .paper.core import greedy
from .paper.market import PAPER_DEFAULTS, paper_market

__all__ = ["ShockMarket", "LEVELS", "RHO"]

LEVELS = (0.8, 1.2)
RHO = 0.1
PROFILE_EXACT = (
    10_000  # periods propagated exactly for windowed forecasts; the rest at the long-run average
)


# ----------------------------------------------------------------------------------- kernels
def _argmax_first(row, m):
    best = row[0]
    arg = 0
    for j in range(1, m):
        if row[j] > best:
            best = row[j]
            arg = j
    return arg


def train_shocks(
    seed, alpha, beta, delta, PI1z, PI2z, Q1, Q2, m, S, rho, conv_periods, max_periods
):
    """The paper's training loop with the demand level in the state; Q1 and Q2 change in place."""
    np.random.seed(seed)
    m2 = m * m
    g1 = np.empty(S, np.int64)
    g2 = np.empty(S, np.int64)
    for s in range(S):
        g1[s] = _argmax_first(Q1[s], m)
        g2[s] = _argmax_first(Q2[s], m)
    s = np.random.randint(S)
    decay = math.exp(-beta)
    eps = 1.0
    stable = 0
    t = 0
    while t < max_periods:
        a1 = np.random.randint(m) if np.random.random() < eps else g1[s]
        a2 = np.random.randint(m) if np.random.random() < eps else g2[s]
        z = s // m2
        z_next = 1 - z if np.random.random() < rho else z
        s_next = z_next * m2 + a1 * m + a2
        Q1[s, a1] += alpha * (PI1z[z, a1, a2] + delta * Q1[s_next, g1[s_next]] - Q1[s, a1])
        Q2[s, a2] += alpha * (PI2z[z, a1, a2] + delta * Q2[s_next, g2[s_next]] - Q2[s, a2])
        n1 = _argmax_first(Q1[s], m)
        n2 = _argmax_first(Q2[s], m)
        if n1 != g1[s] or n2 != g2[s]:
            stable = 0
            g1[s] = n1
            g2[s] = n2
        else:
            stable += 1
        s = s_next
        t += 1
        eps *= decay
        if stable >= conv_periods:
            return s, t, True
    return s, t, False


def live_shocks(
    seed, Q, g_fixed, alpha0, delta, eps0, beta, explore, step, pw, PI1z, PI2z, m, S, s, T, tail,
    delay, refresh, edges, cum1, zpath,
):  # fmt: skip
    """:func:`counterplay.memory._tabular.live_rival_kx` with the demand level following ``zpath``."""
    np.random.seed(seed)
    m2 = m * m
    g = np.empty(S, np.int64)
    for i in range(S):
        g[i] = _argmax_first(Q[i], m)
    g_act = g.copy()
    Ns = np.zeros(S, np.int64)
    Nsa = np.zeros((S, m), np.int64)
    u1 = 0.0
    u2 = 0.0
    run1 = 0.0
    disc1 = 0.0
    dfac = 1.0
    j = 0
    n_edges = edges.shape[0]
    n_exp = 0
    n_exp_tail = 0
    last_change = -1
    for t in range(T):
        a1 = g_fixed[s]
        z = s // m2
        if t < delay:
            a2 = g_act[s]
            s_next = zpath[t] * m2 + a1 * m + a2
        else:
            tau = t - delay
            if refresh > 1 and tau % refresh == 0:
                for i in range(S):
                    g_act[i] = g[i]
            if explore == 0:
                eps = eps0 * math.exp(-beta * tau)
            elif explore == 1:
                eps = eps0 / (1.0 + beta * tau)
            else:
                eps = eps0 / (1.0 + Ns[s]) ** pw
                if eps > 1.0:
                    eps = 1.0
            if eps > 0.0 and np.random.random() < eps:
                a2 = np.random.randint(m)
                n_exp += 1
                if t >= T - tail:
                    n_exp_tail += 1
            elif refresh > 1:
                a2 = g_act[s]
            else:
                a2 = g[s]
            s_next = zpath[t] * m2 + a1 * m + a2
            if step == 0:
                al = alpha0
            else:
                al = alpha0 / (1.0 + Nsa[s, a2] / RM_N0) ** RM_POW
            Ns[s] += 1
            Nsa[s, a2] += 1
            Q[s, a2] += al * (PI2z[z, a1, a2] + delta * Q[s_next, g[s_next]] - Q[s, a2])
            n = _argmax_first(Q[s], m)
            if n != g[s]:
                g[s] = n
                last_change = t
        p1 = PI1z[z, a1, a2]
        if t >= T - tail:
            u1 += p1
            u2 += PI2z[z, a1, a2]
        run1 += p1
        if dfac > 1e-300:
            disc1 += dfac * p1
            dfac *= delta
        while j < n_edges and edges[j] == t + 1:
            cum1[j] = run1
            j += 1
        s = s_next
    return u1 / tail, u2 / tail, s, n_exp, last_change, n_exp_tail, disc1


def co_learn_shocks(seed, Q1, Q2, alpha, delta, eps0, beta, PI1z, PI2z, m, S, s, T, zpath):
    """Both firms keep Q-learning for ``T`` periods with the level following ``zpath``. Returns the final state."""
    np.random.seed(seed)
    m2 = m * m
    g1 = np.empty(S, np.int64)
    g2 = np.empty(S, np.int64)
    for i in range(S):
        g1[i] = _argmax_first(Q1[i], m)
        g2[i] = _argmax_first(Q2[i], m)
    for t in range(T):
        eps = eps0 * math.exp(-beta * t)
        a1 = np.random.randint(m) if np.random.random() < eps else g1[s]
        a2 = np.random.randint(m) if np.random.random() < eps else g2[s]
        z = s // m2
        s_next = zpath[t] * m2 + a1 * m + a2
        Q1[s, a1] += alpha * (PI1z[z, a1, a2] + delta * Q1[s_next, g1[s_next]] - Q1[s, a1])
        Q2[s, a2] += alpha * (PI2z[z, a1, a2] + delta * Q2[s_next, g2[s_next]] - Q2[s, a2])
        g1[s] = _argmax_first(Q1[s], m)
        g2[s] = _argmax_first(Q2[s], m)
        s = s_next
    return s


_JIT: dict = {}


def _kernel(name: str):
    if name not in _JIT:
        import numba

        argmax = numba.njit(cache=False)(_argmax_first)
        fn = {"train": train_shocks, "live": live_shocks, "co_learn": co_learn_shocks}[name]
        g = dict(fn.__globals__)
        g["_argmax_first"] = argmax
        _JIT[name] = numba.njit(cache=False)(type(fn)(fn.__code__, g, fn.__name__))
    return _JIT[name]


# ------------------------------------------------------------------------------------ market
@dataclass
class ShockSession:
    g1: np.ndarray
    g2: np.ndarray
    s0: int
    q: tuple
    q_initial: tuple
    converged: bool
    periods: int = 0
    raw: object = field(default=None, repr=False)


class ShockMarket:
    """The paper's 15-price market with two observed demand levels; the interface of the candidate study."""

    def __init__(self, m: int = 15, levels=LEVELS, rho: float = RHO):
        game = paper_market(m)
        self.game = game
        self.name = "shocks"
        self.m, self.m2 = m, m * m
        self.S = 2 * self.m2
        self.delta = float(game.discount)
        self.levels, self.rho = tuple(levels), float(rho)
        PI1 = np.asarray(game.payoffs[0], float)
        PI2 = np.asarray(game.payoffs[1], float)
        self.PI1z = np.ascontiguousarray(np.stack([lv * PI1 for lv in levels]))
        self.PI2z = np.ascontiguousarray(np.stack([lv * PI2 for lv in levels]))
        self.Pz = np.array([[1 - rho, rho], [rho, 1 - rho]])
        b = game.benchmarks
        self.nash0 = float(b.nash_profit[0])
        self.gap0 = float(b.collusive_profit[0] - b.nash_profit[0])
        self.gaps = (self.gap0, float(b.collusive_profit[1] - b.nash_profit[1]))
        p = np.asarray(game.action_values[0], float)
        self.prices = p
        self.const_low = int(np.argmax(p > b.nash_action[0]))
        self.const_high = int(np.where(p < b.collusive_action[0])[0].max())
        st = np.arange(self.S)
        self.z_of = st // self.m2
        self.last_rival = ((st % self.m2) % m).astype(np.int64)
        self.K = max(2, round(self.S / 9))
        self._zpaths: dict = {}

    # ---------------------------------------------------------------- training
    def initial_q(self):
        z = self.z_of
        Q1 = self.PI1z.mean(axis=2)[z] / (1 - self.delta)  # firm 1's price a, rival uniform
        Q2 = self.PI2z.mean(axis=1)[z] / (1 - self.delta)
        return np.ascontiguousarray(Q1), np.ascontiguousarray(Q2)

    def train(self, seed: int, max_periods: int = 50_000_000) -> ShockSession:
        Q1, Q2 = self.initial_q()
        q0 = (Q1.copy(), Q2.copy())
        s, t, conv = _kernel("train")(
            int(seed), PAPER_DEFAULTS["alpha"], PAPER_DEFAULTS["beta"], self.delta, self.PI1z, self.PI2z, Q1, Q2,
            self.m, self.S, self.rho, int(PAPER_DEFAULTS["conv_periods"]), int(max_periods),
        )  # fmt: skip
        return ShockSession(g1=greedy(Q1), g2=greedy(Q2), s0=int(s), q=(Q1, Q2), q_initial=q0, converged=bool(conv),
                            periods=int(t))  # fmt: skip

    # ---------------------------------------------------------------- exact oracles
    def _cont(self, V: np.ndarray) -> np.ndarray:
        """``C[z, pair]``: expected value tomorrow given today's level z and today's price pair."""
        return self.Pz @ V.reshape(2, self.m2)

    def _arrays(self, focal: int, g_rival):
        """Stage payoff and tomorrow's price pair for each state and own price of ``focal``."""
        g = np.asarray(g_rival, dtype=np.int64)[:, None]
        own = np.arange(self.m)[None, :]
        z = self.z_of[:, None]
        if focal == 0:
            return self.PI1z[z, own, g], own * self.m + g
        return self.PI2z[z, g, own], g * self.m + own

    def best_response(self, focal: int, g_rival, tol: float = 1e-11):
        R, NP = self._arrays(focal, g_rival)
        z = self.z_of[:, None]
        V = np.zeros(self.S)
        for _ in range(100_000):
            Q = R + self.delta * self._cont(V)[z, NP]
            Vn = Q.max(1)
            if np.abs(Vn - V).max() < tol:
                V = Vn
                break
            V = Vn
        Q = R + self.delta * self._cont(V)[z, NP]
        return Q.argmax(1).astype(np.int64), Q, V

    def br(self, focal: int, g) -> np.ndarray:
        return self.best_response(focal, g)[0]

    def br_mixed(self, prob: np.ndarray, tol: float = 1e-11) -> np.ndarray:
        """Firm 1's exact best response to a rival that plays price b in state s w.p. prob[s, b]."""
        m, z = self.m, self.z_of
        R = np.einsum("sb,sab->sa", prob, self.PI1z[z])
        NP = np.arange(m)[:, None] * m + np.arange(m)[None, :]  # tomorrow's pair for (a, b)
        V = np.zeros(self.S)
        for _ in range(100_000):
            C = self._cont(V)[z][:, NP]  # (S, a, b)
            Q = R + self.delta * np.einsum("sb,sab->sa", prob, C)
            Vn = Q.max(1)
            if np.abs(Vn - V).max() < tol:
                V = Vn
                break
            V = Vn
        C = self._cont(V)[z][:, NP]
        Q = R + self.delta * np.einsum("sb,sab->sa", prob, C)
        return Q.argmax(1).astype(np.int64)

    def policy_value(self, focal: int, g_own, g_rival, tol: float = 1e-11) -> np.ndarray:
        R, NP = self._arrays(focal, g_rival)
        rows = np.arange(self.S)
        g_own = np.asarray(g_own, dtype=np.int64)
        r, nxt, z = R[rows, g_own], NP[rows, g_own], self.z_of
        V = np.zeros(self.S)
        for _ in range(100_000):
            Vn = r + self.delta * self._cont(V)[z, nxt]
            if np.abs(Vn - V).max() < tol:
                return Vn
            V = Vn
        return V

    # ---------------------------------------------------------------- the chain of two fixed policies
    def _successors(self, g1, g2):
        pair = np.asarray(g1, np.int64) * self.m + np.asarray(g2, np.int64)
        return pair, pair + self.m2  # tomorrow's state at level 0 and at level 1

    def reachable(self, g1, g2, s0: int) -> list[int]:
        """States reachable from ``s0`` under ``(g1, g2)``, in breadth-first order."""
        lo, hi = self._successors(g1, g2)
        seen, order, frontier = {int(s0)}, [int(s0)], [int(s0)]
        while frontier:
            nxt = []
            for s in frontier:
                for t in (int(lo[s]), int(hi[s])):
                    if t not in seen:
                        seen.add(t)
                        order.append(t)
                        nxt.append(t)
            frontier = nxt
        return order

    def _chain(self, g1, g2, s0: int):
        """Recurrent classes reachable from ``s0``, their stationary distributions and reach probabilities."""
        R = self.reachable(g1, g2, s0)
        idx = {s: i for i, s in enumerate(R)}
        lo, hi = self._successors(g1, g2)
        n = len(R)
        P = np.zeros((n, n))
        for i, s in enumerate(R):
            pz = self.Pz[self.z_of[s]]
            P[i, idx[int(lo[s])]] += pz[0]
            P[i, idx[int(hi[s])]] += pz[1]
        _, lab = connected_components(csr_matrix(P > 0), directed=True, connection="strong")
        classes = []
        for c in np.unique(lab):
            members = np.where(lab == c)[0]
            if np.all(P[np.ix_(members, np.setdiff1d(np.arange(n), members))] == 0):
                classes.append(members)
        trans = np.setdiff1d(np.arange(n), np.concatenate(classes))
        out = []
        for members in classes:
            A = np.vstack(
                [P[np.ix_(members, members)].T - np.eye(len(members)), np.ones((1, len(members)))]
            )
            b = np.zeros(len(members) + 1)
            b[-1] = 1.0
            pi = np.linalg.lstsq(A, b, rcond=None)[0]
            if 0 in members:
                reach = 1.0
            elif len(trans) and 0 in trans:
                Ptt = P[np.ix_(trans, trans)]
                ptc = P[np.ix_(trans, members)].sum(axis=1)
                x = np.linalg.solve(np.eye(len(trans)) - Ptt, ptc)
                reach = float(x[np.where(trans == 0)[0][0]])
            else:
                reach = 0.0
            out.append((np.array(R)[members], pi, reach))
        return out

    def _rewards(self, g1, g2, firm: int = 0) -> np.ndarray:
        PI = self.PI1z if firm == 0 else self.PI2z
        return PI[self.z_of, np.asarray(g1, np.int64), np.asarray(g2, np.int64)]

    def long_run_profit(self, g1, g2, s0: int, firm: int = 0) -> float:
        r = self._rewards(g1, g2, firm)
        return float(
            sum(reach * float(pi @ r[states]) for states, pi, reach in self._chain(g1, g2, s0))
        )

    def long_run(self, g1, g2, s0: int) -> float:
        """Firm 1's long-run average profit gain (Δ) from ``s0``: the analogue of ``cycle_gain``."""
        return (self.long_run_profit(g1, g2, s0) - self.nash0) / self.gap0

    def profile(self, g1, g2, s0: int):
        """Firm 1's expected total profit over the first EDGES periods, and its expected discounted sum."""
        from_edges = _edges()
        r = self._rewards(g1, g2, 0)
        lo, hi = self._successors(g1, g2)
        p_lo = self.Pz[self.z_of, 0]
        d = np.zeros(self.S)
        d[int(s0)] = 1.0
        acc, disc, dfac = 0.0, 0.0, 1.0
        cum = np.empty(len(from_edges))
        j = 0
        n_exact = min(PROFILE_EXACT, int(from_edges[-1]))
        for t in range(n_exact):
            v = float(d @ r)
            acc += v
            if dfac > 1e-300:
                disc += dfac * v
                dfac *= self.delta
            while j < len(from_edges) and from_edges[j] == t + 1:
                cum[j] = acc
                j += 1
            d = np.bincount(lo, weights=d * p_lo, minlength=self.S) + np.bincount(
                hi, weights=d * (1 - p_lo), minlength=self.S
            )
        g = self.long_run_profit(g1, g2, s0)
        while j < len(from_edges):
            cum[j] = acc + (int(from_edges[j]) - n_exact) * g
            j += 1
        return cum, disc

    def frozen_path_changes(self, h, g1, g2, s0: int) -> bool:
        return any(h[s] != g1[s] for s in self.reachable(h, g2, s0))

    def path_states(self, h, g, s0: int) -> list[int]:
        return self.reachable(h, g, s0)

    def first_difference_on_path(self, h, g1, g2, s0: int):
        for s in self.reachable(h, g2, s0):
            if h[s] != g1[s]:
                return s
        return None

    def deviation_gain(self, focal: int, g_own, g_rival) -> np.ndarray:
        _, _, Vs = self.best_response(focal, g_rival)
        Vo = self.policy_value(focal, g_own, g_rival)
        return (Vs - Vo) * (1 - self.delta) / self.gaps[focal]

    def rival_at_br(self, g_rival, h, s_final: int, tol: float = 1e-6) -> bool:
        """Firm 2's policy is optimal against ``h`` on every recurrent state it ends up on."""
        eta = self.deviation_gain(1, g_rival, h)
        states = np.concatenate([st for st, _, _ in self._chain(h, g_rival, s_final)])
        return bool(eta[states].max() <= tol)

    # ---------------------------------------------------------------- learning runs
    def zpath(self, seed: int, index: int, z0: int, T: int) -> np.ndarray:
        """Demand levels of periods 1..T after a start at level z0; one path per session and rule."""
        key = (int(seed), int(index), int(z0), int(T))
        if key not in self._zpaths:
            switches = np.random.default_rng([int(seed), 2026, int(index)]).random(T) < self.rho
            self._zpaths = {key: ((int(z0) + np.cumsum(switches)) % 2).astype(np.int64)}
        return self._zpaths[key]

    def live(self, sess, rule, seed: int, leg: int, h) -> dict:
        T, tail = _T_TAIL()
        edges = _edges()
        Q = (sess.q[1] if rule.start == "warm" else sess.q_initial[1]).copy()
        cum = np.zeros(len(edges))
        zp = self.zpath(seed, rule.index, sess.s0 // self.m2, T)
        u1, _u2, sf, _n, _last, _nt, disc = _kernel("live")(
            int(seed) * 100_003 + 10 * rule.index + leg, Q, np.ascontiguousarray(h, dtype=np.int64),
            rule.alpha, self.delta, float(rule.eps0), float(PAPER_DEFAULTS["beta"]), int(rule.explore),
            int(rule.step), float(rule.pw), self.PI1z, self.PI2z, self.m, self.S, sess.s0, T, tail,
            int(rule.delay), int(rule.refresh), edges, cum, zp,
        )  # fmt: skip
        return dict(
            tail=float((u1 - self.nash0) / self.gap0),
            cum=cum,
            disc=float(disc),
            s_final=int(sf),
            Q=Q,
        )

    def sandbox(self, sess, seed: int, tag: int = 97, eps0: float = 0.1) -> np.ndarray:
        T, _ = _T_TAIL()
        Q1, Q2 = sess.q[0].copy(), sess.q[1].copy()
        zp = self.zpath(seed, 1000 + tag, sess.s0 // self.m2, T)
        _kernel("co_learn")(
            int(seed) * 100_003 + tag, Q1, Q2, PAPER_DEFAULTS["alpha"], self.delta, float(eps0),
            float(PAPER_DEFAULTS["beta"]), self.PI1z, self.PI2z, self.m, self.S, sess.s0, T, zp,
        )  # fmt: skip
        return greedy(Q1)


# The window edges and run length are the candidate study's; kept here so the market needs no import of it.
_EDGES = np.array([10, 100, 1_000, 10_000, 100_000, 1_000_000, 2_000_000], dtype=np.int64)


def _edges() -> np.ndarray:
    return _EDGES


def _T_TAIL() -> tuple[int, int]:  # noqa: N802
    return 2_000_000, 200_000
