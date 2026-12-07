"""The paper's market with k periods of memory.

The state is the last ``k`` price pairs, newest first:
``s = pair(t-1) * m^(2(k-1)) + pair(t-2) * m^(2(k-2)) + ... + pair(t-k)`` with
``pair = a1 * m + a2``. There are ``m^(2k)`` states. After the pair ``(a1, a2)`` is played
in state ``s`` the next state is ``(a1 * m + a2) * P + s // m^2`` with ``P = m^(2(k-1))``:
the new pair goes in front and the oldest one drops out. At ``k = 1`` this is the paper's
state ``a1 * m + a2``, so every loop written for general ``k`` reduces to the paper's.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..games.base import RepeatedGame
from ..paper.market import PAPER_DEFAULTS, paper_market

__all__ = ["MemoryMarket", "memory_market"]


@dataclass(frozen=True, eq=False)
class MemoryMarket:
    """A two-firm repeated pricing game whose state is the last ``k`` price pairs."""

    game: RepeatedGame
    k: int

    def __post_init__(self) -> None:
        m0, m1 = self.game.n_actions
        if m0 != m1:
            raise ValueError("both firms must have the same number of prices")
        if self.k < 1:
            raise ValueError("k must be at least 1")

    # ------------------------------------------------------------------ sizes
    @property
    def m(self) -> int:
        return int(self.game.n_actions[0])

    @property
    def m2(self) -> int:
        return self.m * self.m

    @property
    def S(self) -> int:
        """Number of states, ``m^(2k)``."""
        return self.m2**self.k

    @property
    def P(self) -> int:
        """Multiplier of the newest pair in the state index, ``m^(2(k-1))``."""
        return self.m2 ** (self.k - 1)

    @property
    def delta(self) -> float:
        return float(self.game.discount)

    @property
    def PI1(self) -> np.ndarray:
        return np.ascontiguousarray(self.game.payoffs[0], dtype=float)

    @property
    def PI2(self) -> np.ndarray:
        return np.ascontiguousarray(self.game.payoffs[1], dtype=float)

    @property
    def prices(self) -> np.ndarray:
        return np.asarray(self.game.action_values[0], dtype=float)

    # ------------------------------------------------------------- encoding
    def next_state(self, s: int, a1: int, a2: int) -> int:
        return (int(a1) * self.m + int(a2)) * self.P + int(s) // self.m2

    def encode(self, pairs) -> int:
        """State index of ``pairs = [(a1, a2) at t-1, (a1, a2) at t-2, ...]``."""
        if len(pairs) != self.k:
            raise ValueError(f"need {self.k} pairs, newest first")
        s = 0
        for a1, a2 in pairs:
            s = s * self.m2 + int(a1) * self.m + int(a2)
        return s

    def decode(self, s: int) -> list[tuple[int, int]]:
        """The ``k`` price pairs (index form) of state ``s``, newest first."""
        out = []
        for j in range(self.k):
            pair = (int(s) // self.m2 ** (self.k - 1 - j)) % self.m2
            out.append(divmod(pair, self.m))
        return out

    @cached_property
    def base(self) -> np.ndarray:
        """``s // m^2`` for every state: the part of the state that survives one period."""
        b = np.arange(self.S, dtype=np.int64) // self.m2
        b.setflags(write=False)
        return b

    @cached_property
    def last_pair(self) -> np.ndarray:
        """``pair(t-1)`` for every state."""
        lp = np.arange(self.S, dtype=np.int64) // self.P
        lp.setflags(write=False)
        return lp

    # ---------------------------------------------------------------- units
    def delta_units(self, profit, firm: int):
        """Profit in Δ units for ``firm`` (0 or 1): 0 at Nash, 1 at joint monopoly."""
        return self.game.delta_units(profit, firm)

    @cached_property
    def consumer_surplus(self) -> np.ndarray:
        """Logit consumer surplus ``μ log(e^{a0/μ} + Σ e^{(a - p_i)/μ})`` for every price pair."""
        spec = self.game.spec
        mu = float(spec.get("mu", 0.25))
        a, a0 = PAPER_DEFAULTS["a"], PAPER_DEFAULTS["a0"]
        p = self.prices
        P1, P2 = np.meshgrid(p, p, indexing="ij")
        z = np.stack([np.full_like(P1, a0 / mu), (a - P1) / mu, (a - P2) / mu])
        zmax = z.max(0)
        cs = mu * (zmax + np.log(np.exp(z - zmax).sum(0)))
        cs.setflags(write=False)
        return cs

    @cached_property
    def cs_benchmarks(self) -> tuple[float, float]:
        """Consumer surplus at the Nash and at the joint-monopoly prices (continuous)."""
        spec = self.game.spec
        mu = float(spec.get("mu", 0.25))
        a, a0 = PAPER_DEFAULTS["a"], PAPER_DEFAULTS["a0"]
        out = []
        for p in (self.game.benchmarks.nash_action[0], self.game.benchmarks.collusive_action[0]):
            z = np.array([a0 / mu, (a - p) / mu, (a - p) / mu])
            out.append(float(mu * (z.max() + np.log(np.exp(z - z.max()).sum()))))
        return out[0], out[1]

    def cs_index(self, cs: float) -> float:
        """Consumer surplus on a 0-1 scale: 1 at Nash prices, 0 at joint-monopoly prices."""
        cs_n, cs_m = self.cs_benchmarks
        return float((cs - cs_m) / (cs_n - cs_m))

    def describe(self) -> dict:
        return {
            "m": self.m,
            "k": self.k,
            "states": self.S,
            "delta": self.delta,
            "spec": self.game.spec,
        }


def memory_market(m: int = 15, k: int = 1, **kw) -> MemoryMarket:
    """The paper's market (``paper_market(m, ...)``) with ``k`` periods of memory."""
    return MemoryMarket(game=paper_market(m, **kw), k=int(k))
