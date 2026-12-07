"""Finite two-player repeated games with one-period memory.

The state of the repeated game is last period's action pair, so a game with
``m0`` and ``m1`` actions has ``m0 * m1`` states. Stage payoffs depend only on
the current action pair, which is what makes every oracle in
:mod:`counterplay.oracle` a small matrix computation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

__all__ = ["Benchmarks", "RepeatedGame"]


@dataclass(frozen=True, eq=False)
class Benchmarks:
    """Per-player profit benchmarks that define the Δ scale.

    ``Δ_i = (π_i − nash_i) / (collusive_i − nash_i)``, so 0 is the static Nash
    outcome and 1 the joint-profit (collusive) outcome.
    """

    nash_profit: np.ndarray
    collusive_profit: np.ndarray
    nash_action: tuple[float, float] | None = None
    collusive_action: tuple[float, float] | None = None
    source: str = "continuous"

    def __post_init__(self) -> None:
        object.__setattr__(self, "nash_profit", np.asarray(self.nash_profit, dtype=float))
        object.__setattr__(self, "collusive_profit", np.asarray(self.collusive_profit, dtype=float))
        if np.any(self.gap <= 0):
            raise ValueError(
                "collusive benchmark must exceed the Nash benchmark for every player; "
                f"got nash={self.nash_profit}, collusive={self.collusive_profit}"
            )

    @property
    def gap(self) -> np.ndarray:
        """Nash-to-collusive gap γ_i for each player."""
        return self.collusive_profit - self.nash_profit

    def to_dict(self) -> dict:
        return {
            "nash_profit": self.nash_profit.tolist(),
            "collusive_profit": self.collusive_profit.tolist(),
            "nash_action": None if self.nash_action is None else list(self.nash_action),
            "collusive_action": None
            if self.collusive_action is None
            else list(self.collusive_action),
            "source": self.source,
        }


@dataclass(frozen=True, eq=False)
class RepeatedGame:
    """A discounted two-player repeated game whose state is the last action pair.

    Attributes
    ----------
    name:
        Domain name, e.g. ``"calvano"``.
    payoffs:
        Array of shape ``(2, m0, m1)``; ``payoffs[i, a0, a1]`` is player ``i``'s
        stage payoff when player 0 plays ``a0`` and player 1 plays ``a1``.
    discount:
        Discount factor δ in (0, 1).
    benchmarks:
        Nash and collusive profit benchmarks that define Δ units.
    action_values:
        One array per player with the economic value of each action index
        (price, quantity or bid).
    spec:
        JSON-serializable parameters from which :func:`counterplay.games.make_game`
        rebuilds the game exactly.
    """

    name: str
    payoffs: np.ndarray
    discount: float
    benchmarks: Benchmarks
    action_values: tuple[np.ndarray, np.ndarray]
    spec: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        payoffs = np.ascontiguousarray(self.payoffs, dtype=float)
        if payoffs.ndim != 3 or payoffs.shape[0] != 2:
            raise ValueError(f"payoffs must have shape (2, m0, m1); got {payoffs.shape}")
        if not 0.0 < self.discount < 1.0:
            raise ValueError(f"discount must lie in (0, 1); got {self.discount}")
        if not np.all(np.isfinite(payoffs)):
            raise ValueError("payoffs must be finite")
        payoffs.setflags(write=False)
        object.__setattr__(self, "payoffs", payoffs)
        vals = tuple(np.asarray(v, dtype=float) for v in self.action_values)
        if (
            len(vals) != 2
            or vals[0].shape != (payoffs.shape[1],)
            or vals[1].shape != (payoffs.shape[2],)
        ):
            raise ValueError(
                "action_values must hold one array per player matching the payoff shape"
            )
        object.__setattr__(self, "action_values", vals)

    # ------------------------------------------------------------------ sizes
    @property
    def n_actions(self) -> tuple[int, int]:
        return int(self.payoffs.shape[1]), int(self.payoffs.shape[2])

    @property
    def n_states(self) -> int:
        m0, m1 = self.n_actions
        return m0 * m1

    def state_index(self, a0: int, a1: int) -> int:
        """Index of the state reached after action pair ``(a0, a1)``."""
        return int(a0) * self.n_actions[1] + int(a1)

    def decode_state(self, s: int) -> tuple[int, int]:
        """Action pair ``(a0, a1)`` that produced state ``s``."""
        return divmod(int(s), self.n_actions[1])

    # --------------------------------------------------------------- Δ units
    def delta_units(self, profit, player: int):
        """Express profit in Δ units for ``player``."""
        b = self.benchmarks
        return (np.asarray(profit, dtype=float) - b.nash_profit[player]) / b.gap[player]

    def gap(self, player: int) -> float:
        return float(self.benchmarks.gap[player])

    def profit_span(self, player: int) -> float:
        """Π_i = max π_i − min π_i over the action grid."""
        p = self.payoffs[player]
        return float(p.max() - p.min())

    def kappa(self, player: int) -> float:
        """κ = Π_i / ((1 − δ) γ_i), the Lipschitz constant of Proposition 4(a)."""
        return self.profit_span(player) / ((1.0 - self.discount) * self.gap(player))

    # ----------------------------------------------------- focal orientation
    @cached_property
    def _views(self) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        m0, m1 = self.n_actions
        a0 = np.arange(m0)[:, None]
        a1 = np.arange(m1)[None, :]
        ns0 = a0 * m1 + a1  # (m0, m1): focal 0 plays row, rival 1 plays column
        p0 = self.payoffs[0]
        p1 = self.payoffs[1].T  # (m1, m0): focal 1 plays row, rival 0 plays column
        ns1 = ns0.T.copy()
        for arr in (ns0, ns1):
            arr.setflags(write=False)
        return (p0, ns0), (p1, ns1)

    def focal_view(self, focal: int) -> tuple[np.ndarray, np.ndarray]:
        """Payoff and next-state matrices from ``focal``'s point of view.

        Returns ``(P, NS)`` with ``P[a, b]`` the focal player's payoff and
        ``NS[a, b]`` the next state when the focal player plays ``a`` and the
        rival plays ``b``.
        """
        if focal not in (0, 1):
            raise ValueError("focal must be 0 or 1")
        return self._views[focal]

    def rival_actions(self, focal: int) -> int:
        return self.n_actions[1 - focal]

    def focal_actions(self, focal: int) -> int:
        return self.n_actions[focal]

    # ------------------------------------------------------------- identity
    def fingerprint(self) -> str:
        """SHA-256 of the payoff tensor, discount and benchmarks."""
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.payoffs).tobytes())
        h.update(np.float64(self.discount).tobytes())
        h.update(self.benchmarks.nash_profit.tobytes())
        h.update(self.benchmarks.collusive_profit.tobytes())
        return h.hexdigest()

    def describe(self) -> dict:
        m0, m1 = self.n_actions
        return {
            "name": self.name,
            "spec": self.spec,
            "n_actions": [m0, m1],
            "n_states": self.n_states,
            "discount": self.discount,
            "benchmarks": self.benchmarks.to_dict(),
            "kappa": [self.kappa(0), self.kappa(1)],
            "fingerprint": self.fingerprint(),
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        m0, m1 = self.n_actions
        return f"RepeatedGame(name={self.name!r}, actions=({m0}, {m1}), discount={self.discount}, spec={json.dumps(self.spec, sort_keys=True)})"
