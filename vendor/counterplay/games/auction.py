"""Repeated sealed-bid auctions with a common, known value.

Two bidders value the good at ``v`` and bid on the grid ``{0, v/(m−1), …, v}``.
In a first-price auction the high bidder pays its bid; in a second-price
auction it pays the other bid. Ties are split. The competitive benchmark is
zero surplus (bidding up to the value); the collusive benchmark is both bidding
zero and splitting the good, ``v/2`` each. Banchio and Skrzypacz (2022) show
that Q-learning bidders drift toward the collusive outcome in the first-price
format.
"""

from __future__ import annotations

import numpy as np

from .base import Benchmarks, RepeatedGame

__all__ = ["auction_game"]


def auction_game(
    m: int = 11,
    *,
    value: float = 1.0,
    fmt: str = "first",
    discount: float = 0.95,
) -> RepeatedGame:
    """Build a repeated first- or second-price auction on an ``m``-point bid grid."""
    if m < 2:
        raise ValueError("m must be at least 2")
    if value <= 0:
        raise ValueError("value must be positive")
    if fmt not in ("first", "second"):
        raise ValueError("fmt must be 'first' or 'second'")
    bids = np.linspace(0.0, value, m)
    b0 = bids[:, None] * np.ones((1, m))
    b1 = np.ones((m, 1)) * bids[None, :]
    win0 = (b0 > b1).astype(float) + 0.5 * (b0 == b1)
    win1 = 1.0 - win0
    if fmt == "first":
        pay0, pay1 = b0, b1
    else:
        pay0, pay1 = b1, b0
    payoffs = np.stack([win0 * (value - pay0), win1 * (value - pay1)])
    bench = Benchmarks(
        nash_profit=np.zeros(2),
        collusive_profit=np.full(2, value / 2.0),
        nash_action=(value, value),
        collusive_action=(0.0, 0.0),
        source="theory",
    )
    spec = {
        "name": "auction",
        "m": int(m),
        "value": float(value),
        "fmt": fmt,
        "discount": float(discount),
    }
    return RepeatedGame(
        name="auction",
        payoffs=payoffs,
        discount=discount,
        benchmarks=bench,
        action_values=(bids, bids.copy()),
        spec=spec,
    )
