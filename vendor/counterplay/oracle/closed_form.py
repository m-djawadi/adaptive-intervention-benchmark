"""Proposition 5: the degenerate executed-policy outcome in closed form.

A flat-start learner explores uniformly at first, so an optimizer that models
its executed policy replies with the constant myopic reply ``b̄`` to the uniform
policy (Lemma 1). If the optimizer never changes that reply, the learner faces a
constant rival and learns its own myopic reply ``a*`` to ``b̄``. Every such
session ends in the single-state cycle ``(a*, b̄)`` with joint gain
``J = ½[Δ₁(a*, b̄) + Δ₂(a*, b̄)]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..games.base import RepeatedGame

__all__ = ["SFlatClosedForm", "sflat_closed_form"]


@dataclass(frozen=True)
class SFlatClosedForm:
    learner: int
    optimizer: int
    learner_action: int
    optimizer_action: int
    delta: np.ndarray
    joint_gain: float


def sflat_closed_form(game: RepeatedGame, learner: int = 0) -> SFlatClosedForm:
    """Closed-form outcome of an executed-policy optimizer against a flat-start learner."""
    optimizer = 1 - learner
    P_opt, _ = game.focal_view(optimizer)  # (m_opt, m_learner)
    b_bar = int(np.argmax(P_opt.mean(axis=1)))  # myopic reply to a uniform learner
    P_learn, _ = game.focal_view(learner)  # (m_learner, m_opt)
    a_star = int(np.argmax(P_learn[:, b_bar]))
    actions = [0, 0]
    actions[learner] = a_star
    actions[optimizer] = b_bar
    profits = game.payoffs[:, actions[0], actions[1]]
    delta = np.array([game.delta_units(profits[i], i) for i in (0, 1)])
    return SFlatClosedForm(
        learner=learner,
        optimizer=optimizer,
        learner_action=a_star,
        optimizer_action=b_bar,
        delta=delta,
        joint_gain=float(delta.mean()),
    )
