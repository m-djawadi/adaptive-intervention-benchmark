"""Response models for a fixed deviation: frozen, follower, soft follower, myopic follower.

Proposition 1 of the paper: against a fixed deviation ``h``, a rival whose
exploration never runs out converges to its best response ``BR(h)``, so the
long run is the cycle of ``(h, BR(h))``: one value iteration (the *follower
audit*). The soft and myopic followers are the limits of softmax and per-state
no-regret (EXP3) rivals; see Part 5, T2 of the research program.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..games.base import RepeatedGame
from ..policies import as_mixed, softmax_policy
from .core import BestResponse, bellman_q, best_response, rival_matrix
from .cycles import LongRun, long_run

__all__ = [
    "PredictedGain",
    "follower_response",
    "soft_best_response",
    "myopic_response",
    "predict_gain",
    "RESPONSE_MODELS",
]

RESPONSE_MODELS = ("frozen", "follower", "soft_follower", "myopic_follower")


def follower_response(game: RepeatedGame, follower: int, leader_policy: np.ndarray) -> BestResponse:
    """Exact best response of ``follower`` to the leader's fixed policy."""
    return best_response(game, follower, leader_policy)


def soft_best_response(
    game: RepeatedGame,
    focal: int,
    rival_policy: np.ndarray,
    temperature: float,
    *,
    tol: float = 1e-12,
    max_iter: int = 200_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Entropy-regularized best response at ``temperature`` (soft value iteration).

    Returns ``(policy, V)`` where ``policy = softmax(Q/τ)`` at the unique fixed
    point of ``V(s) = τ log Σ_a exp(Q_V(s, a)/τ)``.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    sigma = rival_matrix(game, focal, rival_policy)
    V = np.zeros(game.n_states)
    for _ in range(max_iter):
        Q = bellman_q(game, focal, sigma, V)
        mx = Q.max(axis=1)
        V_new = mx + temperature * np.log(np.exp((Q - mx[:, None]) / temperature).sum(axis=1))
        if np.abs(V_new - V).max() <= tol * max(1.0, float(np.abs(V_new).max())):
            V = V_new
            break
        V = V_new
    Q = bellman_q(game, focal, sigma, V)
    return softmax_policy(Q, temperature), V


def myopic_response(
    game: RepeatedGame,
    focal: int,
    rival_policy: np.ndarray,
    *,
    floor: float = 0.0,
    tie_tol: float = 1e-12,
) -> np.ndarray:
    """Floor-mixed myopic best response, the limit of per-state EXP3 with stage-payoff feedback.

    In each state the mass ``1 − floor`` is spread uniformly over the actions
    that maximize the expected stage payoff, and ``floor`` uniformly over all actions.
    """
    if not 0.0 <= floor <= 1.0:
        raise ValueError("floor must lie in [0, 1]")
    sigma = rival_matrix(game, focal, rival_policy)
    P, _ = game.focal_view(focal)
    stage = sigma @ P.T  # (S, m_f)
    mx = stage.max(axis=1, keepdims=True)
    mask = stage >= mx - tie_tol * np.maximum(1.0, np.abs(mx))
    best = mask / mask.sum(axis=1, keepdims=True)
    m = stage.shape[1]
    return (1.0 - floor) * best + floor / m


@dataclass(frozen=True)
class PredictedGain:
    """Long-run gain of a deviation over a control under one response model."""

    model: str
    deviation: LongRun
    control: LongRun
    deviator: int
    responses: dict = field(default_factory=dict)

    @property
    def gain(self) -> float:
        """Deviator's Δ on the deviation leg minus Δ on the control leg."""
        i = self.deviator
        return float(self.deviation.delta[i] - self.control.delta[i])


def _response(
    game: RepeatedGame,
    rival: int,
    leader: np.ndarray,
    model: str,
    *,
    frozen_policy: np.ndarray | None,
    temperature: float | None,
    floor: float | None,
) -> np.ndarray:
    if model == "frozen":
        if frozen_policy is None:
            raise ValueError("the frozen model needs the rival's frozen policy")
        return np.asarray(frozen_policy)
    if model == "follower":
        return follower_response(game, rival, leader).policy
    if model == "soft_follower":
        if temperature is None:
            raise ValueError("soft_follower needs a temperature")
        return soft_best_response(game, rival, leader, temperature)[0]
    if model == "myopic_follower":
        return myopic_response(game, rival, leader, floor=0.0 if floor is None else floor)
    raise ValueError(f"unknown response model {model!r}; choose from {RESPONSE_MODELS}")


def predict_gain(
    game: RepeatedGame,
    deviator: int,
    deviation: np.ndarray,
    control: np.ndarray,
    s0: int,
    model: str = "follower",
    *,
    rival_frozen: np.ndarray | None = None,
    temperature: float | None = None,
    floor: float | None = None,
) -> PredictedGain:
    """Predicted long-run gain of switching from ``control`` to ``deviation``.

    ``model`` sets how the rival responds in each leg:

    - ``"frozen"``: it keeps ``rival_frozen`` (the frozen-policy audit),
    - ``"follower"``: it plays its exact best response (Proposition 1),
    - ``"soft_follower"``: its entropy-regularized best response at ``temperature``,
    - ``"myopic_follower"``: the floor-mixed myopic best response (EXP3 limit).
    """
    rival = 1 - deviator
    as_mixed(np.asarray(deviation), game.n_actions[deviator])  # validates shape
    resp_dev = _response(
        game,
        rival,
        deviation,
        model,
        frozen_policy=rival_frozen,
        temperature=temperature,
        floor=floor,
    )
    resp_ctl = _response(
        game,
        rival,
        control,
        model,
        frozen_policy=rival_frozen,
        temperature=temperature,
        floor=floor,
    )

    def pair(own, other):
        return (own, other) if deviator == 0 else (other, own)

    dev = long_run(game, *pair(deviation, resp_dev), s0)
    ctl = long_run(game, *pair(control, resp_ctl), s0)
    return PredictedGain(
        model=model,
        deviation=dev,
        control=ctl,
        deviator=deviator,
        responses={"deviation": resp_dev, "control": resp_ctl},
    )
