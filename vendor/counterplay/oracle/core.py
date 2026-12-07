"""Exact policy evaluation, best responses and deviation gains.

Against a fixed (possibly mixed, state-dependent) rival policy σ, the focal
player faces a finite MDP. Because stage payoffs and transitions depend only on
the current action pair, the one-step continuation matrix
``W_V[a, b] = P[a, b] + δ V(NS[a, b])`` does not depend on the state, and the
Bellman operator is a single matrix product ``Q = σ W_Vᵀ``.

Best responses are computed by policy iteration with exact linear solves, so
values are exact to floating-point precision rather than to a value-iteration
tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..games.base import RepeatedGame
from ..policies import as_mixed

__all__ = [
    "BestResponse",
    "ExactAudit",
    "rival_matrix",
    "continuation",
    "bellman_q",
    "transition_matrix",
    "evaluate",
    "best_response",
    "deviation_gain",
    "exact_audit",
    "exploitability",
]


@dataclass(frozen=True)
class BestResponse:
    """Optimal value ``V``, action values ``Q`` and best-response policy ``policy``.

    ``policy`` breaks ties toward the lowest action index (``BR = min argmax Q*``).
    """

    value: np.ndarray
    q: np.ndarray
    policy: np.ndarray
    iterations: int


@dataclass(frozen=True)
class ExactAudit:
    """Exact deviation gain of an audited policy against a rival model."""

    eta: np.ndarray  # per-state gain in Δ units per period
    v_star: np.ndarray
    v_policy: np.ndarray
    best_response: np.ndarray

    def mean(self, weights: np.ndarray | None = None) -> float:
        if weights is None:
            return float(self.eta.mean())
        w = np.asarray(weights, dtype=float)
        return float(np.dot(w / w.sum(), self.eta))


def rival_matrix(game: RepeatedGame, focal: int, rival_policy: np.ndarray) -> np.ndarray:
    """Rival policy as an ``(S, m_rival)`` row-stochastic matrix."""
    sigma = as_mixed(rival_policy, game.rival_actions(focal))
    if sigma.shape[0] != game.n_states:
        raise ValueError(f"rival policy has {sigma.shape[0]} states; game has {game.n_states}")
    return sigma


def continuation(game: RepeatedGame, focal: int, value: np.ndarray) -> np.ndarray:
    """``W_V[a, b] = P[a, b] + δ V(NS[a, b])`` from the focal player's view."""
    P, NS = game.focal_view(focal)
    return P + game.discount * np.asarray(value, dtype=float)[NS]


def bellman_q(game: RepeatedGame, focal: int, sigma: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Action values ``Q(s, a) = Σ_b σ(b|s) W_V[a, b]`` for every state and focal action."""
    return sigma @ continuation(game, focal, value).T


def _focal_matrix(game: RepeatedGame, focal: int, focal_policy: np.ndarray) -> np.ndarray | None:
    """Return ``None`` for a deterministic focal policy, else its mixed matrix."""
    p = np.asarray(focal_policy)
    if p.ndim == 1:
        if p.shape[0] != game.n_states:
            raise ValueError("focal policy has the wrong number of states")
        return None
    return as_mixed(p, game.focal_actions(focal))


def transition_matrix(
    game: RepeatedGame, focal: int, focal_policy: np.ndarray, sigma: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Transition matrix ``T`` (S×S) and expected reward ``r`` (S,) of a policy pair.

    ``r`` is the focal player's expected stage payoff.
    """
    P, NS = game.focal_view(focal)
    S = game.n_states
    fmat = _focal_matrix(game, focal, focal_policy)
    if fmat is None:
        g = np.asarray(focal_policy, dtype=np.int64)
        r = np.einsum("sb,sb->s", sigma, P[g])
        cols = NS[g]  # (S, m_r)
        flat = (np.arange(S)[:, None] * S + cols).ravel()
        T = np.bincount(flat, weights=sigma.ravel(), minlength=S * S).reshape(S, S)
    else:
        r = np.einsum("sa,ab,sb->s", fmat, P, sigma)
        w = fmat[:, :, None] * sigma[:, None, :]  # (S, m_f, m_r)
        flat = (np.arange(S)[:, None, None] * S + NS[None, :, :]).ravel()
        T = np.bincount(flat, weights=w.ravel(), minlength=S * S).reshape(S, S)
    return T, r


def evaluate(
    game: RepeatedGame, focal: int, focal_policy: np.ndarray, rival_policy: np.ndarray
) -> np.ndarray:
    """Exact discounted value of ``focal_policy`` against ``rival_policy`` in every state."""
    sigma = rival_matrix(game, focal, rival_policy)
    T, r = transition_matrix(game, focal, focal_policy, sigma)
    A = np.eye(game.n_states) - game.discount * T
    return np.linalg.solve(A, r)


def best_response(
    game: RepeatedGame,
    focal: int,
    rival_policy: np.ndarray,
    *,
    tie_tol: float = 1e-10,
    max_iter: int = 1000,
    init: np.ndarray | None = None,
) -> BestResponse:
    """Exact best response of ``focal`` to a fixed rival policy, by policy iteration.

    ``tie_tol`` is relative to the value scale; actions within it of the
    optimum count as tied, and the reported policy takes the lowest index.
    """
    sigma = rival_matrix(game, focal, rival_policy)
    S = game.n_states
    rows = np.arange(S)
    if init is None:
        q0 = bellman_q(game, focal, sigma, np.zeros(S))
        g = np.argmax(q0, axis=1)
    else:
        g = np.asarray(init, dtype=np.int64).copy()
    for it in range(1, max_iter + 1):  # noqa: B007 - `it` is reported after the loop
        T, r = transition_matrix(game, focal, g, sigma)
        V = np.linalg.solve(np.eye(S) - game.discount * T, r)
        Q = bellman_q(game, focal, sigma, V)
        best = Q.max(axis=1)
        scale = max(1.0, float(np.abs(V).max()))
        improve = best > Q[rows, g] + 1e-12 * scale
        if not improve.any():
            break
        g = np.where(improve, np.argmax(Q, axis=1), g)
    else:  # pragma: no cover - policy iteration is finite
        raise RuntimeError("policy iteration did not terminate")
    best = Q.max(axis=1)
    scale = max(1.0, float(np.abs(V).max()))
    br = np.argmax(Q >= best[:, None] - tie_tol * scale, axis=1).astype(np.int64)
    return BestResponse(value=V, q=Q, policy=br, iterations=it)


def exact_audit(
    game: RepeatedGame, focal: int, audited_policy: np.ndarray, rival_policy: np.ndarray
) -> ExactAudit:
    """Exact per-state deviation gain η of ``audited_policy`` (equation 3 of the paper)."""
    sigma = rival_matrix(game, focal, rival_policy)
    br = best_response(game, focal, sigma)
    v_pol = evaluate(game, focal, audited_policy, sigma)
    eta = (1.0 - game.discount) * (br.value - v_pol) / game.gap(focal)
    eta = np.where(np.abs(eta) < 1e-12, 0.0, eta)
    return ExactAudit(eta=eta, v_star=br.value, v_policy=v_pol, best_response=br.policy)


def deviation_gain(
    game: RepeatedGame, focal: int, audited_policy: np.ndarray, rival_policy: np.ndarray
) -> np.ndarray:
    """Per-state deviation gain η(s) in Δ units per period."""
    return exact_audit(game, focal, audited_policy, rival_policy).eta


def exploitability(
    game: RepeatedGame,
    focal: int,
    audited_policy: np.ndarray,
    rival_policy: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Deviation gain averaged over states (uniformly unless ``weights`` are given)."""
    return exact_audit(game, focal, audited_policy, rival_policy).mean(weights)
