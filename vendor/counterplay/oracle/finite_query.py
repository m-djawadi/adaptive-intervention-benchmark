"""Propositions 3 and 4: what finitely many policy queries can and cannot tell an auditor."""

from __future__ import annotations

import numpy as np

from ..games.base import RepeatedGame
from ..policies import uniform_policy, validate_mixed
from .core import exploitability

__all__ = [
    "l1_distance",
    "perturbation_bound",
    "generic_sample_size",
    "greedy_mismatch_bound",
    "add_c_estimate",
    "shrinkage_weight",
    "shrinkage_term",
    "shrinkage_bound",
    "remainder_bound",
]


def l1_distance(sigma: np.ndarray, sigma_prime: np.ndarray) -> float:
    """``L(σ, σ') = max_s ‖σ'_s − σ_s‖₁``."""
    return float(np.abs(np.asarray(sigma_prime) - np.asarray(sigma)).sum(axis=1).max())


def perturbation_bound(
    game: RepeatedGame, focal: int, sigma: np.ndarray, sigma_prime: np.ndarray
) -> float:
    """Proposition 4(a): ``|η(σ') − η(σ)| ≤ κ L(σ, σ')`` in every state."""
    return game.kappa(focal) * l1_distance(sigma, sigma_prime)


def _weissman_log_term(n_states: int, m: int) -> float:
    """``ln(|S| (2^m − 2))``: Weissman et al. (2003) and a union bound over states."""
    return float(np.log(n_states) + np.log(2.0**m - 2.0))


def generic_sample_size(game: RepeatedGame, focal: int, eps: float, alpha: float) -> float:
    """Proposition 4(b): draws per state for ``|η(σ̂) − η(σ)| ≤ ε`` everywhere w.p. ≥ 1 − α.

    ``q ≥ (2κ²/ε²) ln(|S| (2^m − 2)/α)``. At 15 prices and δ = 0.95 this is about
    1.3·10⁹ for ε = 1% of Δ and α = 0.05, as in the paper.
    """
    m = game.rival_actions(focal)
    kappa = game.kappa(focal)
    return 2.0 * kappa**2 / eps**2 * (_weissman_log_term(game.n_states, m) + np.log(1.0 / alpha))


def greedy_mismatch_bound(sigma: np.ndarray, q: int) -> float:
    """Proposition 3: ``Pr(ĝ ≠ g*) ≤ Σ_s Σ_{b≠g*(s)} exp(−q d²_{s,b}/2)``.

    Returns ``inf`` when some state has no unique mode.
    """
    sigma = validate_mixed(sigma)
    top = sigma.max(axis=1, keepdims=True)
    d = top - sigma
    unique = (np.isclose(sigma, top)).sum(axis=1) == 1
    if not unique.all():
        return float("inf")
    mode = sigma.argmax(axis=1)
    d[np.arange(sigma.shape[0]), mode] = np.inf
    return float(np.exp(-q * d**2 / 2.0).sum())


def add_c_estimate(counts: np.ndarray, c: float) -> np.ndarray:
    """Smoothed frequencies ``(n + c) / (q + c m)``."""
    counts = np.asarray(counts, dtype=float)
    m = counts.shape[1]
    q = counts.sum(axis=1, keepdims=True)
    return (counts + c) / (q + c * m)


def shrinkage_weight(q: int, c: float, m: int) -> float:
    """λ = q / (q + c m), the weight the add-c estimate puts on the data."""
    return q / (q + c * m)


def shrinkage_term(
    game: RepeatedGame, focal: int, audited_policy: np.ndarray, sigma: np.ndarray, q: int, c: float
) -> float:
    """Proposition 4(c): the deterministic part of the plug-in bias, ``η(σ̄) − η(σ)``.

    ``σ̄ = λσ + (1 − λ)u`` is the expected add-c estimate. Gains are state averages.
    """
    sigma = validate_mixed(sigma)
    m = sigma.shape[1]
    lam = shrinkage_weight(q, c, m)
    sigma_bar = lam * sigma + (1 - lam) * uniform_policy(*sigma.shape)
    return exploitability(game, focal, audited_policy, sigma_bar) - exploitability(
        game, focal, audited_policy, sigma
    )


def shrinkage_bound(game: RepeatedGame, focal: int, q: int, c: float) -> float:
    """``|shrinkage| ≤ 2κ c m / (q + c m)``."""
    m = game.rival_actions(focal)
    return 2.0 * game.kappa(focal) * c * m / (q + c * m)


def remainder_bound(game: RepeatedGame, focal: int, q: int, c: float) -> float:
    """``|remainder| ≤ κ λ (x₀ + 1/(q x₀))`` with ``x₀ = √(2 ln(|S|(2^m − 2))/q)``."""
    m = game.rival_actions(focal)
    lam = shrinkage_weight(q, c, m)
    x0 = np.sqrt(2.0 * _weissman_log_term(game.n_states, m) / q)
    return game.kappa(focal) * lam * (x0 + 1.0 / (q * x0))
