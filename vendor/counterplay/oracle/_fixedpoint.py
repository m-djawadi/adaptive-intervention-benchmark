"""Accelerated fixed-point solver for (robust) Bellman operators.

Every operator used by the package has the form

    (T V)(s) = Σ_b ν(b | s) W_V[g(s), b],

where the focal action ``g(s)`` and the rival ("nature") distribution ``ν(·|s)``
are chosen by the operator. Fixing the maximizing pair and solving the linear
system for its exact value is a policy-iteration step. Alternating such steps
with Bellman sweeps converges in a handful of iterations; a residual check
falls back to a plain sweep whenever an evaluation step does not help, so the
contraction guarantees convergence.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..games.base import RepeatedGame
from .core import transition_matrix

BellmanFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def solve_fixed_point(
    game: RepeatedGame,
    focal: int,
    bellman: BellmanFn,
    *,
    tol: float = 1e-11,
    max_iter: int = 20_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(V, g, ν)`` at the fixed point of ``bellman``.

    ``tol`` bounds the Bellman residual relative to ``max(1, |V|)``; at the
    fixed point the distance to the true value is at most ``tol/(1 − δ)`` times that.
    """
    S = game.n_states
    eye = np.eye(S)
    V = np.zeros(S)
    for _ in range(max_iter):
        TV, g, nu = bellman(V)
        scale = max(1.0, float(np.abs(TV).max()))
        res = float(np.abs(TV - V).max())
        if res <= tol * scale:
            return TV, g, nu
        T, r = transition_matrix(game, focal, g, nu)
        V_eval = np.linalg.solve(eye - game.discount * T, r)
        TV2, _, _ = bellman(V_eval)
        res2 = float(np.abs(TV2 - V_eval).max())
        V = V_eval if res2 < res else TV
    raise RuntimeError("fixed-point iteration did not converge")  # pragma: no cover
