"""Policy representations and the projections an auditor can apply to a learner.

A *deterministic* stationary policy is an integer array of shape ``(S,)``. A
*mixed* policy is a float array of shape ``(S, m)`` whose rows are
probability distributions. Every oracle accepts either form.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "as_mixed",
    "is_deterministic",
    "validate_mixed",
    "greedy",
    "tie_mask",
    "mode_policy",
    "epsilon_soften",
    "softmax_policy",
    "uniform_policy",
    "rule_from_mask",
    "random_rule_from_mask",
]


def is_deterministic(policy: np.ndarray) -> bool:
    return np.asarray(policy).ndim == 1


def validate_mixed(policy: np.ndarray, *, atol: float = 1e-9) -> np.ndarray:
    """Check that ``policy`` is a row-stochastic ``(S, m)`` array and return it as float."""
    p = np.asarray(policy, dtype=float)
    if p.ndim != 2:
        raise ValueError(f"mixed policy must be 2-D (S, m); got shape {p.shape}")
    if np.any(p < -atol):
        raise ValueError("mixed policy has negative probabilities")
    if not np.allclose(p.sum(axis=1), 1.0, atol=atol):
        raise ValueError("mixed policy rows must sum to 1")
    return p


def as_mixed(policy: np.ndarray, n_actions: int) -> np.ndarray:
    """Return ``policy`` as an ``(S, m)`` row-stochastic array."""
    p = np.asarray(policy)
    if p.ndim == 1:
        if p.min(initial=0) < 0 or p.max(initial=0) >= n_actions:
            raise ValueError("deterministic policy has actions outside [0, n_actions)")
        out = np.zeros((p.shape[0], n_actions))
        out[np.arange(p.shape[0]), p.astype(int)] = 1.0
        return out
    if p.shape[1] != n_actions:
        raise ValueError(f"mixed policy has {p.shape[1]} actions; expected {n_actions}")
    return validate_mixed(p)


def tie_mask(values: np.ndarray, *, tol: float = 0.0, relative: bool = True) -> np.ndarray:
    """Boolean mask of entries within ``tol`` of each row's maximum.

    With ``relative=True`` an entry is tied when ``v ≥ max − tol·|max|``, the
    convention of the paper's near-tie analysis (Appendix A). ``tol=0`` marks
    exact ties only.
    """
    v = np.asarray(values, dtype=float)
    mx = v.max(axis=1, keepdims=True)
    slack = tol * np.abs(mx) if relative else np.full_like(mx, tol)
    return v >= mx - slack


def greedy(
    values: np.ndarray,
    *,
    tie: str = "first",
    tol: float = 0.0,
    relative: bool = True,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Greedy policy of a value table with an explicit tie-breaking rule.

    ``tie`` is ``"first"`` (lowest index; the G_first convention), ``"last"``
    (highest index; G_last) or ``"random"`` (uniform over the tie set; G_random).
    """
    mask = tie_mask(values, tol=tol, relative=relative)
    if tie == "first":
        return np.argmax(mask, axis=1).astype(np.int64)
    if tie == "last":
        m = mask.shape[1]
        return (m - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.int64)
    if tie == "random":
        if rng is None:
            raise ValueError("tie='random' needs an rng")
        return random_rule_from_mask(mask, rng)
    raise ValueError("tie must be 'first', 'last' or 'random'")


def mode_policy(
    policy: np.ndarray, *, tie: str = "first", rng: np.random.Generator | None = None
) -> np.ndarray:
    """Greedy projection of a mixed policy: its most likely action in each state."""
    return greedy(validate_mixed(policy), tie=tie, rng=rng)


def epsilon_soften(policy: np.ndarray, epsilon, n_actions: int) -> np.ndarray:
    """``(1 − ε) · policy + ε · uniform``; ``epsilon`` may be a scalar or per-state array."""
    base = as_mixed(policy, n_actions)
    eps = np.asarray(epsilon, dtype=float)
    if np.any(eps < 0) or np.any(eps > 1):
        raise ValueError("epsilon must lie in [0, 1]")
    eps = eps.reshape(-1, 1) if eps.ndim == 1 else eps
    return (1.0 - eps) * base + eps / n_actions


def softmax_policy(values: np.ndarray, temperature: float) -> np.ndarray:
    """Row-wise softmax of ``values / temperature``."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    z = np.asarray(values, dtype=float) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def uniform_policy(n_states: int, n_actions: int) -> np.ndarray:
    return np.full((n_states, n_actions), 1.0 / n_actions)


def rule_from_mask(mask: np.ndarray, choice: np.ndarray) -> np.ndarray:
    """Deterministic rule picking ``choice[s]`` (an index into the tie set) in every state."""
    mask = np.asarray(mask, dtype=bool)
    out = np.empty(mask.shape[0], dtype=np.int64)
    for s in range(mask.shape[0]):
        idx = np.flatnonzero(mask[s])
        out[s] = idx[int(choice[s]) % len(idx)]
    return out


def random_rule_from_mask(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A deterministic tie-break rule drawn uniformly from the tie sets."""
    mask = np.asarray(mask, dtype=bool)
    counts = mask.sum(axis=1)
    if np.any(counts == 0):
        raise ValueError("every state needs a non-empty tie set")
    pick = rng.integers(0, counts)
    return rule_from_mask(mask, pick)
