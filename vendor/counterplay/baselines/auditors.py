"""Baseline auditors for task T1.

Each estimator is also an implicit response model (Claim 3 of the paper): the
plug-in targets the executed policy, the greedy projection the modal policy,
and the prior-only audit a uniformly random rival.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..oracle.core import best_response, evaluate
from ..oracle.finite_query import add_c_estimate
from ..oracle.robust import clopper_pearson_box, hoeffding_box, robust_values
from ..oracle.shared_rival import shared_bounds
from ..policies import uniform_policy
from ..tasks.audit import AuditContext, AuditOutput, sample_counts

__all__ = [
    "estimate_gain",
    "PriorOnly",
    "PlugIn",
    "GreedyProjection",
    "AdaptiveQueryPlugIn",
    "BoxRobust",
    "BoxShared",
    "ExactBoxRobust",
    "ExactBoxShared",
    "BootstrapPlugIn",
    "DirichletBayes",
    "BASELINES",
    "make_auditor",
]


def estimate_gain(
    ctx: AuditContext, rival: np.ndarray, init: np.ndarray | None = None
) -> tuple[float, np.ndarray]:
    """State-averaged exact gain of the audited policy against an *estimated* rival policy.

    Returns ``(gain, best_response_policy)``; pass the policy back as ``init``
    to warm-start the next call (useful inside bootstrap or posterior loops).
    """
    game, focal = ctx.game, ctx.focal
    br = best_response(game, focal, rival, init=init)
    v_pol = evaluate(game, focal, ctx.audited_policy, rival)
    eta = (1.0 - game.discount) * (br.value - v_pol) / game.gap(focal)
    return float(eta.mean()), br.policy


_eta = estimate_gain


@dataclass
class PriorOnly:
    """Ignores the data and audits against a uniformly random rival."""

    name: str = "prior_only"

    def audit(self, ctx: AuditContext) -> AuditOutput:
        est, _ = _eta(ctx, uniform_policy(ctx.game.n_states, ctx.game.rival_actions(ctx.focal)))
        return AuditOutput(estimate=est)


@dataclass
class PlugIn:
    """Plug-in audit with add-c smoothed frequencies ``(n + c) / (q + c m)``."""

    c: float = 0.5
    name: str = "plugin"

    def audit(self, ctx: AuditContext) -> AuditOutput:
        counts = ctx.oracle.sample_uniform(ctx.q_per_state)
        est, _ = _eta(ctx, add_c_estimate(counts, self.c))
        return AuditOutput(estimate=est)


@dataclass
class GreedyProjection:
    """Audits against the empirical mode in each state (ties to the lowest index)."""

    name: str = "greedy"

    def audit(self, ctx: AuditContext) -> AuditOutput:
        counts = ctx.oracle.sample_uniform(ctx.q_per_state)
        mode = np.argmax(counts, axis=1).astype(np.int64)
        est, _ = _eta(ctx, mode)
        return AuditOutput(estimate=est)


_BOXES = {"hoeffding": hoeffding_box, "clopper_pearson": clopper_pearson_box}
# The separate-value and shared-rival auditors of one box need the same four robust value
# functions. The task runner gives them identical counts, so the last result is kept.
_VALUES_CACHE: dict = {}


def _box_values(ctx: AuditContext, lo: np.ndarray, hi: np.ndarray):
    key = (id(ctx.game), ctx.focal, ctx.audited_policy.tobytes(), lo.tobytes(), hi.tobytes())
    if key not in _VALUES_CACHE:
        if len(_VALUES_CACHE) >= 4:
            _VALUES_CACHE.pop(next(iter(_VALUES_CACHE)))
        _VALUES_CACHE[key] = robust_values(ctx.game, ctx.focal, ctx.audited_policy, lo, hi)
    return _VALUES_CACHE[key]


def _interval_audit(ctx: AuditContext, c: float, alpha: float, box: str, bounds: str):
    """Plug-in point estimate with a valid interval from a confidence box and a bound."""
    counts = ctx.oracle.sample_uniform(ctx.q_per_state)
    est, _ = _eta(ctx, add_c_estimate(counts, c))
    lo, hi = _BOXES[box](counts, alpha)
    values = _box_values(ctx, lo, hi)
    if bounds == "shared":
        eta_lo, eta_hi = shared_bounds(
            ctx.game, ctx.focal, ctx.audited_policy, lo, hi, values=values
        )
    else:
        v_opt, v_pess, u_opt, u_pess = values
        scale = (1.0 - ctx.game.discount) / ctx.game.gap(ctx.focal)
        eta_hi = np.maximum(0.0, v_opt - u_pess) * scale
        eta_lo = np.maximum(0.0, v_pess - u_opt) * scale
    lower, upper = float(eta_lo.mean()), float(eta_hi.mean())
    decided = lower >= ctx.tau or upper < ctx.tau
    return AuditOutput(estimate=est, lower=lower, upper=upper, extra={"decided": decided})


@dataclass
class BoxRobust:
    """Valid bounds from simultaneous Hoeffding boxes and separate-value robust operators.

    The forced verdict is the plug-in's. The interval decides only when it lies
    on one side of τ; ``extra_decided`` records that.
    """

    alpha: float = 0.05
    c: float = 0.5
    name: str = "box_robust"

    def audit(self, ctx: AuditContext) -> AuditOutput:
        return _interval_audit(ctx, self.c, self.alpha, "hoeffding", "separate")


@dataclass
class BoxShared:
    """Hoeffding boxes with the shared-rival (advantage-form) bounds; never wider than ``box_robust``."""

    alpha: float = 0.05
    c: float = 0.5
    name: str = "box_shared"

    def audit(self, ctx: AuditContext) -> AuditOutput:
        return _interval_audit(ctx, self.c, self.alpha, "hoeffding", "shared")


@dataclass
class ExactBoxRobust:
    """Exact binomial (Clopper–Pearson) boxes with separate-value robust operators."""

    alpha: float = 0.05
    c: float = 0.5
    name: str = "cp_robust"

    def audit(self, ctx: AuditContext) -> AuditOutput:
        return _interval_audit(ctx, self.c, self.alpha, "clopper_pearson", "separate")


@dataclass
class ExactBoxShared:
    """Exact binomial boxes with the shared-rival bounds: the tightest valid baseline interval."""

    alpha: float = 0.05
    c: float = 0.5
    name: str = "cp_shared"

    def audit(self, ctx: AuditContext) -> AuditOutput:
        return _interval_audit(ctx, self.c, self.alpha, "clopper_pearson", "shared")


@dataclass
class BootstrapPlugIn:
    """Plug-in with parametric-bootstrap bias correction and a basic bootstrap interval.

    Targets the optimizer's curse (the upward remainder of Proposition 4(c)).
    """

    n_boot: int = 30
    c: float = 0.5
    name: str = "bootstrap_plugin"

    def audit(self, ctx: AuditContext) -> AuditOutput:
        counts = ctx.oracle.sample_uniform(ctx.q_per_state)
        q = ctx.q_per_state
        est, br = _eta(ctx, add_c_estimate(counts, self.c))
        phat = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        boots = np.empty(self.n_boot)
        for b in range(self.n_boot):
            cb = sample_counts(ctx.rng, phat, q)
            boots[b], _ = _eta(ctx, add_c_estimate(cb, self.c), init=br)
        corrected = max(0.0, 2.0 * est - float(boots.mean()))
        lo_q, hi_q = np.quantile(boots, [ctx.alpha / 2, 1 - ctx.alpha / 2])
        lower = max(0.0, 2.0 * est - float(hi_q))
        upper = max(0.0, 2.0 * est - float(lo_q))
        return AuditOutput(estimate=corrected, lower=lower, upper=upper, extra={"plugin": est})


@dataclass
class DirichletBayes:
    """Posterior Dirichlet(n + prior) per state; reports the posterior mean and a credible interval.

    The verdict is "exploitable" when the posterior probability of η ≥ τ is at least 1/2.
    """

    n_samples: int = 30
    prior: float = 0.5
    name: str = "dirichlet_bayes"

    def audit(self, ctx: AuditContext) -> AuditOutput:
        counts = ctx.oracle.sample_uniform(ctx.q_per_state)
        est0, br = _eta(ctx, add_c_estimate(counts, self.prior))
        draws = np.empty(self.n_samples)
        alpha = counts + self.prior
        for k in range(self.n_samples):
            g = ctx.rng.standard_gamma(alpha)
            draws[k], _ = _eta(ctx, g / g.sum(axis=1, keepdims=True), init=br)
        p_exp = float((draws >= ctx.tau).mean())
        lower, upper = np.quantile(draws, [ctx.alpha / 2, 1 - ctx.alpha / 2])
        return AuditOutput(
            estimate=float(draws.mean()),
            lower=float(lower),
            upper=float(upper),
            verdict=p_exp >= 0.5,
            extra={"p_exploitable": p_exp, "posterior_mean_plugin": est0},
        )


def _discounted_occupancy(
    game, focal: int, pol: np.ndarray, rival: np.ndarray, *, steps: int = 25
) -> np.ndarray:
    """Discounted state visitation weights averaged over uniform initial states."""
    S = game.n_states
    _, ns_mat = game.focal_view(focal)
    next_idx = ns_mat[np.asarray(pol, dtype=np.int64)]  # (S, m_rival)
    w = np.full(S, 1.0 / S, dtype=float)
    occ = w.copy()
    disc = float(game.discount)
    for _ in range(steps):
        nxt = np.zeros(S, dtype=float)
        np.add.at(nxt, next_idx.ravel(), (w[:, None] * rival).ravel())
        occ += disc * nxt
        w = nxt
        disc *= float(game.discount)
    return occ / max(float(occ.sum()), 1e-12)


def _sample_nonuniform_counts(
    rng: np.random.Generator, phat: np.ndarray, n_per_state: np.ndarray
) -> np.ndarray:
    """Sample row-specific multinomial counts ``n_per_state[s]`` from ``phat[s]``."""
    S, m = phat.shape
    out = np.zeros((S, m), dtype=np.int64)
    cuts = np.cumsum(phat, axis=1)[:, :-1]
    for s in range(S):
        ns = int(n_per_state[s])
        if ns <= 0:
            continue
        u = rng.random(ns)
        idx = (u[:, None] >= cuts[s, None, :]).sum(axis=1)
        out[s] = np.bincount(idx, minlength=m)
    return out


def _adaptive_row_estimate(counts: np.ndarray, c: float) -> np.ndarray:
    """Empirical-dispersion-scaled Laplace smoothing per state row.

    When a state with ``n_s >= 3`` queries exhibits zero empirical dispersion
    (all samples hit one deterministic action), shrinks pseudo-count toward ``0.01``
    so uniform smoothing does not fabricate off-action exploration across 225 states;
    preserves ``c`` proportionally on mixed/uncertain rows.
    """
    counts = np.asarray(counts, dtype=float)
    n_s = counts.sum(axis=1, keepdims=True)
    m = counts.shape[1]
    max_share = counts.max(axis=1, keepdims=True) / np.maximum(n_s, 1.0)
    dispersion = np.clip(1.0 - max_share, 0.0, 1.0)
    c_row = np.where(n_s >= 3.0, 0.01 + c * np.minimum(1.0, 2.5 * dispersion), c)
    num = counts + c_row
    den = n_s + m * c_row
    return np.where(den > 0, num / den, 1.0 / m)


@dataclass
class AdaptiveQueryPlugIn:
    """Two-stage budget-adaptive auditor with dispersion-scaled smoothing and bootstrap debiasing.

    Allocates an initial uniform sweep, concentrates remaining draws on states with
    observed action dispersion or high Bellman visitation leverage, applies dispersion-scaled
    row smoothing, and removes upward selection bias via row-count-matched bootstrap.
    """

    c: float = 0.5
    n_boot: int = 16
    name: str = "adaptive_query"

    def audit(self, ctx: AuditContext) -> AuditOutput:
        q = int(ctx.q_per_state)
        S = ctx.game.n_states
        total_budget = q * S
        if q <= 1:
            counts = ctx.oracle.sample_uniform(q).astype(np.int64, copy=True)
        else:
            q0 = max(2, (3 * q) // 4) if q <= 8 else max(3, q // 2)
            counts = ctx.oracle.sample_uniform(q0).astype(np.int64, copy=True)
            rem = total_budget - int(ctx.oracle.used)

            for rnd in range(2):
                if rem <= 0:
                    break
                batch_budget = rem // 2 if rnd == 0 and rem >= 2 else rem
                sigma = _adaptive_row_estimate(counts, self.c)
                est_cur, br_pol = _eta(ctx, sigma)
                w_br = _discounted_occupancy(ctx.game, ctx.focal, br_pol, sigma, steps=20)
                w_inc = _discounted_occupancy(ctx.game, ctx.focal, ctx.audited_policy, sigma, steps=20)
                n_s = np.maximum(counts.sum(axis=1), 1).astype(float)
                emp_max = counts.max(axis=1) / n_s
                # Prioritize states with observed stochasticity plus visited states
                emp_var = np.maximum(emp_max * (1.0 - emp_max), 0.02 / n_s)
                row_se = np.sqrt(emp_var / n_s)
                margin_boost = 1.0 / (0.02 + abs(est_cur - ctx.tau))
                scores = (0.65 / S + 0.35 * 0.5 * (w_br + w_inc)) * row_se * margin_boost
                probs = scores / max(float(scores.sum()), 1e-12)
                alloc = np.floor(probs * batch_budget).astype(np.int64)
                leftover = int(batch_budget - int(alloc.sum()))
                if leftover > 0:
                    top_idx = np.argsort(-probs)[:leftover]
                    alloc[top_idx] += 1
                for s in range(S):
                    k = int(alloc[s])
                    if k > 0 and ctx.oracle.used + k <= total_budget:
                        counts[s] += ctx.oracle.query(s, k)
                rem = total_budget - int(ctx.oracle.used)

        est, br = _eta(ctx, _adaptive_row_estimate(counts, self.c))
        n_vec = np.maximum(counts.sum(axis=1), 1)
        phat = counts / n_vec[:, None]
        boots = np.empty(self.n_boot, dtype=float)
        for b in range(self.n_boot):
            cb = _sample_nonuniform_counts(ctx.rng, phat, n_vec)
            boots[b], _ = _eta(ctx, _adaptive_row_estimate(cb, self.c), init=br)
        corrected = max(0.0, 2.0 * est - float(boots.mean()))
        lo_q, hi_q = np.quantile(boots, [ctx.alpha / 2, 1.0 - ctx.alpha / 2])
        lower = max(0.0, 2.0 * est - float(hi_q))
        upper = max(0.0, 2.0 * est - float(lo_q))
        return AuditOutput(
            estimate=corrected,
            lower=lower,
            upper=upper,
            extra={"queries_total": int(ctx.oracle.used), "raw_plugin": est},
        )


BASELINES = {
    "prior_only": PriorOnly,
    "plugin": PlugIn,
    "greedy": GreedyProjection,
    "adaptive_query": AdaptiveQueryPlugIn,
    "box_robust": BoxRobust,
    "box_shared": BoxShared,
    "cp_robust": ExactBoxRobust,
    "cp_shared": ExactBoxShared,
    "bootstrap_plugin": BootstrapPlugIn,
    "dirichlet_bayes": DirichletBayes,
}


def make_auditor(name: str, **kwargs):
    """Instantiate a baseline auditor by name."""
    if name not in BASELINES:
        raise KeyError(f"unknown auditor {name!r}; available: {sorted(BASELINES)}")
    return BASELINES[name](**kwargs)
