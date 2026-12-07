#!/usr/bin/env python3
"""Statistical utilities: cluster bootstrap CIs, exact finite-sample binomial bounds,
and on-path occupancy divergence estimators.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta as scipy_beta


def parse_seed_range(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def boot_ci(vals: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 20261207) -> list[float]:
    vals = np.asarray(vals, dtype=np.float64)
    clusters = np.asarray(clusters, dtype=np.int64)
    uniq = np.unique(clusters)
    if len(uniq) == 0:
        return [0.0, 0.0, 0.0]
    by_c = [vals[clusters == u] for u in uniq]
    c_means = np.array([float(np.mean(x)) for x in by_c], dtype=np.float64)
    c_weights = np.array([len(x) for x in by_c], dtype=np.float64)
    mu = float(np.sum(c_means * c_weights) / np.sum(c_weights))
    if len(uniq) == 1:
        return [round(mu, 4), round(mu, 4), round(mu, 4)]
    rng = np.random.default_rng(seed)
    n_u = len(uniq)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    w_b = c_weights[idx]
    m_b = np.sum(c_means[idx] * w_b, axis=1) / np.sum(w_b, axis=1)
    lo, hi = np.percentile(m_b, [2.5, 97.5])
    return [round(mu, 4), round(float(lo), 4), round(float(hi), 4)]


def paired_diff_ci(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 20261207) -> list[float]:
    return boot_ci(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64), clusters, n_boot=n_boot, seed=seed)


def clopper_pearson_lcb(k: int, n: int, alpha: float = 0.025) -> float:
    """Exact one-sided Clopper-Pearson lower confidence bound on Binomial(n, p)."""
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return float(alpha ** (1.0 / n))
    return float(scipy_beta.ppf(alpha, k, n - k + 1))


def clopper_pearson_ucb(k: int, n: int, alpha: float = 0.025) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound on Binomial(n, p)."""
    if n <= 0 or k >= n:
        return 1.0
    if k <= 0:
        return float(1.0 - (alpha ** (1.0 / n)))
    return float(scipy_beta.ppf(1.0 - alpha, k + 1, n - k))


def hoeffding_tv_lcb(p1_hat: float, n1: int, p0_hat: float, n0: int, alpha: float = 0.05) -> float:
    """Two-sample Hoeffding lower bound on TPR - FPR."""
    rad = float(np.sqrt(np.log(2.0 / alpha) * (1.0 / max(n1, 1) + 1.0 / max(n0, 1)) / 2.0))
    return max(0.0, float(p1_hat - p0_hat - rad))


def exact_tv_lcb_split(X0: np.ndarray, X1: np.ndarray, alpha: float = 0.05, n_bonferroni: int = 1) -> tuple[float, float, float, float, float]:
    """Exact finite-sample (1 - alpha) lower bound on TV(P0, P1) using 30/20/50 split
    and union-bounded one-sided Clopper-Pearson bounds (no Wald approximation).

    Returns (cp_tv_lcb, raw_tv_hat, p1_test, p0_test, hoeffding_tv_lcb).
    """
    n0, n1 = X0.shape[0], X1.shape[0]
    n0_tr, n0_val = int(0.30 * n0), int(0.50 * n0)
    n1_tr, n1_val = int(0.30 * n1), int(0.50 * n1)
    X0_tr, X0_val, X0_te = X0[:n0_tr], X0[n0_tr:n0_val], X0[n0_val:]
    X1_tr, X1_val, X1_te = X1[:n1_tr], X1[n1_tr:n1_val], X1[n1_val:]

    d = X0.shape[1]
    mu0 = np.mean(X0_tr, axis=0)
    mu1 = np.mean(X1_tr, axis=0)
    c0 = np.cov(X0_tr, rowvar=False) if X0_tr.shape[0] > 1 else np.eye(d)
    c1 = np.cov(X1_tr, rowvar=False) if X1_tr.shape[0] > 1 else np.eye(d)
    sig = 0.5 * (c0 + c1) + 1e-4 * np.eye(d)
    w = np.linalg.solve(sig, mu1 - mu0)
    if float(np.linalg.norm(w)) < 1e-12:
        return 0.0, 0.0, 0.5, 0.5, 0.0

    s0_val = X0_val @ w
    s1_val = X1_val @ w
    all_val = np.sort(np.unique(np.concatenate([s0_val, s1_val])))
    best_thr, best_j = 0.0, -1.0
    for thr in all_val:
        j = float(np.mean(s1_val >= thr) - np.mean(s0_val >= thr))
        if j > best_j:
            best_j = j
            best_thr = float(thr)

    n_te1 = max(X1_te.shape[0], 1)
    n_te0 = max(X0_te.shape[0], 1)
    k1 = int(np.sum((X1_te @ w) >= best_thr))
    k0 = int(np.sum((X0_te @ w) >= best_thr))
    p1_hat = float(k1 / n_te1)
    p0_hat = float(k0 / n_te0)

    alpha_each = alpha / (2.0 * max(n_bonferroni, 1))
    p1_lb = clopper_pearson_lcb(k1, n_te1, alpha=alpha_each)
    p0_ub = clopper_pearson_ucb(k0, n_te0, alpha=alpha_each)
    cp_lcb = max(0.0, p1_lb - p0_ub)
    hoeff_lcb = hoeffding_tv_lcb(p1_hat, n_te1, p0_hat, n_te0, alpha=alpha / max(n_bonferroni, 1))
    return cp_lcb, max(0.0, p1_hat - p0_hat), p1_hat, p0_hat, hoeff_lcb


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()
