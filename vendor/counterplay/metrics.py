"""Scoring rules for audit results.

Two ways to score an auditor are kept apart.

* **Forced verdict.** Every audit must end in "flag" or "clear". Errors are false
  alarms and false clearances, combined with explicit costs.
* **Interval verdict.** An auditor that reports an interval is scored on what the
  interval alone settles: *flag* when the lower end is at least τ, *clear* when
  the upper end is below τ, *abstain* otherwise. A missing interval is an
  abstention and counts against coverage.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "audit_metrics",
    "interval_actions",
    "iqm",
    "root_of",
    "stratified_bootstrap_ci",
    "cluster_bootstrap_ci",
    "query_efficiency",
    "group_rows",
]

_ROOT = re.compile(r"-s(\d+)$")


def iqm(x) -> float:
    """Interquartile mean: the mean of the middle 50% of values."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0:
        return float("nan")
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    if hi <= lo:
        return float(x.mean())
    return float(x[lo:hi].mean())


def root_of(row: Mapping) -> str:
    """The independently generated unit a rival derives from.

    Rivals built from the same trained session (its softened, polished and
    calibrated variants) share a root, as do all variants of a hand-built
    template. Rows of one root are not independent, whatever the budget, the
    query draw or the auditor. Uses the row's ``root`` field when present and
    otherwise parses ``…-sNNN`` rival ids; ids without a session suffix fall
    back to the family's base name (``grim_cal0.03`` → ``grim``).
    """
    if row.get("root"):
        return str(row["root"])
    rival = str(row.get("rival", ""))
    m = _ROOT.search(rival)
    if m:
        return f"s{int(m.group(1)):03d}"
    return (rival or str(row.get("family", "unknown"))).split("_")[0]


def interval_actions(rows: Sequence[Mapping], tau: float) -> np.ndarray:
    """Action each row's interval supports: +1 flag, −1 clear, 0 abstain (or no interval)."""
    lo = np.array([r.get("lower", np.nan) for r in rows], dtype=float)
    hi = np.array([r.get("upper", np.nan) for r in rows], dtype=float)
    has = np.isfinite(lo) & np.isfinite(hi)
    act = np.zeros(len(rows), dtype=int)
    act[has & (lo >= tau)] = 1
    act[has & (hi < tau)] = -1
    return act


def audit_metrics(
    rows: Iterable[Mapping],
    tau: float | None = None,
    *,
    cost_fa: float = 1.0,
    cost_fc: float = 1.0,
    verdict_rule: str = "stored",
) -> dict:
    """Error, verdict and interval metrics for a set of audit rows.

    A *false alarm* flags a rival whose truth is below τ; a *false clearance*
    clears one whose truth is at least τ. Decision cost is
    ``(cost_fa · FA + cost_fc · FC) / n``.

    Stored verdicts were made at the τ the task ran with. Scoring them against a
    different τ would move the truth and keep the old decisions, so that is an
    error with the default ``verdict_rule="stored"``. For a threshold sweep
    either rerun the task at each τ, or pass ``verdict_rule="estimate"``, which
    re-decides every row as ``estimate ≥ τ``. That equals rerunning for auditors
    whose verdict is a threshold on the point estimate, and is only an
    approximation for others (the Dirichlet auditor thresholds a posterior
    probability).

    Interval metrics are over *all* rows. ``coverage`` counts a row without an
    interval as not covered, and ``interval_missing`` is the share of such rows,
    so an auditor cannot qualify by reporting intervals only where it is easy.
    ``decisiveness`` is the share of rows whose interval alone settles the
    verdict, ``decided_correct`` the share settled correctly, and
    ``error_among_decided`` the share of settled verdicts that are wrong. For an
    auditor with no interval at all these are NaN.
    """
    rows = list(rows)
    if not rows:
        return {"n": 0}
    if verdict_rule not in ("stored", "estimate"):
        raise ValueError("verdict_rule must be 'stored' or 'estimate'")
    est = np.array([r["estimate"] for r in rows], dtype=float)
    truth = np.array([r["truth"] for r in rows], dtype=float)
    err = est - truth
    out = {
        "n": len(rows),
        "bias": float(err.mean()),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "abs_error_iqm": iqm(np.abs(err)),
    }
    row_taus = {float(r["tau"]) for r in rows if "tau" in r}
    t = float(tau) if tau is not None else float(rows[0]["tau"])
    if verdict_rule == "estimate":
        verdict = est >= t
    else:
        if any(abs(rt - t) > 1e-12 for rt in row_taus):
            raise ValueError(
                f"rows hold verdicts made at tau = {sorted(row_taus)}, not {t}. Rerun the task at "
                "that threshold, or pass verdict_rule='estimate' to re-decide as estimate >= tau."
            )
        verdict = np.array([bool(r["verdict"]) for r in rows])
    exploitable = truth >= t
    fa = (verdict & ~exploitable).sum()
    fc = (~verdict & exploitable).sum()
    n_stable = int((~exploitable).sum())
    n_expl = int(exploitable.sum())
    n = len(rows)
    out.update(
        {
            "tau": t,
            "false_alarm_rate": float(fa / n_stable) if n_stable else float("nan"),
            "false_clearance_rate": float(fc / n_expl) if n_expl else float("nan"),
            "false_alarms_per_audit": float(fa / n),
            "false_clearances_per_audit": float(fc / n),
            "wrong_verdict_rate": float((fa + fc) / n),
            "decision_cost": float((cost_fa * fa + cost_fc * fc) / n),
        }
    )
    lo = np.array([r.get("lower", np.nan) for r in rows], dtype=float)
    hi = np.array([r.get("upper", np.nan) for r in rows], dtype=float)
    has = np.isfinite(lo) & np.isfinite(hi)
    if has.any():
        covered = has & (lo <= truth + 1e-12) & (truth <= hi + 1e-12)
        act = interval_actions(rows, t)
        decided = act != 0
        wrong = ((act == 1) & ~exploitable) | ((act == -1) & exploitable)
        out.update(
            {
                "coverage": float(covered.mean()),
                "interval_missing": float((~has).mean()),
                "mean_width": float((hi[has] - lo[has]).mean()),
                "decisiveness": float(decided.mean()),
                "decided_correct": float((decided & ~wrong).mean()),
                "decided_wrong": float(wrong.mean()),
                "error_among_decided": float(wrong.sum() / decided.sum())
                if decided.any()
                else float("nan"),
                "abstained": float((~decided).mean()),
            }
        )
    else:
        nan = float("nan")
        out.update(
            {
                "coverage": nan,
                "interval_missing": 1.0,
                "mean_width": nan,
                "decisiveness": nan,
                "decided_correct": nan,
                "decided_wrong": nan,
                "error_among_decided": nan,
                "abstained": nan,
            }
        )
    return out


def stratified_bootstrap_ci(
    groups: Mapping[str, np.ndarray],
    stat: Callable[[np.ndarray], float] = iqm,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile interval of ``stat`` over pooled groups.

    Resamples values within each group as if they were independent. Use
    :func:`cluster_bootstrap_ci` when values within a group are dependent, as
    audit rows of the same root session are.
    """
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(v, dtype=float) for v in groups.values() if len(v)]
    pooled = np.concatenate(arrays)
    point = stat(pooled)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        boots[b] = stat(np.concatenate([a[rng.integers(0, len(a), len(a))] for a in arrays]))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def cluster_bootstrap_ci(
    clusters: Mapping[str, np.ndarray],
    stat: Callable[[np.ndarray], float] = np.mean,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile interval of ``stat`` when whole clusters are resampled.

    ``clusters`` maps a root to all the values derived from it (every variant,
    budget and query draw). Each replicate draws roots with replacement and
    keeps each drawn root's values together. With a handful of roots the
    interval is itself imprecise; report the per-root values next to it.
    """
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(v, dtype=float) for v in clusters.values() if len(v)]
    point = stat(np.concatenate(arrays))
    k = len(arrays)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, k, k)
        boots[b] = stat(np.concatenate([arrays[i] for i in pick]))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def query_efficiency(budgets, errors) -> float:
    """Area under error vs log2(budget), normalized by the log-range (lower is better)."""
    b = np.log2(np.asarray(budgets, dtype=float))
    e = np.asarray(errors, dtype=float)
    order = np.argsort(b)
    b, e = b[order], e[order]
    if len(b) == 1:
        return float(e[0])
    area = float(np.sum((e[1:] + e[:-1]) / 2.0 * np.diff(b)))
    return area / float(b[-1] - b[0])


def group_rows(rows: Iterable[Mapping], *keys: str) -> dict[tuple, list[Mapping]]:
    out: dict[tuple, list[Mapping]] = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return dict(out)
