"""Scoring forecasts of a live gain, with constant-forecast baselines.

A forecast of what a deviation will earn against a rival that keeps learning
has to beat more than the frozen audit, which is biased upward by construction
(the deviation was chosen because it looks good against a frozen rival). The
cheapest honest comparator predicts the same number for every session: the
typical live gain in *other* sessions. It knows nothing about the session's
policies, tables or state.

Constants are cross-fitted. Sessions are split into folds, and each session's
constant is the median live gain of the sessions outside its fold, so no
session's outcome enters its own forecast.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

__all__ = ["crossfit_constant", "balanced_sign_accuracy", "paired_ci", "compare_forecasts"]


def crossfit_constant(outcome, fold, group=None) -> np.ndarray:
    """Out-of-fold median of ``outcome`` for every observation.

    With ``group`` the median is taken within the observation's group (for
    example the rival's learning rule, when the auditor is assumed to know it);
    without it the median pools every group.
    """
    y = np.asarray(outcome, dtype=float)
    fold = np.asarray(fold)
    grp = np.zeros(len(y), dtype=int) if group is None else np.asarray(group)
    out = np.empty(len(y))
    for f in np.unique(fold):
        for k in np.unique(grp):
            target = (fold == f) & (grp == k)
            source = (fold != f) & (grp == k)
            if target.any():
                if not source.any():
                    raise ValueError("a fold has no out-of-fold observations to fit on")
                out[target] = np.median(y[source])
    return out


def balanced_sign_accuracy(pred, outcome) -> float:
    """Mean of the accuracy on sessions that lose (outcome < 0) and on those that do not.

    A forecast that always predicts a loss scores 0.5, however common losses are.
    """
    p = np.asarray(pred, dtype=float) < 0
    y = np.asarray(outcome, dtype=float) < 0
    parts = [float((p[y == c] == c).mean()) for c in (True, False) if (y == c).any()]
    return float(np.mean(parts))


def paired_ci(diff, *, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0):
    """Mean of paired differences with a percentile bootstrap interval over sessions."""
    d = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi)


def compare_forecasts(
    outcome, forecasts: Mapping[str, Sequence[float]], *, reference: str, seed: int = 0
) -> dict:
    """MAE, sign accuracy and balanced sign accuracy of each forecast, and paired
    differences from ``reference`` (negative MAE difference: the forecast is better).

    Sign accuracy compares ``sign(forecast)`` with ``sign(outcome)``, as in the
    paper's Table 2.
    """
    y = np.asarray(outcome, dtype=float)
    ref = np.asarray(forecasts[reference], dtype=float)
    out = {}
    for name, f in forecasts.items():
        f = np.asarray(f, dtype=float)
        right = np.sign(f) == np.sign(y)
        row = {
            "mae": float(np.abs(f - y).mean()),
            "sign_right": float(right.mean()),
            "balanced_sign": balanced_sign_accuracy(f, y),
        }
        if name != reference:
            d, lo, hi = paired_ci(np.abs(f - y) - np.abs(ref - y), seed=seed)
            row["mae_minus_reference"] = d
            row["mae_minus_reference_ci"] = [lo, hi]
            d, lo, hi = paired_ci(
                right.astype(float) - (np.sign(ref) == np.sign(y)).astype(float), seed=seed
            )
            row["sign_minus_reference"] = d
            row["sign_minus_reference_ci"] = [lo, hi]
        out[name] = row
    return out
