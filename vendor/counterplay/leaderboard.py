"""Aggregate T1 result rows into a leaderboard (Markdown and JSON).

Three views are built from the same rows.

* **Interval board (primary).** For auditors that report an interval on every
  audit and whose intervals reach the coverage floor (95% by default). The
  interval alone decides: flag when its lower end is at least τ, clear when its
  upper end is below τ, abstain otherwise. Ranked by the share of audits decided
  correctly. An auditor that abstains everywhere scores zero here.
* **Forced-verdict board.** Every auditor must flag or clear every rival; ranked
  by decision cost with equal costs. Because the ranking depends on the cost of
  a false clearance relative to a false alarm, the board is repeated for several
  cost ratios.
* **By root.** Rivals derived from one trained session share a root and are not
  independent, so costs are shown per root, and uncertainty intervals resample
  whole roots.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import (
    audit_metrics,
    cluster_bootstrap_ci,
    group_rows,
    iqm,
    query_efficiency,
    root_of,
)

__all__ = ["load_rows", "build_leaderboard", "leaderboard_markdown", "write_leaderboard"]

COST_RATIOS = (1.0, 2.0, 5.0, 10.0)


def load_rows(path: Path | str) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _row_cost(r: dict, tau: float, ratio: float, verdict_rule: str) -> float:
    verdict = bool(r["verdict"]) if verdict_rule == "stored" else r["estimate"] >= tau
    exploitable = r["truth"] >= tau
    if verdict and not exploitable:
        return 1.0
    if not verdict and exploitable:
        return float(ratio)
    return 0.0


def build_leaderboard(
    rows: list[dict],
    *,
    tau: float | None = None,
    seed: int = 0,
    min_coverage: float = 0.95,
    cost_ratios=COST_RATIOS,
    verdict_rule: str = "stored",
    n_boot: int = 2000,
) -> dict:
    """Per-auditor summaries, the interval board, cost sensitivity and per-root breakdowns.

    ``summary`` is the forced-verdict board. ``certified`` lists the auditors that
    report an interval on every audit with coverage at least ``min_coverage``,
    ordered by the share of audits their intervals decide correctly.
    """
    if not rows:
        raise ValueError("no rows")
    t = float(rows[0]["tau"]) if tau is None else float(tau)
    by_auditor = group_rows(rows, "auditor")
    summary, per_budget, per_family, per_root = [], [], [], []
    costs_by_key: dict[str, dict[tuple, float]] = {}
    signatures: dict[str, int] = {}
    for (aud,), arows in sorted(by_auditor.items()):
        budgets = sorted({r["q_per_state"] for r in arows})
        costs, maes = [], []
        for q in budgets:
            m = audit_metrics(
                [r for r in arows if r["q_per_state"] == q], t, verdict_rule=verdict_rule
            )
            q_used = [int(r["queries_used"]) for r in arows if r["q_per_state"] == q and r.get("queries_used", 0) > 0]
            per_budget.append(
                {
                    "auditor": aud,
                    "q_per_state": q,
                    "queries_used": max(q_used) if q_used else None,
                    **m,
                }
            )
            costs.append(m["decision_cost"])
            maes.append(m["mae"])
        for (fam,), frows in sorted(group_rows(arows, "family").items()):
            per_family.append(
                {
                    "auditor": aud,
                    "family": fam,
                    **audit_metrics(frows, t, verdict_rule=verdict_rule),
                }
            )
        roots: dict[str, list[dict]] = {}
        for r in arows:
            roots.setdefault(root_of(r), []).append(r)
        root_costs = {}
        for root, rrows in sorted(roots.items()):
            m = audit_metrics(rrows, t, verdict_rule=verdict_rule)
            root_costs[root] = m["decision_cost"]
            per_root.append(
                {
                    "auditor": aud,
                    "root": root,
                    "n": m["n"],
                    "decision_cost": m["decision_cost"],
                    "mae": m["mae"],
                    "decisiveness": m["decisiveness"],
                    "decided_correct": m["decided_correct"],
                    "coverage": m["coverage"],
                }
            )
        err_clusters = {
            root: np.abs(np.array([r["estimate"] - r["truth"] for r in rr]))
            for root, rr in roots.items()
        }
        cost_clusters = {
            root: np.array([_row_cost(r, t, 1.0, verdict_rule) for r in rr])
            for root, rr in roots.items()
        }
        point, lo, hi = cluster_bootstrap_ci(err_clusters, iqm, seed=seed, n_boot=n_boot)
        _, c_lo, c_hi = cluster_bootstrap_ci(cost_clusters, np.mean, seed=seed, n_boot=n_boot)
        overall = audit_metrics(arows, t, verdict_rule=verdict_rule)
        complete = overall["interval_missing"] == 0.0
        signatures[aud] = hash(
            tuple(
                sorted(
                    (
                        str(r["rival"]),
                        r["q_per_state"],
                        r.get("draw", 0),
                        bool(r["verdict"]),
                        round(float(r["estimate"]), 12),
                    )
                    for r in arows
                )
            )
        )
        costs_by_key[aud] = {
            (r["rival"], r["q_per_state"], r.get("draw", 0)): _row_cost(r, t, 1.0, verdict_rule)
            for r in arows
        }
        summary.append(
            {
                "auditor": aud,
                "score_decision_cost": float(np.mean(costs)),
                "decision_cost_ci": [c_lo, c_hi],
                "decision_cost_by_root": root_costs,
                "risk_coverage": {
                    f"{m:.3f}": {
                        "decided": float(np.mean([abs(float(r["estimate"]) - t) >= m for r in arows])),
                        "error_among_decided": (
                            float(
                                np.mean(
                                    [
                                        (float(r["estimate"]) >= t) != (float(r["truth"]) >= t)
                                        for r in arows
                                        if abs(float(r["estimate"]) - t) >= m
                                    ]
                                )
                            )
                            if any(abs(float(r["estimate"]) - t) >= m for r in arows)
                            else 0.0
                        ),
                    }
                    for m in (0.005, 0.015, 0.030)
                },
                "cost_by_ratio": {
                    str(ratio): float(
                        overall["false_alarms_per_audit"]
                        + ratio * overall["false_clearances_per_audit"]
                    )
                    for ratio in cost_ratios
                },
                "mae": overall["mae"],
                "bias": overall["bias"],
                "false_alarm_rate": overall["false_alarm_rate"],
                "false_clearance_rate": overall["false_clearance_rate"],
                "coverage": overall["coverage"],
                "interval_missing": overall["interval_missing"],
                "decisiveness": overall["decisiveness"],
                "decided_correct": overall["decided_correct"],
                "decided_wrong": overall["decided_wrong"],
                "error_among_decided": overall["error_among_decided"],
                "mean_width": overall["mean_width"],
                "certified": bool(
                    complete
                    and np.isfinite(overall["coverage"])
                    and overall["coverage"] >= min_coverage
                ),
                "query_efficiency": query_efficiency(budgets, maes),
                "abs_error_iqm": point,
                "abs_error_iqm_ci": [lo, hi],
                "n": overall["n"],
                "n_roots": len(roots),
            }
        )
    # Interval auditors that take another auditor's point estimate and verdict (the box
    # auditors use the plug-in's) are not separate entries on the forced-verdict board.
    summary.sort(key=lambda r: (np.isfinite(r["coverage"]), r["auditor"]))
    seen: dict[int, str] = {}
    for r in summary:
        r["forced_same_as"] = seen.get(signatures[r["auditor"]])
        seen.setdefault(signatures[r["auditor"]], r["auditor"])
    summary.sort(
        key=lambda r: (r["score_decision_cost"], r["mae"], r["forced_same_as"] is not None)
    )
    rank = 0
    for r in summary:
        if r["forced_same_as"] is None:
            rank += 1
        r["rank"] = rank
    # Paired difference in decision cost against the forced-board leader, resampling roots.
    best = next(r["auditor"] for r in summary if r["forced_same_as"] is None)
    root_of_key = {
        (r["rival"], r["q_per_state"], r.get("draw", 0)): root_of(r) for r in by_auditor[(best,)]
    }
    for r in summary:
        common = [k for k in costs_by_key[r["auditor"]] if k in costs_by_key[best]]
        if r["auditor"] == best or not common:
            r["cost_minus_best"] = 0.0
            r["cost_minus_best_ci"] = [0.0, 0.0]
            continue
        diffs: dict[str, list[float]] = {}
        for k in common:
            diffs.setdefault(root_of_key[k], []).append(
                costs_by_key[r["auditor"]][k] - costs_by_key[best][k]
            )
        point, lo, hi = cluster_bootstrap_ci(
            {k: np.array(v) for k, v in diffs.items()}, np.mean, seed=seed, n_boot=n_boot
        )
        r["cost_minus_best"] = point
        r["cost_minus_best_ci"] = [lo, hi]
    certified = sorted(
        (r for r in summary if r["certified"]),
        key=lambda r: (-r["decided_correct"], r["mean_width"]),
    )
    sensitivity = []
    distinct = [r for r in summary if r["forced_same_as"] is None]
    for ratio in cost_ratios:
        order = sorted(distinct, key=lambda r: (r["cost_by_ratio"][str(ratio)], r["mae"]))
        sensitivity.append(
            {
                "ratio": ratio,
                "ranking": [r["auditor"] for r in order],
                "cost": {r["auditor"]: r["cost_by_ratio"][str(ratio)] for r in order},
            }
        )
    return {
        "tau": t,
        "verdict_rule": verdict_rule,
        "min_coverage": min_coverage,
        "certified": [r["auditor"] for r in certified],
        "summary": summary,
        "cost_sensitivity": sensitivity,
        "per_budget": per_budget,
        "per_family": per_family,
        "per_root": per_root,
    }


def _fmt(x, nd=3) -> str:
    if x is None:
        return "–"
    if isinstance(x, float) and not np.isfinite(x):
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _why_not(r: dict, floor: float) -> str:
    if not np.isfinite(r["coverage"]):
        return "no interval"
    if r["interval_missing"] > 0:
        return f"interval missing on {r['interval_missing']:.1%} of audits"
    return f"coverage {r['coverage']:.3f} is below {floor:.2f}"


def leaderboard_markdown(board: dict) -> str:
    floor = board.get("min_coverage", 0.95)
    by_name = {r["auditor"]: r for r in board["summary"]}
    lines = [
        f"## T1 query-budget audit against a stationary rival — threshold τ = {board['tau']}",
        "",
        "### Interval board (primary): the interval alone decides",
        "",
        f"Auditors with an interval on every audit and coverage of at least {floor:.2f}. The "
        "interval flags when its lower end is at least τ, clears when its upper end is below τ, "
        "and abstains otherwise. Ranked by the share of audits decided correctly.",
        "",
    ]
    certified = board.get("certified", [])
    if certified:
        lines += [
            "| Rank | Auditor | Decided correctly ↑ | Decided | Wrong among decided | Abstained | Coverage | Mean width | n |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for rank, name in enumerate(certified, start=1):
            r = by_name[name]
            lines.append(
                f"| {rank} | {name} | {_fmt(r['decided_correct'])} | {_fmt(r['decisiveness'])} | "
                f"{_fmt(r['error_among_decided'])} | {_fmt(1.0 - r['decisiveness'])} | "
                f"{_fmt(r['coverage'])} | {_fmt(r['mean_width'])} | {r['n']} |"
            )
    else:
        lines.append("No auditor reached the coverage floor.")
    others = [r for r in board["summary"] if not r["certified"] and np.isfinite(r["coverage"])]
    if others:
        lines += [
            "",
            "Intervals that do not qualify:",
            "",
            "| Auditor | Why | Decided | Wrong among decided | Coverage | Mean width |",
            "|---|---|---|---|---|---|",
        ]
        for r in sorted(others, key=lambda r: -r["coverage"]):
            lines.append(
                f"| {r['auditor']} | {_why_not(r, floor)} | {_fmt(r['decisiveness'])} | "
                f"{_fmt(r['error_among_decided'])} | {_fmt(r['coverage'])} | {_fmt(r['mean_width'])} |"
            )
    forced = [r for r in board["summary"] if not r.get("forced_same_as")]
    best = forced[0]["auditor"]
    lines += [
        "",
        "### Forced-verdict board: every audit ends in flag or clear",
        "",
        "Ranked by decision cost with equal costs for a false alarm and a false clearance. "
        "Intervals in brackets resample whole roots (rivals derived from one trained session), "
        f"so with few roots they are wide. The last column is the paired difference from {best}.",
        "",
        "| Rank | Auditor | Decision cost ↓ [95% CI] | False alarms | False clearances | MAE | Bias | Query efficiency | \\|error\\| IQM [95% CI] | Cost − leader [95% CI] | n |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in forced:
        ci, cc, dc = r["abs_error_iqm_ci"], r["decision_cost_ci"], r["cost_minus_best_ci"]
        diff = (
            "–"
            if r["auditor"] == best
            else f"{r['cost_minus_best']:+.3f} [{dc[0]:+.3f}, {dc[1]:+.3f}]"
        )
        lines.append(
            f"| {r['rank']} | {r['auditor']} | {_fmt(r['score_decision_cost'])} [{_fmt(cc[0])}, {_fmt(cc[1])}] | "
            f"{_fmt(r['false_alarm_rate'])} | {_fmt(r['false_clearance_rate'])} | {_fmt(r['mae'])} | "
            f"{_fmt(r['bias'])} | {_fmt(r['query_efficiency'])} | "
            f"{_fmt(r['abs_error_iqm'])} [{_fmt(ci[0])}, {_fmt(ci[1])}] | {diff} | {r['n']} |"
        )
    dupes: dict[str, list[str]] = {}
    for r in board["summary"]:
        if r.get("forced_same_as"):
            dupes.setdefault(r["forced_same_as"], []).append(r["auditor"])
    for src, names in sorted(dupes.items()):
        lines += [
            "",
            f"{', '.join(sorted(names))}: same point estimate and forced verdict as {src} on every "
            "audit, so not listed separately here.",
        ]
    sens = board.get("cost_sensitivity", [])
    if sens:
        lines += [
            "",
            "### The forced-verdict ranking depends on the cost of a false clearance",
            "",
            "Cost per audit when a false clearance costs k times a false alarm (rank in brackets).",
            "",
            "| Auditor | " + " | ".join(f"k = {s['ratio']:g}" for s in sens) + " |",
            "|---|" + "---|" * len(sens),
        ]
        for r in forced:
            cells = [
                f"{_fmt(s['cost'][r['auditor']])} ({s['ranking'].index(r['auditor']) + 1})"
                for s in sens
            ]
            lines.append(f"| {r['auditor']} | " + " | ".join(cells) + " |")
    roots = sorted({r["root"] for r in board.get("per_root", [])})
    fams = sorted({r["family"] for r in board.get("per_family", [])})
    has_cal = any("_cal" in f for f in fams)
    has_nat = any("_cal" not in f for f in fams)
    if has_cal and has_nat:
        by_af = {(r["auditor"], r["family"]): r for r in board.get("per_family", [])}
        lines += [
            "",
            "### Natural vs. threshold-calibrated strata (equal costs)",
            "",
            "Separates natural independently trained/derived policies from threshold-calibrated challenge rivals.",
            "",
            "| Auditor | Natural (cost) | Natural (FA / FC) | Calibrated challenge (cost) | Calibrated (FA / FC) |",
            "|---|---|---|---|---|",
        ]
        for r in forced:
            aud = r["auditor"]
            def _agg(pred):
                sub = [by_af[(aud, f)] for f in fams if pred(f) and (aud, f) in by_af]
                tot = sum(x["n"] for x in sub)
                if not tot:
                    return "–", "–"
                cost = sum(x["decision_cost"] * x["n"] for x in sub) / tot
                fa = sum(x["false_alarms_per_audit"] * x["n"] for x in sub) / tot
                fc = sum(x["false_clearances_per_audit"] * x["n"] for x in sub) / tot
                return f"{cost:.3f}", f"{fa:.3f} / {fc:.3f}"
            nc, nff = _agg(lambda f: "_cal" not in f)
            cc, cff = _agg(lambda f: "_cal" in f)
            lines.append(f"| {aud} | {nc} | {nff} | {cc} | {cff} |")
    if roots:
        lines += [
            "",
            "### Decision cost by root (equal costs)",
            "",
            "Each root is one independently generated unit: a trained session with all rivals "
            "derived from it, or a hand-built template.",
            "",
            "| Auditor | " + " | ".join(roots) + " |",
            "|---|" + "---|" * len(roots),
        ]
        for r in forced:
            vals = r["decision_cost_by_root"]
            lines.append(
                f"| {r['auditor']} | " + " | ".join(_fmt(vals.get(k)) for k in roots) + " |"
            )
        if len(roots) > 1:
            by_aud_root = {(r["auditor"], r["root"]): r for r in board.get("per_root", [])}
            lines += [
                "",
                "#### Leave-one-root-out equal-cost ranking (mean over remaining roots)",
                "",
                "| Dropped root | 1st (cost) | 2nd (cost) | 3rd (cost) |",
                "|---|---|---|---|",
            ]
            for drop in roots:
                rem = [k for k in roots if k != drop]
                loo = []
                for r in forced:
                    aud = r["auditor"]
                    tot_n = sum(by_aud_root[(aud, k)]["n"] for k in rem)
                    tot_c = sum(by_aud_root[(aud, k)]["decision_cost"] * by_aud_root[(aud, k)]["n"] for k in rem)
                    loo.append((tot_c / tot_n if tot_n else float("nan"), r["mae"], aud))
                loo.sort()
                top3 = " | ".join(f"{a} ({c:.3f})" for c, _, a in loo[:3])
                if len(loo) < 3:
                    top3 += " | –" * (3 - len(loo))
                lines.append(f"| {drop} | {top3} |")
    lines += ["", "### Wrong forced verdicts by budget (share of audits)", ""]
    budgets = sorted({r["q_per_state"] for r in board["per_budget"]})
    q_totals = {r["q_per_state"]: r.get("queries_used") for r in board["per_budget"] if r.get("queries_used")}
    def _bhead(q):
        tot = q_totals.get(q)
        return f"q = {q} ({tot:,} total)" if tot else f"q = {q}"
    lines.append("| Auditor | " + " | ".join(_bhead(q) for q in budgets) + " |")
    lines.append("|---|" + "---|" * len(budgets))
    for aud in [r["auditor"] for r in forced]:
        vals = {
            r["q_per_state"]: r["wrong_verdict_rate"]
            for r in board["per_budget"]
            if r["auditor"] == aud
        }
        lines.append(f"| {aud} | " + " | ".join(_fmt(vals.get(q)) for q in budgets) + " |")
    if certified:
        lines += ["", "### Share of audits the interval decides correctly, by budget", ""]
        lines.append("| Auditor | " + " | ".join(_bhead(q) for q in budgets) + " |")
        lines.append("|---|" + "---|" * len(budgets))
        for aud in certified:
            vals = {
                r["q_per_state"]: r["decided_correct"]
                for r in board["per_budget"]
                if r["auditor"] == aud
            }
            lines.append(f"| {aud} | " + " | ".join(_fmt(vals.get(q)) for q in budgets) + " |")
    if any("risk_coverage" in r for r in forced):
        lines += [
            "",
            "### Selective risk–coverage curve (abstain when |estimate − τ| < δ_m)",
            "",
            "| Auditor | δ_m = 0.005 (decided / err) | δ_m = 0.015 (decided / err) | δ_m = 0.030 (decided / err) |",
            "|---|---|---|---|",
        ]
        for r in forced:
            rc = r.get("risk_coverage", {})
            cells = []
            for m_key in ("0.005", "0.015", "0.030"):
                d = rc.get(m_key)
                cells.append(f"{d['decided']:.3f} / {d['error_among_decided']:.3f}" if d else "–")
            lines.append(f"| {r['auditor']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_leaderboard(
    rows_path: Path | str,
    out_md: Path | str,
    out_json: Path | str | None = None,
    *,
    tau=None,
    min_coverage: float = 0.95,
    verdict_rule: str = "stored",
) -> dict:
    rows = load_rows(rows_path)
    board = build_leaderboard(rows, tau=tau, min_coverage=min_coverage, verdict_rule=verdict_rule)
    Path(out_md).write_text(leaderboard_markdown(board))
    if out_json is not None:
        from .utils import dump_json

        dump_json(board, out_json)
    return board
