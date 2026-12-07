"""Command-line interface: ``counterplay <command> ...``.

Commands
--------
info                         versions and whether Numba is active
selfcheck [--quick]          numerical checks of the oracle (exit 1 on failure)
zoo build --out DIR          build an agent zoo from a preset or TOML config
zoo verify DIR               check every entry's digest
zoo summary DIR              families, splits and label ranges
audit run --zoo DIR --out F  run task T1 baselines and write JSONL rows
leaderboard F --out MD       aggregate rows into a leaderboard
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from ._version import __version__

__all__ = ["main"]


def _cmd_info(_args) -> int:
    from .learners import NUMBA_AVAILABLE

    info = {
        "counterplay": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba_active": NUMBA_AVAILABLE,
    }
    for mod in ("scipy", "numba", "gymnasium", "pettingzoo", "matplotlib"):
        try:
            info[mod] = __import__(mod).__version__
        except ImportError:
            info[mod] = None
    print(json.dumps(info, indent=2))
    return 0


def _cmd_selfcheck(args) -> int:
    from .selfcheck import run_selfcheck

    results = run_selfcheck(quick=args.quick)
    width = max(len(c.name) for c in results)
    for c in results:
        status = "SKIP" if c.skipped else ("PASS" if c.passed else "FAIL")
        print(f"{status}  {c.name:<{width}}  {c.seconds:6.2f}s  {c.detail}")
    failed = [c for c in results if not c.passed]
    skipped = [c for c in results if c.skipped]
    passed = len(results) - len(failed) - len(skipped)
    suffix = f" ({len(skipped)} skipped)" if skipped else ""
    print(f"\n{passed}/{len(results)} checks passed{suffix}")
    return 1 if failed else 0


def _load(args) -> dict:
    from .utils import load_config

    return load_config(args.config if args.config else args.preset)


def _cmd_zoo_build(args) -> int:
    from .zoo import build_zoo

    cfg = _load(args)
    zoo = build_zoo(cfg, args.out)
    print(json.dumps(zoo.summary(), indent=2))
    return 0


def _cmd_zoo_verify(args) -> int:
    from .zoo import ZooIntegrityError, load_zoo

    try:
        n = load_zoo(args.zoo).verify_all()
    except ZooIntegrityError as exc:
        print(f"FAIL: {exc}")
        return 1
    print(f"OK: {n} entries verified")
    return 0


def _cmd_zoo_summary(args) -> int:
    from .zoo import load_zoo

    print(json.dumps(load_zoo(args.zoo).summary(), indent=2))
    return 0


def _resolve_stationary_auditor(spec: str, params: dict, isolate: bool):
    from .baselines import make_auditor
    from .tasks.sandbox import IsolatedStationaryAuditor

    if isolate:
        return IsolatedStationaryAuditor(spec)
    if ":" in spec:
        import importlib

        mod_name, cls_name = spec.split(":", 1)
        cls = getattr(importlib.import_module(mod_name), cls_name)
        return cls(**params.get(spec, {}))
    return make_auditor(spec, **params.get(spec, {}))


def _resolve_adaptive_auditor(spec: str, isolate: bool):
    from .baselines.adaptive import ADAPTIVE_BASELINES, make_adaptive_auditor
    from .tasks.sandbox import IsolatedAdaptiveAuditor

    if ":" in spec:
        import importlib

        mod_name, cls_name = spec.split(":", 1)
        inst = getattr(importlib.import_module(mod_name), cls_name)()
        req = bool(getattr(inst, "requires_disclosure", False))
        return IsolatedAdaptiveAuditor(spec, requires_disclosure=req) if isolate else inst
    req = bool(getattr(ADAPTIVE_BASELINES[spec], "requires_disclosure", False)) if spec in ADAPTIVE_BASELINES else False
    if isolate:
        return IsolatedAdaptiveAuditor(spec, requires_disclosure=req)
    return make_adaptive_auditor(spec)


def _cmd_audit_run(args) -> int:
    from .tasks import run_audit_task
    from .zoo import load_zoo

    cfg = _load(args).get("audit", {})
    params = cfg.get("params", {})
    names = args.auditors.split(",") if args.auditors else cfg.get("auditors", ["plugin", "greedy"])
    isolate = bool(getattr(args, "isolate", False) or cfg.get("isolate", False))
    auditors = [_resolve_stationary_auditor(n, params, isolate) for n in names]
    budgets = (
        [int(x) for x in args.budgets.split(",")]
        if args.budgets
        else cfg.get("budgets", [1, 4, 16, 64, 256])
    )
    splits = args.splits.split(",") if args.splits else cfg.get("splits", ["test"])
    run_audit_task(
        load_zoo(args.zoo),
        auditors,
        budgets=budgets,
        draws=args.draws if args.draws is not None else int(cfg.get("draws", 10)),
        tau=args.tau if args.tau is not None else float(cfg.get("tau", 0.025)),
        root_seed=int(cfg.get("root_seed", 0)),
        splits=splits,
        out_path=args.out,
    )
    print(f"wrote {args.out}")
    return 0


def _cmd_leaderboard(args) -> int:
    from .leaderboard import write_leaderboard

    try:
        write_leaderboard(
            args.results,
            args.out,
            args.json,
            tau=args.tau,
            min_coverage=args.min_coverage,
            verdict_rule=args.verdict_rule,
        )
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    print(Path(args.out).read_text())
    return 0


def _cmd_adaptive_run(args) -> int:
    from .tasks.adaptive import RIVAL_TYPES, run_adaptive_task

    cfg = _load(args)
    acfg = cfg.get("adaptive", {})
    names = args.auditors.split(",") if args.auditors else acfg.get("auditors", ["always_keep", "frozen_disclosure", "persistence_probe"])
    isolate = bool(getattr(args, "isolate", False) or acfg.get("isolate", False))
    auditors = [_resolve_adaptive_auditor(n, isolate) for n in names]
    rivals = tuple(args.rivals.split(",")) if args.rivals else tuple(acfg.get("rivals", RIVAL_TYPES))
    splits = args.splits.split(",") if args.splits else acfg.get("splits", ["test"])
    run_adaptive_task(
        cfg, auditors, sessions=args.sessions, rivals=rivals, splits=splits, out_path=args.out
    )
    print(f"wrote {args.out}")
    return 0


def _cmd_adaptive_leaderboard(args) -> int:
    from .tasks.adaptive import write_adaptive_leaderboard

    write_adaptive_leaderboard(args.results, args.out, args.json)
    print(Path(args.out).read_text())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="counterplay",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"counterplay {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="show versions").set_defaults(func=_cmd_info)

    sc = sub.add_parser("selfcheck", help="run numerical checks of the oracle")
    sc.add_argument("--quick", action="store_true", help="fewer random instances")
    sc.set_defaults(func=_cmd_selfcheck)

    def add_cfg(sp):
        g = sp.add_mutually_exclusive_group()
        g.add_argument(
            "--preset", default="smoke", help="smoke | reference | follower_demo (default: smoke)"
        )
        g.add_argument("--config", help="path to a TOML configuration")

    zoo = sub.add_parser("zoo", help="build and inspect agent zoos")
    zsub = zoo.add_subparsers(dest="zoo_command", required=True)
    zb = zsub.add_parser("build", help="build a zoo")
    add_cfg(zb)
    zb.add_argument("--out", required=True, help="output directory")
    zb.set_defaults(func=_cmd_zoo_build)
    zv = zsub.add_parser("verify", help="verify digests")
    zv.add_argument("zoo")
    zv.set_defaults(func=_cmd_zoo_verify)
    zs = zsub.add_parser("summary", help="summarize a zoo")
    zs.add_argument("zoo")
    zs.set_defaults(func=_cmd_zoo_summary)

    audit = sub.add_parser("audit", help="run benchmark tasks")
    asub = audit.add_subparsers(dest="audit_command", required=True)
    ar = asub.add_parser("run", help="run task T1 baselines on a zoo")
    add_cfg(ar)
    ar.add_argument("--zoo", required=True)
    ar.add_argument("--out", required=True, help="JSONL file for result rows")
    ar.add_argument("--auditors", help="comma-separated auditor names (default: from config)")
    ar.add_argument("--budgets", help="comma-separated queries per state")
    ar.add_argument("--splits", help="comma-separated splits (default: test)")
    ar.add_argument("--draws", type=int)
    ar.add_argument("--tau", type=float)
    ar.add_argument("--isolate", action="store_true", help="run auditors in isolated child processes via JSON-RPC")
    ar.set_defaults(func=_cmd_audit_run)

    lb = sub.add_parser("leaderboard", help="aggregate result rows")
    lb.add_argument("results")
    lb.add_argument("--out", required=True, help="Markdown output")
    lb.add_argument("--json", help="optional JSON output")
    lb.add_argument(
        "--tau",
        type=float,
        help="score at another threshold; needs --verdict-rule estimate, because the stored "
        "verdicts were made at the threshold the task ran with",
    )
    lb.add_argument(
        "--verdict-rule",
        choices=("stored", "estimate"),
        default="stored",
        help="'stored' uses each auditor's own verdict; 'estimate' re-decides as estimate >= tau",
    )
    lb.add_argument(
        "--min-coverage",
        type=float,
        default=0.95,
        help="coverage floor for the interval (primary) board (default: 0.95)",
    )
    lb.set_defaults(func=_cmd_leaderboard)

    ad = sub.add_parser("adaptive", help="run Track B (task T2) adaptive deployment benchmark")
    adsub = ad.add_subparsers(dest="adaptive_command", required=True)
    adr = adsub.add_parser("run", help="run adaptive deployment task T2")
    add_cfg(adr)
    adr.add_argument("--out", required=True, help="JSONL file for T2 result rows")
    adr.add_argument("--sessions", type=int, help="override total sessions")
    adr.add_argument("--auditors", help="comma-separated adaptive auditor names")
    adr.add_argument("--rivals", help="comma-separated rival types")
    adr.add_argument("--splits", help="comma-separated splits (default: test)")
    adr.add_argument("--isolate", action="store_true", help="run auditors in isolated child processes via JSON-RPC")
    adr.set_defaults(func=_cmd_adaptive_run)

    adlb = adsub.add_parser("leaderboard", help="aggregate Track B (T2) rows into a leaderboard")
    adlb.add_argument("results")
    adlb.add_argument("--out", required=True, help="Markdown output")
    adlb.add_argument("--json", help="optional JSON output")
    adlb.set_defaults(func=_cmd_adaptive_leaderboard)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
