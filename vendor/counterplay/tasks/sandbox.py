"""Process-isolated RPC wrappers for Track A (T1) and Track B (T2) auditors (Fix 8).

Runs untrusted or external benchmark entrants in a separate child Python process
communicating strictly via JSON-over-stdio RPC, ensuring the true rival policy
and hidden learner state never enter the auditor's address space.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

from ..games import make_game
from .adaptive import AdaptiveContext, AdaptiveOutput
from .audit import AuditContext, AuditOutput

__all__ = ["IsolatedStationaryAuditor", "IsolatedAdaptiveAuditor"]


class _RemoteQueryOracle:
    def __init__(self, n_states: int, n_actions: int, budget: int):
        self.n_states = n_states
        self.n_actions = n_actions
        self.budget = budget
        self.used = 0

    def query(self, state: int, n: int = 1) -> np.ndarray:
        sys.stdout.write(json.dumps({"op": "query", "state": int(state), "n": int(n)}) + "\n")
        sys.stdout.flush()
        resp = json.loads(sys.stdin.readline())
        if "error" in resp:
            raise RuntimeError(resp["error"])
        self.used = int(resp["used"])
        return np.asarray(resp["counts"], dtype=np.int64)

    def sample_uniform(self, q_per_state: int) -> np.ndarray:
        sys.stdout.write(json.dumps({"op": "sample_uniform", "q": int(q_per_state)}) + "\n")
        sys.stdout.flush()
        resp = json.loads(sys.stdin.readline())
        if "error" in resp:
            raise RuntimeError(resp["error"])
        self.used = int(resp["used"])
        return np.asarray(resp["counts"], dtype=np.int64)


class _RemoteAdaptiveOracle:
    def __init__(self, budget: int, state: int):
        self.budget = budget
        self.used = 0
        self._state = state

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    @property
    def state(self) -> int:
        return self._state

    def run_policy(self, policy: np.ndarray, periods: int) -> list[tuple[int, int, int, float]]:
        sys.stdout.write(
            json.dumps({"op": "run_policy", "policy": np.asarray(policy, dtype=np.int64).tolist(), "periods": int(periods)}) + "\n"
        )
        sys.stdout.flush()
        resp = json.loads(sys.stdin.readline())
        if "error" in resp:
            raise RuntimeError(resp["error"])
        self.used = int(resp["used"])
        self._state = int(resp["state"])
        return [(int(a), int(b), int(c), float(d)) for a, b, c, d in resp["trace"]]


def _load_target(spec: str, track: str):
    if ":" in spec:
        mod_name, cls_name = spec.split(":", 1)
        cls = getattr(importlib.import_module(mod_name), cls_name)
        return cls()
    if track == "T1":
        from ..baselines import make_auditor

        return make_auditor(spec)
    from ..baselines.adaptive import make_adaptive_auditor

    return make_adaptive_auditor(spec)


@dataclass
class IsolatedStationaryAuditor:
    """Runs a Track A (T1) auditor inside an isolated child process."""

    spec: str
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            self.name = self.spec.split(":")[-1]

    def audit(self, ctx: AuditContext) -> AuditOutput:
        proc = subprocess.Popen(
            [sys.executable, "-m", "counterplay.tasks.sandbox", "T1", self.spec],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None
        init_payload = {
            "game_name": ctx.game.name,
            "game_spec": ctx.game.spec,
            "focal": int(ctx.focal),
            "audited_policy": ctx.audited_policy.tolist(),
            "tau": float(ctx.tau),
            "q_per_state": int(ctx.q_per_state),
            "alpha": float(ctx.alpha),
            "n_states": int(ctx.oracle.n_states),
            "n_actions": int(ctx.oracle.n_actions),
            "budget": int(ctx.oracle.budget or (ctx.q_per_state * ctx.game.n_states)),
            "rng_seed": int(ctx.rng.integers(0, 2**31 - 1)),
        }
        try:
            proc.stdin.write(json.dumps(init_payload) + "\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                if not line:
                    err = proc.stderr.read() if proc.stderr else ""
                    raise RuntimeError(f"sandbox child exited unexpectedly: {err}")
                msg = json.loads(line)
                op = msg.get("op")
                if op == "done":
                    return AuditOutput(
                        estimate=float(msg["estimate"]),
                        lower=float(msg["lower"]) if msg["lower"] is not None else float("nan"),
                        upper=float(msg["upper"]) if msg["upper"] is not None else float("nan"),
                        verdict=msg["verdict"],
                        extra=msg.get("extra", {}),
                    )
                try:
                    if op == "query":
                        cnt = ctx.oracle.query(int(msg["state"]), int(msg["n"]))
                    elif op == "sample_uniform":
                        cnt = ctx.oracle.sample_uniform(int(msg["q"]))
                    else:
                        raise ValueError(f"unknown op {op!r}")
                    proc.stdin.write(json.dumps({"counts": cnt.tolist(), "used": int(ctx.oracle.used)}) + "\n")
                    proc.stdin.flush()
                except Exception as exc:  # noqa: BLE001
                    proc.stdin.write(json.dumps({"error": str(exc)}) + "\n")
                    proc.stdin.flush()
        finally:
            proc.kill()
            proc.wait()


@dataclass
class IsolatedAdaptiveAuditor:
    """Runs a Track B (T2) auditor inside an isolated child process."""

    spec: str
    requires_disclosure: bool = True
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            self.name = self.spec.split(":")[-1]

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        proc = subprocess.Popen(
            [sys.executable, "-m", "counterplay.tasks.sandbox", "T2", self.spec],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None
        init_payload = {
            "game_name": ctx.game.name,
            "game_spec": ctx.game.spec,
            "focal": int(ctx.focal),
            "incumbent": ctx.incumbent.tolist(),
            "candidates": [c.tolist() for c in ctx.candidates],
            "candidate_names": list(ctx.candidate_names),
            "initial_state": int(ctx.initial_state),
            "probe_budget": int(ctx.probe_budget),
            "horizon": int(ctx.horizon),
            "tau": float(ctx.tau),
            "disclosed_rival_greedy": None if ctx.disclosed_rival_greedy is None else ctx.disclosed_rival_greedy.tolist(),
            "rng_seed": int(ctx.rng.integers(0, 2**31 - 1)),
        }
        try:
            proc.stdin.write(json.dumps(init_payload) + "\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                if not line:
                    err = proc.stderr.read() if proc.stderr else ""
                    raise RuntimeError(f"sandbox child exited unexpectedly: {err}")
                msg = json.loads(line)
                op = msg.get("op")
                if op == "done":
                    return AdaptiveOutput(
                        action=str(msg["action"]),
                        candidate_idx=int(msg["candidate_idx"]),
                        estimate=float(msg["estimate"]),
                        abstain=bool(msg["abstain"]),
                        extra=msg.get("extra", {}),
                    )
                try:
                    if op == "run_policy":
                        tr = ctx.oracle.run_policy(np.asarray(msg["policy"], dtype=np.int64), int(msg["periods"]))
                        proc.stdin.write(
                            json.dumps({"trace": tr, "used": int(ctx.oracle.used), "state": int(ctx.oracle.state)}) + "\n"
                        )
                        proc.stdin.flush()
                    else:
                        raise ValueError(f"unknown op {op!r}")
                except Exception as exc:  # noqa: BLE001
                    proc.stdin.write(json.dumps({"error": str(exc)}) + "\n")
                    proc.stdin.flush()
        finally:
            proc.kill()
            proc.wait()


def _child_main() -> int:
    track, spec = sys.argv[1], sys.argv[2]
    aud = _load_target(spec, track)
    cfg = json.loads(sys.stdin.readline())
    gspec = dict(cfg["game_spec"])
    mask_opp = bool(gspec.pop("rival_payoffs_masked", False))
    game = make_game({"name": cfg["game_name"], **gspec})
    if mask_opp:
        from .adaptive import _mask_rival_game

        game = _mask_rival_game(game)
    rng = np.random.default_rng(int(cfg["rng_seed"]))
    if track == "T1":
        oracle = _RemoteQueryOracle(int(cfg["n_states"]), int(cfg["n_actions"]), int(cfg["budget"]))
        ctx = AuditContext(
            game=game,
            focal=int(cfg["focal"]),
            audited_policy=np.asarray(cfg["audited_policy"], dtype=np.int64),
            tau=float(cfg["tau"]),
            q_per_state=int(cfg["q_per_state"]),
            oracle=oracle,  # type: ignore[arg-type]
            rng=rng,
            alpha=float(cfg["alpha"]),
        )
        out = aud.audit(ctx)
        payload = {
            "op": "done",
            "estimate": float(out.estimate),
            "lower": None if not np.isfinite(out.lower) else float(out.lower),
            "upper": None if not np.isfinite(out.upper) else float(out.upper),
            "verdict": out.verdict,
            "extra": {k: (bool(v) if isinstance(v, np.bool_) else v) for k, v in out.extra.items()},
        }
    else:
        oracle_b = _RemoteAdaptiveOracle(int(cfg["probe_budget"]), int(cfg["initial_state"]))
        g2 = None if cfg["disclosed_rival_greedy"] is None else np.asarray(cfg["disclosed_rival_greedy"], dtype=np.int64)
        ctx_b = AdaptiveContext(
            game=game,
            focal=int(cfg["focal"]),
            incumbent=np.asarray(cfg["incumbent"], dtype=np.int64),
            candidates=tuple(np.asarray(c, dtype=np.int64) for c in cfg["candidates"]),
            candidate_names=tuple(cfg["candidate_names"]),
            initial_state=int(cfg["initial_state"]),
            probe_budget=int(cfg["probe_budget"]),
            horizon=int(cfg["horizon"]),
            tau=float(cfg["tau"]),
            oracle=oracle_b,  # type: ignore[arg-type]
            rng=rng,
            disclosed_rival_greedy=g2,
        )
        dec = aud.decide(ctx_b)
        payload = {
            "op": "done",
            "action": dec.action,
            "candidate_idx": int(dec.candidate_idx),
            "estimate": float(dec.estimate),
            "abstain": bool(dec.abstain),
            "extra": {k: (bool(v) if isinstance(v, np.bool_) else v) for k, v in dec.extra.items()},
        }
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(_child_main())
