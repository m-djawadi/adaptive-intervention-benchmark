"""Task T1: estimate an audited policy's exploitability from black-box queries.

The auditor knows the game and the audited policy. It learns the rival's
executed policy only through a :class:`QueryOracle` that returns sampled
actions in states it chooses, under a budget. It outputs a point estimate, an
optional interval, and a verdict at the threshold τ. Ground truth is the exact
state-averaged gain against the executed policy (``eta_exec``).
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from ..games.base import RepeatedGame
from ..seeding import derive_seed
from ..utils import to_jsonable
from ..zoo.storage import Zoo

__all__ = [
    "BudgetExceeded",
    "QueryOracle",
    "AuditContext",
    "AuditOutput",
    "Auditor",
    "run_audit_task",
]


class BudgetExceeded(RuntimeError):
    """Raised when an auditor asks for more queries than its budget."""


def sample_counts(rng: np.random.Generator, p: np.ndarray, n: int) -> np.ndarray:
    """``n`` draws from each row of ``p`` (or from ``p`` itself if 1-D), as action counts.

    Draws by inverse CDF on uniforms: action ``j`` is drawn when a uniform falls in
    ``[P_{j-1}, P_j)``, with ``P`` the row's running sum. ``Generator.multinomial`` is not
    used on purpose. Its chain of binomials switches algorithm when a conditional
    probability crosses 1/2, which happens whenever two trailing probabilities are equal
    (the ε/m or γ/m floors of most rivals). There a one-ulp change in ``p`` (a zoo rebuilt
    on another CPU or BLAS) changed the counts in about one audit in five. Here a one-ulp
    change matters only if a uniform lands within an ulp of a boundary.
    """
    p = np.asarray(p, dtype=float)
    single = p.ndim == 1
    P = np.atleast_2d(p)
    S, m = P.shape
    n = int(n)
    if n < 0:
        raise ValueError("n must be non-negative")
    counts = np.zeros((S, m), dtype=np.int64)
    if n > 0:
        cuts = np.cumsum(P, axis=1)[:, :-1]
        u = rng.random((S, n))
        step = max(1, 4_000_000 // max(1, n * max(1, m - 1)))
        for a in range(0, S, step):
            b = min(S, a + step)
            idx = (u[a:b, :, None] >= cuts[a:b, None, :]).sum(axis=2)
            flat = (idx + m * np.arange(b - a)[:, None]).ravel()
            counts[a:b] = np.bincount(flat, minlength=(b - a) * m).reshape(b - a, m)
    return counts[0] if single else counts


class QueryOracle:
    """Black-box sampler of the rival's executed policy, with a query budget."""

    def __init__(
        self, rival_policy: np.ndarray, rng: np.random.Generator, budget: int | None = None
    ):
        self._p = np.asarray(rival_policy, dtype=float)
        self._rng = rng
        self.budget = budget
        self.used = 0

    @property
    def n_states(self) -> int:
        return self._p.shape[0]

    @property
    def n_actions(self) -> int:
        return self._p.shape[1]

    def _charge(self, n: int) -> None:
        if n < 0:
            raise ValueError("number of queries must be non-negative")
        if self.budget is not None and self.used + n > self.budget:
            raise BudgetExceeded(f"budget {self.budget} exceeded (used {self.used}, asked {n})")
        self.used += n

    def query(self, state: int, n: int = 1) -> np.ndarray:
        """Counts of ``n`` sampled rival actions in ``state``."""
        self._charge(n)
        return sample_counts(self._rng, self._p[int(state)], n)

    def sample_uniform(self, q_per_state: int) -> np.ndarray:
        """``q_per_state`` draws in every state (the paper's uniform allocation)."""
        self._charge(q_per_state * self.n_states)
        return sample_counts(self._rng, self._p, q_per_state)


@dataclass
class AuditContext:
    game: RepeatedGame
    focal: int
    audited_policy: np.ndarray
    tau: float
    q_per_state: int
    oracle: QueryOracle
    rng: np.random.Generator
    alpha: float = 0.05


@dataclass
class AuditOutput:
    estimate: float
    lower: float = float("nan")
    upper: float = float("nan")
    verdict: bool | None = None
    extra: dict = field(default_factory=dict)


@runtime_checkable
class Auditor(Protocol):
    name: str

    def audit(self, ctx: AuditContext) -> AuditOutput: ...


def run_audit_task(
    zoo: Zoo,
    auditors: Sequence[Auditor],
    *,
    budgets: Iterable[int] = (1, 4, 16, 64, 256),
    draws: int = 10,
    tau: float = 0.025,
    root_seed: int = 0,
    splits: Iterable[str] | None = ("test",),
    families: Iterable[str] | None = None,
    out_path: Path | str | None = None,
    log=print,
) -> list[dict]:
    """Run every auditor on every selected rival, budget and query draw.

    Auditors at the same (rival, budget, draw) receive identically seeded
    oracles, so comparisons between auditors are paired. Rows are appended to
    ``out_path`` as JSON lines when it is given.
    """
    game = zoo.game
    budgets = [int(b) for b in budgets]
    entries = zoo.select(splits=splits, families=families)
    rows: list[dict] = []
    fh = None
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(out_path, "w")
    t0 = time.time()
    try:
        for i, entry in enumerate(entries):
            arrays = zoo.arrays(entry.id)
            audited, rival = arrays["audited"], arrays["rival"]
            truth = entry.labels["eta_exec"]
            session = entry.meta.get("session") if entry.meta else None
            root = f"s{int(session):03d}" if session is not None else entry.id.split("_")[0]
            for q in budgets:
                for d in range(draws):
                    for aud in auditors:
                        ss = derive_seed(root_seed, zoo.name, entry.id, q, d)
                        oracle_ss, aud_ss = ss.spawn(2)
                        oracle = QueryOracle(
                            rival, np.random.default_rng(oracle_ss), budget=q * game.n_states
                        )
                        ctx = AuditContext(
                            game=game,
                            focal=0,
                            audited_policy=audited,
                            tau=tau,
                            q_per_state=q,
                            oracle=oracle,
                            rng=np.random.default_rng(aud_ss),
                        )
                        t_a = time.time()
                        out = aud.audit(ctx)
                        verdict = (
                            out.verdict if out.verdict is not None else bool(out.estimate >= tau)
                        )
                        row = {
                            "task": "T1",
                            "zoo": zoo.name,
                            "rival": entry.id,
                            "family": entry.family,
                            "root": root,
                            "split": entry.split,
                            "auditor": aud.name,
                            "q_per_state": q,
                            "draw": d,
                            "queries_used": oracle.used,
                            "tau": tau,
                            "truth": truth,
                            "truth_greedy": entry.labels["eta_greedy_first"],
                            "estimate": float(out.estimate),
                            "lower": float(out.lower),
                            "upper": float(out.upper),
                            "verdict": bool(verdict),
                            "runtime_s": time.time() - t_a,
                            **{f"extra_{k}": v for k, v in out.extra.items()},
                        }
                        rows.append(row)
                        if fh is not None:
                            fh.write(json.dumps(to_jsonable(row)) + "\n")
            log(f"[audit] {i + 1}/{len(entries)} rivals done ({time.time() - t0:.0f}s)")
    finally:
        if fh is not None:
            fh.close()
    return rows
