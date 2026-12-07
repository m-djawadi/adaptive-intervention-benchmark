"""The paper's follower audit (``exp_follower_audit.py``, Table 2), rebuilt exactly.

:func:`follower_session` trains the paper's session for a seed, forms the audit's
deviation h₁ (firm 1's exact best response to firm 2's frozen greedy policy), predicts
its long-run gain under the frozen and follower response models, and lets firm 2 keep
learning under each requested rule (an "arm") in a deviation leg and a control leg,
with the paper's seeds. Rows carry the columns Table 2 is computed from.
"""

from __future__ import annotations

import numpy as np

from ..games.base import RepeatedGame
from ..oracle.core import exact_audit
from ._kernels import get_paper_kernel
from .core import br_stochastic, cycle_gain, greedy, onehot, payoff_arrays, train_session
from .market import PAPER_DEFAULTS

__all__ = ["ARMS", "TABLE2_ARMS", "follower_session", "table2_row"]

# name: (start, explore, step, eps0, pw), in the paper's order (the order sets the seeds).
ARMS = {
    "warm-exp-0": ("warm", 0, 0, 0.0, 0.0),
    "warm-exp-0.01": ("warm", 0, 0, 0.01, 0.0),
    "warm-exp-0.1": ("warm", 0, 0, 0.1, 0.0),
    "warm-exp-rm": ("warm", 0, 1, 0.1, 0.0),
    "warm-glie": ("warm", 2, 0, 1.0, 0.25),
    "warm-glie-rm": ("warm", 2, 1, 1.0, 0.25),
    "fresh-exp": ("fresh", 0, 0, 1.0, 0.0),
    "fresh-glie-rm": ("fresh", 2, 1, 1.0, 0.25),
    "warm-slow-0.1": ("warm", 1, 0, 0.1, 0.0),
    "warm-glie-rm-0.5": ("warm", 2, 1, 1.0, 0.5),
}
# Table 2's rows at 15 and 25 prices, in the paper's wording.
TABLE2_ARMS = {
    "warm-exp-0": "continues, ε0 = 0",
    "warm-exp-0.01": "continues, ε0 = 0.01",
    "warm-exp-0.1": "continues, ε0 = 0.1",
    "warm-glie-rm": "continues, never-ending",
    "fresh-exp": "restarts, ε0 = 1",
    "fresh-glie-rm": "restarts, never-ending",
}


def _rival_at_br(game: RepeatedGame, q_final: np.ndarray, h: np.ndarray, s_final: int) -> bool:
    """``rival_diagnostics(...)["br"]``: firm 2's greedy policy is optimal on its realized cycle."""
    g = greedy(q_final)
    _, _, cyc = cycle_gain(game, h, g, s_final)
    eta = exact_audit(game, 1, g, h).eta
    return bool(eta[cyc].max() <= 1e-6)


def follower_session(
    game: RepeatedGame,
    seed: int,
    arms=tuple(TABLE2_ARMS),
    *,
    T: int = 2_000_000,
    tail: int | None = None,
    max_periods: int = 50_000_000,
    use_numba: bool | None = None,
) -> list[dict]:
    """One session of the paper's follower audit; one row per arm."""
    tail = T // 10 if tail is None else int(tail)
    PI1, PI2, m = payoff_arrays(game)
    sess = train_session(game, seed, max_periods=max_periods, use_numba=use_numba)
    Q2_warm = sess.q[1]
    Q2_fresh = sess.q_initial[1]
    g1, g2 = sess.greedy
    s = sess.state
    d = game.discount
    h1, _, _, _ = br_stochastic(PI1, onehot(g2, m), d, m, True)
    legs = {}
    for name, h in (("dev", h1), ("ctl", g1)):
        b, _, _, _ = br_stochastic(PI2, onehot(h, m), d, m, False)
        legs[name] = dict(
            h=h,
            frozen=cycle_gain(game, h, g2, s)[0],
            follower=cycle_gain(game, h, b, s)[0],
        )
    base = dict(
        seed=int(seed),
        converged=float(sess.converged),
        train_periods=int(sess.periods),
        frozen_pred=legs["dev"]["frozen"] - legs["ctl"]["frozen"],
        follower_pred=legs["dev"]["follower"] - legs["ctl"]["follower"],
    )
    kernel = get_paper_kernel("live_rival", use_numba=use_numba)
    order = list(ARMS)
    alpha, beta = PAPER_DEFAULTS["alpha"], PAPER_DEFAULTS["beta"]
    bench = game.benchmarks
    rows = []
    for arm in arms:
        start, explore, step, eps0, pw = ARMS[arm]
        r = dict(base, arm=arm)
        for k, leg in enumerate(("dev", "ctl")):
            h = legs[leg]["h"]
            Q = (Q2_warm if start == "warm" else Q2_fresh).copy()
            u1, _u2, sf, _n_exp, _last, _n_tail = kernel(
                int(seed) * 100_003 + 10 * order.index(arm) + k, Q, np.ascontiguousarray(h, dtype=np.int64),
                alpha, d, float(eps0), beta, int(explore), int(step), float(pw), PI1, PI2, m, int(s), int(T), int(tail),
            )  # fmt: skip
            r[f"tail_{leg}"] = float(
                (u1 - bench.nash_profit[0]) / (bench.collusive_profit[0] - bench.nash_profit[0])
            )
            if leg == "dev":
                r["rival_br_dev"] = float(_rival_at_br(game, Q, h, int(sf)))
        r["realized"] = r["tail_dev"] - r["tail_ctl"]
        rows.append(r)
    return rows


def table2_row(rows: list[dict]) -> dict:
    """Table 2's statistics over converged sessions of one arm."""
    rows = [r for r in rows if r["converged"] == 1]
    if not rows:
        raise ValueError("no converged sessions")
    fz = np.array([r["frozen_pred"] for r in rows])
    fo = np.array([r["follower_pred"] for r in rows])
    li = np.array([r["realized"] for r in rows])
    return dict(
        n=len(rows),
        rival_at_best_response=float(np.mean([r["rival_br_dev"] for r in rows])),
        live_gain=float(li.mean()),
        mae_follower=float(np.abs(li - fo).mean()),
        mae_frozen=float(np.abs(li - fz).mean()),
        sign_right_follower=float(np.mean(np.sign(fo) == np.sign(li))),
        sign_right_frozen=float(np.mean(np.sign(fz) == np.sign(li))),
        mean_pred_frozen=float(fz.mean()),
        mean_pred_follower=float(fo.mean()),
    )
