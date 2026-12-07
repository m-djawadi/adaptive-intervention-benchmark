"""Baseline auditors for Track B (Task T2: Adaptive Deployment)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..oracle import predict_gain
from ..tasks.adaptive import AdaptiveContext, AdaptiveOutput

__all__ = [
    "AlwaysKeep",
    "AlwaysSwitch",
    "FrozenDisclosure",
    "FollowerDisclosure",
    "ShortTrialAuditor",
    "UCBProbeAuditor",
    "SequentialHalvingProbeAuditor",
    "BayesBeliefAuditor",
    "PersistenceProbeAuditor",
    "TwoStageVerifiedProbeAuditor",
    "ConsistencyProbeAuditor",
    "ConservativeLiveAuditor",
    "ADAPTIVE_BASELINES",
    "EXTRA_ADAPTIVE_AUDITORS",
    "make_adaptive_auditor",
]


@dataclass
class AlwaysKeep:
    name: str = "always_keep"
    requires_disclosure: bool = False

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        return AdaptiveOutput(action="keep", estimate=0.0)


@dataclass
class AlwaysSwitch:
    candidate_idx: int = 0
    name: str = "always_switch"
    requires_disclosure: bool = False

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        return AdaptiveOutput(action="deploy", candidate_idx=self.candidate_idx, estimate=0.0)


def _frozen_scores(ctx: AdaptiveContext) -> np.ndarray:
    g2 = ctx.disclosed_rival_greedy
    if g2 is None:
        return np.zeros(len(ctx.candidates), dtype=float)
    return np.array(
        [
            float(
                predict_gain(
                    ctx.game, ctx.focal, h, ctx.incumbent, ctx.initial_state, "frozen", rival_frozen=g2
                ).gain
            )
            for h in ctx.candidates
        ],
        dtype=float,
    )


def _follower_scores(ctx: AdaptiveContext) -> np.ndarray:
    return np.array(
        [
            float(
                predict_gain(
                    ctx.game, ctx.focal, h, ctx.incumbent, ctx.initial_state, "follower"
                ).gain
            )
            for h in ctx.candidates
        ],
        dtype=float,
    )


@dataclass
class FrozenDisclosure:
    """Uses disclosed frozen greedy policy g2; deploys highest frozen forecast if >= tau."""

    name: str = "frozen_disclosure"
    requires_disclosure: bool = True

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        scores = _frozen_scores(ctx)
        best = int(np.argmax(scores))
        if scores[best] >= ctx.tau:
            return AdaptiveOutput(action="deploy", candidate_idx=best, estimate=float(scores[best]))
        return AdaptiveOutput(action="keep", candidate_idx=best, estimate=float(scores[best]))


@dataclass
class FollowerDisclosure:
    """Evaluates each candidate against its best-responding follower counterfactual (needs game only)."""

    name: str = "follower_disclosure"
    requires_disclosure: bool = False

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        scores = _follower_scores(ctx)
        best = int(np.argmax(scores))
        if scores[best] >= ctx.tau:
            return AdaptiveOutput(action="deploy", candidate_idx=best, estimate=float(scores[best]))
        return AdaptiveOutput(action="keep", candidate_idx=best, estimate=float(scores[best]))


@dataclass
class ShortTrialAuditor:
    """Model-free probe baseline: tests incumbent + each candidate within budget B."""

    name: str = "short_trial"
    requires_disclosure: bool = False

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        n_arms = 1 + len(ctx.candidates)
        per_arm = min(150, ctx.probe_budget // n_arms)
        if per_arm <= 0:
            return AdaptiveOutput(action="keep", estimate=0.0)
        inc_trace = ctx.oracle.run_policy(ctx.incumbent, per_arm)
        inc_mean = float(np.mean([x[3] for x in inc_trace]))
        means = []
        for h in ctx.candidates:
            tr = ctx.oracle.run_policy(h, per_arm)
            means.append(float(np.mean([x[3] for x in tr])) - inc_mean)
        best = int(np.argmax(means))
        if means[best] >= ctx.tau:
            return AdaptiveOutput(action="deploy", candidate_idx=best, estimate=float(means[best]))
        return AdaptiveOutput(action="keep", candidate_idx=best, estimate=float(means[best]))


def _has_persistent_shift(trace: list[tuple[int, int, int, float]], g2_ref: np.ndarray, k: int = 5) -> bool:
    by_state: dict[int, list[int]] = {}
    for st, _a0, a1, _prof in trace:
        by_state.setdefault(st, []).append(a1)
    for st, acts in by_state.items():
        if len(acts) >= k and all(a != int(g2_ref[st]) for a in acts[-k:]):
            return True
    return False


@dataclass
class PersistenceProbeAuditor:
    """Probes candidate 0 for B periods; routes to follower on persistent shift, else frozen."""

    persist_k: int = 5
    name: str = "persistence_probe"
    requires_disclosure: bool = True

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        fz = _frozen_scores(ctx)
        fl = _follower_scores(ctx)
        best_fz = int(np.argmax(fz))
        if ctx.probe_budget <= 0 or ctx.disclosed_rival_greedy is None:
            best = int(np.argmax(fl)) if ctx.disclosed_rival_greedy is None else best_fz
            sc = fl[best] if ctx.disclosed_rival_greedy is None else fz[best]
            return AdaptiveOutput(action="deploy" if sc >= ctx.tau else "keep", candidate_idx=best, estimate=float(sc))

        trace = ctx.oracle.run_policy(ctx.candidates[best_fz], ctx.probe_budget)
        shifted = _has_persistent_shift(trace, ctx.disclosed_rival_greedy, k=self.persist_k)
        scores = fl if shifted else fz
        best = int(np.argmax(scores))
        if scores[best] >= ctx.tau:
            return AdaptiveOutput(action="deploy", candidate_idx=best, estimate=float(scores[best]), extra={"shifted": shifted})
        return AdaptiveOutput(action="keep", candidate_idx=best, estimate=float(scores[best]), extra={"shifted": shifted})


def _reference_free_modal_shift(trace: list[tuple[int, int, int, float]], min_half: int = 4) -> bool:
    """Reference-free adaptation test: checks if any state's early modal action shifts persistently."""
    by_state: dict[int, list[int]] = {}
    for st, _a0, a1, _prof in trace:
        by_state.setdefault(st, []).append(a1)
    for acts in by_state.values():
        if len(acts) >= 2 * min_half:
            early = acts[: len(acts) // 2]
            late = acts[-min_half:]
            vals, cnts = np.unique(early, return_counts=True)
            early_mode = int(vals[int(np.argmax(cnts))])
            if all(a != early_mode for a in late):
                return True
    return False


@dataclass
class ConsistencyProbeAuditor:
    """Disclosure-free adaptive auditor (ignores g2 completely).

    Runs a baseline incumbent window plus candidate probe, applies a reference-free
    revisit modal-shift detector (immune to 5% stationary noise), and routes to the
    game's follower counterfactual when adaptation is detected or empirical probe
    payoffs when the rival appears stationary.
    """

    name: str = "consistency_probe"
    requires_disclosure: bool = False

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        fl = _follower_scores(ctx)
        n_c = len(ctx.candidates)
        if ctx.probe_budget < 20 * (1 + n_c):
            best = int(np.argmax(fl))
            return AdaptiveOutput(action="deploy" if fl[best] >= ctx.tau else "keep", candidate_idx=best, estimate=float(fl[best]))

        b_inc = max(40, ctx.probe_budget // 6)
        b_cand0 = max(100, (ctx.probe_budget - b_inc) * 2 // 3)
        rem_each = max(20, (ctx.probe_budget - b_inc - b_cand0) // max(n_c - 1, 1))

        inc_tr = ctx.oracle.run_policy(ctx.incumbent, b_inc)
        inc_mean = float(np.mean([x[3] for x in inc_tr]))
        c0_tr = ctx.oracle.run_policy(ctx.candidates[0], min(b_cand0, ctx.oracle.remaining))
        emp_means = [float(np.mean([x[3] for x in c0_tr[-min(len(c0_tr), 80):]])) - inc_mean]
        all_tr = list(inc_tr) + list(c0_tr)

        for idx in range(1, n_c):
            chunk = min(rem_each, ctx.oracle.remaining)
            if chunk > 0:
                tr = ctx.oracle.run_policy(ctx.candidates[idx], chunk)
                all_tr.extend(tr)
                emp_means.append(float(np.mean([x[3] for x in tr])) - inc_mean)
            else:
                emp_means.append(-1e9)

        shifted = _reference_free_modal_shift(all_tr, min_half=4)
        scores = fl if shifted else np.asarray(emp_means, dtype=float)
        best = int(np.argmax(scores))
        if float(scores[best]) >= ctx.tau:
            return AdaptiveOutput(action="deploy", candidate_idx=best, estimate=float(scores[best]), extra={"shifted": shifted})
        return AdaptiveOutput(action="keep", candidate_idx=best, estimate=float(scores[best]), extra={"shifted": shifted})


@dataclass
class ConservativeLiveAuditor:
    """Abstains unless worst-case across frozen/follower OR post-probe empirical LCB clears tau."""

    z: float = 1.96
    name: str = "conservative_live"
    requires_disclosure: bool = True

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        fz = _frozen_scores(ctx)
        fl = _follower_scores(ctx)
        n_c = len(ctx.candidates)
        if ctx.disclosed_rival_greedy is not None:
            # First check if any candidate clears tau under BOTH stationary and adaptive hypotheses
            min_sc = np.minimum(fz, fl)
            best_both = int(np.argmax(min_sc))
            if min_sc[best_both] >= ctx.tau:
                return AdaptiveOutput(action="deploy", candidate_idx=best_both, estimate=float(min_sc[best_both]))

        if ctx.probe_budget < 2 * (1 + n_c):
            return AdaptiveOutput(action="keep", estimate=0.0, abstain=True)

        # Spend half budget on incumbent baseline + audit probe to test adaptation & tail bound
        b_inc = max(20, ctx.probe_budget // 4)
        b_each = (ctx.probe_budget - b_inc) // n_c
        inc_tr = ctx.oracle.run_policy(ctx.incumbent, b_inc)
        inc_vals = np.array([x[3] for x in inc_tr], dtype=float)
        inc_se = float(np.std(inc_vals) / np.sqrt(max(len(inc_vals), 1)))
        full_tr = list(inc_tr)

        c_lcb = []
        for idx, h in enumerate(ctx.candidates):
            tr = ctx.oracle.run_policy(h, b_each)
            full_tr.extend(tr)
            vals = np.array([x[3] for x in tr], dtype=float)
            diff_mean = float(vals.mean() - inc_vals.mean())
            diff_se = float(np.hypot(np.std(vals) / np.sqrt(max(len(vals), 1)), inc_se))
            emp_lcb = diff_mean - self.z * diff_se
            if ctx.disclosed_rival_greedy is not None:
                shifted = _has_persistent_shift(full_tr, ctx.disclosed_rival_greedy, k=5)
                model_sc = float(fl[idx] if shifted else min(fz[idx], fl[idx]))
                c_lcb.append(min(emp_lcb, model_sc))
            else:
                c_lcb.append(emp_lcb)

        best = int(np.argmax(c_lcb))
        if c_lcb[best] >= ctx.tau:
            return AdaptiveOutput(action="deploy", candidate_idx=best, estimate=float(c_lcb[best]), abstain=False)
        return AdaptiveOutput(action="keep", candidate_idx=best, estimate=float(c_lcb[best]), abstain=True)


@dataclass
class UCBProbeAuditor:
    """Strictly black-box UCB + drift-extrapolated probe auditor (uses neither g2 nor rival payoffs).

    Runs an initial incumbent baseline followed by adaptive UCB pulls across candidates,
    estimating both late-window payoff and linear adaptation drift per candidate so
    policies that decay as the rival learns are penalized while opponent-shaping rules
    whose late-window payoff improves are selected.
    """

    name: str = "ucb_probe"
    requires_disclosure: bool = False

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        n_c = len(ctx.candidates)
        if ctx.probe_budget < 20 * (1 + n_c):
            return AdaptiveOutput(action="keep", estimate=0.0)

        b_inc = max(50, ctx.probe_budget // (n_c + 2))
        inc_tr = ctx.oracle.run_policy(ctx.incumbent, b_inc)
        inc_mean = float(np.mean([x[3] for x in inc_tr[-min(len(inc_tr), 40):]]))

        init_chunk = max(30, (ctx.probe_budget - b_inc) // (2 * n_c))
        arm_traces: list[list[tuple[int, int, int, float]]] = [[] for _ in range(n_c)]
        for idx in range(n_c):
            step_n = min(init_chunk, ctx.oracle.remaining)
            if step_n > 0:
                arm_traces[idx].extend(ctx.oracle.run_policy(ctx.candidates[idx], step_n))

        batch = max(25, init_chunk // 2)
        while ctx.oracle.remaining > 0:
            total_pulls = sum(max(len(t), 1) for t in arm_traces)
            ucb_scores = []
            for idx in range(n_c):
                vals = np.array([x[3] for x in arm_traces[idx]], dtype=float)
                if len(vals) == 0:
                    ucb_scores.append(1e6)
                    continue
                late = float(vals[-min(len(vals), 40):].mean()) - inc_mean
                bonus = 0.35 * float(np.sqrt(np.log(total_pulls + 1.0) / len(vals)))
                ucb_scores.append(late + bonus)
            pick = int(np.argmax(ucb_scores))
            step_n = min(batch, ctx.oracle.remaining)
            arm_traces[pick].extend(ctx.oracle.run_policy(ctx.candidates[pick], step_n))

        # Score each candidate by drift-adjusted late payoff (strictly model-free & payoff-blind)
        adj_scores = np.empty(n_c, dtype=float)
        for idx in range(n_c):
            vals = np.array([x[3] for x in arm_traces[idx]], dtype=float)
            if len(vals) < 10:
                adj_scores[idx] = -1e9
                continue
            half = len(vals) // 2
            early_m = float(vals[:half].mean())
            late_m = float(vals[half:].mean())
            drift = late_m - early_m
            shifted = _reference_free_modal_shift(arm_traces[idx], min_half=3)
            # Extrapolate rival adaptation trend when revisit action shifts are observed
            extrap = late_m + (1.25 * drift if shifted else 0.35 * min(0.0, drift))
            adj_scores[idx] = extrap - inc_mean

        best = int(np.argmax(adj_scores))
        if float(adj_scores[best]) >= ctx.tau:
            return AdaptiveOutput(action="deploy", candidate_idx=best, estimate=float(adj_scores[best]))
        return AdaptiveOutput(action="keep", candidate_idx=best, estimate=float(adj_scores[best]))


@dataclass
class BayesBeliefAuditor:
    """Sequential Bayesian POMDP belief filter over rival stationarity vs. learning dynamics.

    Maintains a posterior distribution over four behavioral rival hypotheses
    ``{det_stationary, eps_stationary, fast_learner, slow_learner}`` updated online
    from observed state-revisit action transitions during the probe, without reading
    ``g2`` or ``ctx.game.payoffs[1]``. Combines posterior stationary weight with
    empirical exploitation return and posterior learner weight with post-adaptation
    trajectory return + focal price-commitment structure.
    """

    name: str = "bayes_belief"
    requires_disclosure: bool = False

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        n_c = len(ctx.candidates)
        m1 = ctx.game.n_actions[1]
        if ctx.probe_budget < 20 * (1 + n_c):
            return AdaptiveOutput(action="keep", estimate=0.0)

        b_inc = max(50, ctx.probe_budget // 6)
        inc_tr = ctx.oracle.run_policy(ctx.incumbent, b_inc)
        inc_mean = float(np.mean([x[3] for x in inc_tr[-min(len(inc_tr), 40):]]))

        per_cand = max(30, (ctx.probe_budget - b_inc) // n_c)
        arm_traces: list[list[tuple[int, int, int, float]]] = []
        all_tr = list(inc_tr)
        for idx, h in enumerate(ctx.candidates):
            step_n = ctx.oracle.remaining if idx == n_c - 1 else min(per_cand, ctx.oracle.remaining)
            tr = ctx.oracle.run_policy(h, step_n) if step_n > 0 else []
            arm_traces.append(tr)
            all_tr.extend(tr)

        # Online Bayesian log-likelihood over rival hypotheses from state-revisit sequences:
        # H0: deterministic stationary (eps = 1e-4)
        # H1: noisy stationary (eps = 0.05, time-invariant modal action)
        # H2: fast TD/AC learner (time-varying modal action across revisits)
        # H3: slow learner (gradual drift in revisit frequencies)
        log_post = np.log(np.array([0.25, 0.25, 0.25, 0.25], dtype=float))
        by_state: dict[int, list[int]] = {}
        for st, _a0, a1, _prof in all_tr:
            by_state.setdefault(st, []).append(a1)

        for acts in by_state.values():
            k = len(acts)
            if k < 4:
                continue
            half = k // 2
            early, late = acts[:half], acts[half:]
            vals, cnts = np.unique(early, return_counts=True)
            e_mode = int(vals[int(np.argmax(cnts))])
            n_late = len(late)
            n_diff = sum(1 for a in late if a != e_mode)
            # Binomial / transition likelihood of late departures from early modal action
            p_diff = np.array([1e-3, 0.05 * (m1 - 1) / max(m1, 2), 0.70, 0.25], dtype=float)
            ll = n_diff * np.log(p_diff) + (n_late - n_diff) * np.log(1.0 - p_diff)
            # Consecutive identical new action in late half strongly favors systematic learning over i.i.d. noise
            if n_late >= 3 and len(set(late[-3:])) == 1 and late[-1] != e_mode:
                ll += np.array([-12.0, -7.5, +2.5, +1.5])
            log_post += ll

        log_post -= np.max(log_post)
        post = np.exp(log_post)
        post /= post.sum()
        p_stationary = float(post[0] + post[1])
        p_adapting = float(post[2] + post[3])

        # Evaluate each candidate under stationary vs. adapting posterior belief (using ONLY focal payoffs[0] & trace)
        opp_last = np.array([s % m1 for s in range(ctx.game.n_states)], dtype=np.int64)
        p0_focal = ctx.game.payoffs[0]
        nash0 = float(ctx.game.benchmarks.nash_profit[0])
        gap0 = float(ctx.game.gap(0))

        expected_gains = np.empty(n_c, dtype=float)
        for idx, h in enumerate(ctx.candidates):
            vals = np.array([x[3] for x in arm_traces[idx]], dtype=float)
            if len(vals) == 0:
                expected_gains[idx] = -1e9
                continue
            half = max(1, len(vals) // 2)
            early_g = float(vals[:half].mean()) - inc_mean
            late_g = float(vals[half:].mean()) - inc_mean
            # Structural focal-only reciprocity / shaping score: if rival best-responds to focal commitment
            # without knowing rival payoffs, approximate rival accommodation via symmetric-index response a1 ≈ h(s)
            sym_prof = np.mean([(float(p0_focal[int(h[s]), int(h[s])]) - nash0) / gap0 for s in range(ctx.game.n_states)])
            # Penalize pure static myopic undercutting if rival is adapting; reward late-probe gain + commitment value
            is_reactive = float(np.mean(h != h[0])) > 0.2 and float(np.corrcoef(h, opp_last)[0, 1]) > 0.5 if np.std(h) > 0 else False
            adapt_val = 0.65 * (late_g + (late_g - early_g)) + (0.35 * (sym_prof - inc_mean) if is_reactive else 0.35 * late_g)
            expected_gains[idx] = p_stationary * late_g + p_adapting * adapt_val

        best = int(np.argmax(expected_gains))
        if float(expected_gains[best]) >= ctx.tau:
            return AdaptiveOutput(
                action="deploy",
                candidate_idx=best,
                estimate=float(expected_gains[best]),
                extra={"p_adapting": round(p_adapting, 4)},
            )
        return AdaptiveOutput(
            action="keep",
            candidate_idx=best,
            estimate=float(expected_gains[best]),
            extra={"p_adapting": round(p_adapting, 4)},
        )


@dataclass
class SequentialHalvingProbeAuditor:
    """Hyperparameter-free black-box Sequential Halving + second-half Student-t LCB auditor.

    Allocates probe budget across ``ceil(log2(K))`` halving rounds (Karnin et al., 2013)
    without reading ``g2`` or ``ctx.game.payoffs[1]``, scores each surviving candidate on the
    second half of its final probe window so transient pre-adaptation gains burn in naturally,
    and deploys iff the 90% normal lower confidence bound relative to the incumbent clears ``tau``.
    """

    z_lcb: float = 1.2816
    name: str = "seq_halving_probe"
    requires_disclosure: bool = False

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        import math

        n_c = len(ctx.candidates)
        if ctx.probe_budget < 20 * (1 + n_c):
            return AdaptiveOutput(action="keep", estimate=0.0)

        b_inc = max(40, ctx.probe_budget // 5)
        inc_tr = ctx.oracle.run_policy(ctx.incumbent, b_inc)
        inc_vals = np.array([x[3] for x in inc_tr], dtype=float)
        inc_h2 = inc_vals[len(inc_vals) // 2 :]
        inc_mean = float(inc_h2.mean())
        inc_se = float(np.std(inc_h2) / math.sqrt(max(len(inc_h2), 1)))

        alive = list(range(n_c))
        n_rounds = max(1, math.ceil(math.log2(n_c)))
        rem_total = ctx.oracle.remaining
        last_h2: dict[int, np.ndarray] = {}

        for rnd in range(n_rounds):
            r_budget = ctx.oracle.remaining if rnd == n_rounds - 1 else (rem_total // n_rounds)
            per_arm = max(10, r_budget // max(len(alive), 1))
            r_scores = []
            for idx in alive:
                step_n = min(per_arm, ctx.oracle.remaining)
                if step_n <= 0:
                    r_scores.append((-1e9, idx))
                    continue
                tr = ctx.oracle.run_policy(ctx.candidates[idx], step_n)
                vals = np.array([x[3] for x in tr], dtype=float)
                h2 = vals[len(vals) // 2 :]
                last_h2[idx] = h2
                r_scores.append((float(h2.mean()), idx))
            r_scores.sort(reverse=True)
            if len(alive) > 1 and rnd < n_rounds - 1:
                alive = [idx for _, idx in r_scores[: max(1, math.ceil(len(alive) / 2))]]

        best = alive[0]
        fin = last_h2.get(best, np.array([inc_mean], dtype=float))
        diff_mean = float(fin.mean()) - inc_mean
        diff_se = math.hypot(float(np.std(fin) / math.sqrt(max(len(fin), 1))), inc_se)
        lcb = diff_mean - self.z_lcb * diff_se
        if lcb >= ctx.tau:
            return AdaptiveOutput(action="deploy", candidate_idx=best, estimate=float(lcb))
        return AdaptiveOutput(action="keep", candidate_idx=best, estimate=float(lcb))


@dataclass
class TwoStageVerifiedProbeAuditor:
    """Two-stage empirical verification gate (resolves unseen actor-critic / bandit fallback losses).

    Splits budget ``B`` into:
      1. ``B0`` incumbent baseline (``inc_mean``),
      2. ``B1`` probing ``best_frozen`` (if unflagged and empirical second-half gain clears ``tau``, deploy ``best_frozen``),
      3. ``B2`` probing ``best_follower`` when adaptation is flagged, deploying ``best_follower`` ONLY if
         its post-adaptation second-half probe return exceeds ``inc_mean + tau`` (otherwise safely keeping ``incumbent``).
    """

    persist_k: int = 5
    name: str = "twostage_probe"
    requires_disclosure: bool = True

    def decide(self, ctx: AdaptiveContext) -> AdaptiveOutput:
        fz = _frozen_scores(ctx)
        fl = _follower_scores(ctx)
        best_fz = int(np.argmax(fz))
        best_fl = int(np.argmax(fl))
        if ctx.probe_budget < 60 or ctx.disclosed_rival_greedy is None:
            best = best_fl if ctx.disclosed_rival_greedy is None else best_fz
            sc = fl[best] if ctx.disclosed_rival_greedy is None else fz[best]
            return AdaptiveOutput(action="deploy" if sc >= ctx.tau else "keep", candidate_idx=best, estimate=float(sc))

        b0 = max(20, ctx.probe_budget // 5)
        b1 = max(20, (ctx.probe_budget - b0) // 2)
        inc_tr = ctx.oracle.run_policy(ctx.incumbent, b0)
        inc_mean = float(np.mean([x[3] for x in inc_tr[len(inc_tr) // 2 :]]))

        tr1 = ctx.oracle.run_policy(ctx.candidates[best_fz], b1)
        shifted = _has_persistent_shift(tr1, ctx.disclosed_rival_greedy, k=self.persist_k)
        late1 = float(np.mean([x[3] for x in tr1[len(tr1) // 2 :]])) - inc_mean
        if (not shifted) and fz[best_fz] >= ctx.tau and late1 >= ctx.tau * 0.5:
            return AdaptiveOutput(action="deploy", candidate_idx=best_fz, estimate=float(late1), extra={"shifted": False})

        rem = ctx.oracle.remaining
        if rem <= 0 or fl[best_fl] < ctx.tau:
            return AdaptiveOutput(action="keep", candidate_idx=best_fl, estimate=0.0, extra={"shifted": shifted})

        tr2 = ctx.oracle.run_policy(ctx.candidates[best_fl], rem)
        late2 = float(np.mean([x[3] for x in tr2[len(tr2) // 2 :]])) - inc_mean
        if late2 >= ctx.tau:
            return AdaptiveOutput(action="deploy", candidate_idx=best_fl, estimate=float(late2), extra={"shifted": shifted})
        return AdaptiveOutput(action="keep", candidate_idx=best_fl, estimate=float(late2), extra={"shifted": shifted})


ADAPTIVE_BASELINES = {
    "always_keep": AlwaysKeep,
    "always_switch": AlwaysSwitch,
    "frozen_disclosure": FrozenDisclosure,
    "follower_disclosure": FollowerDisclosure,
    "short_trial": ShortTrialAuditor,
    "ucb_probe": UCBProbeAuditor,
    "bayes_belief": BayesBeliefAuditor,
    "persistence_probe": PersistenceProbeAuditor,
    "consistency_probe": ConsistencyProbeAuditor,
    "conservative_live": ConservativeLiveAuditor,
}

EXTRA_ADAPTIVE_AUDITORS = {
    "seq_halving_probe": SequentialHalvingProbeAuditor,
    "twostage_probe": TwoStageVerifiedProbeAuditor,
}


def make_adaptive_auditor(name: str, **kwargs):
    all_auds = {**ADAPTIVE_BASELINES, **EXTRA_ADAPTIVE_AUDITORS}
    if name not in all_auds:
        raise KeyError(f"unknown adaptive auditor {name!r}; available: {list(all_auds)}")
    return all_auds[name](**kwargs)
