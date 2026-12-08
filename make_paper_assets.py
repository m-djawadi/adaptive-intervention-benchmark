#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures and LaTeX tables
directly from the verified JSON outputs in adaptive_intervention_benchmark/results/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG_DIR = HERE / "paper" / "figures"
TAB_DIR = HERE / "paper" / "tables"


def _fmt_ci(ci: list[float], dec: int = 3) -> str:
    def f(v: float) -> str:
        s = f"{abs(v):.{dec}f}"
        return f"$-${s}" if v < 0 else f"+{s}"
    return f"{f(ci[0])} [{f(ci[1])}, {f(ci[2])}]"


def _fmt_num(v: float, dec: int = 3, signed: bool = True) -> str:
    if not signed:
        return f"{v:.{dec}f}"
    s = f"{abs(v):.{dec}f}"
    return f"$-${s}" if v < 0 else f"+{s}"


def make_fig1_phase_diagram(exp2: dict) -> None:
    """(H x p) Phase Diagram heatmap + winner annotations."""
    horizons = exp2["horizons"]
    priors = exp2["priors"]
    pd = exp2["phase_diagram"]

    code_grid = np.zeros((len(priors), len(horizons)), dtype=np.int64)
    lbl_grid = [["" for _ in horizons] for _ in priors]

    for j, H in enumerate(horizons):
        hk = f"H={H:,}"
        for i, p in enumerate(priors):
            pk = f"p={p:.2f}"
            cell = pd[hk][pk]
            w = cell["winner"]
            g = cell["methods"][w][0]
            if w == "always_keep":
                code_grid[i, j] = 0
                lbl_grid[i][j] = "Keep\n0.000"
            elif w.startswith("seq_halving"):
                code_grid[i, j] = 1
                lbl_grid[i][j] = f"Probe\n{g:+.3f}"
            elif w == "online_sliding_ucb":
                code_grid[i, j] = 2
                lbl_grid[i][j] = f"UCB\n{g:+.3f}"
            else:
                code_grid[i, j] = 3
                lbl_grid[i][j] = f"Q-RL\n{g:+.3f}"

    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    cmap = ListedColormap(["#e8ecf1", "#f4d166", "#56b4e9", "#009e73"])
    ax.imshow(code_grid, cmap=cmap, aspect="auto", vmin=0, vmax=3, origin="lower")

    for i in range(len(priors)):
        for j in range(len(horizons)):
            ax.text(j, i, lbl_grid[i][j], ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1a1a1a")

    ax.set_xticks(range(len(horizons)))
    ax.set_xticklabels([f"{H // 1000}k" for H in horizons], fontsize=9)
    ax.set_yticks(range(len(priors)))
    ax.set_yticklabels([f"{p:.2f}" for p in priors], fontsize=9)
    ax.set_xlabel("Deployment Horizon H (periods)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Prior P(stationary)", fontsize=10, fontweight="bold")
    ax.set_title("Observed Regime Crossover Across Horizon H and Prior p (200 Converged Sessions)", fontsize=11, fontweight="bold")

    patches = [
        mpatches.Patch(color="#e8ecf1", label="Regime I: Always Keep (status quo)"),
        mpatches.Patch(color="#f4d166", label="Transition: Budgeted Seq. Halving Probe"),
        mpatches.Patch(color="#56b4e9", label="Regime II: Continuous Online Sliding UCB"),
        mpatches.Patch(color="#009e73", label="Regime III: Continuous Online Q-Relearner"),
    ]
    ax.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8.5)
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "fig1_phase_diagram.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_lecam_frontier(exp1: dict) -> None:
    """Two-panel figure: (a) Held-out TV_B lower bound vs B; (b) Simulated E2E regret vs B."""
    bf = exp1["by_family"]
    fams = [
        ("fictitious_play", "Fictitious Play", "#0072b2", "o"),
        ("logit_qre_inertia", "Logit QRE", "#56b4e9", "s"),
        ("wolf_phc", "WoLF-PHC", "#e69f00", "^"),
        ("reinforce_pg", "REINFORCE", "#cc79a7", "D"),
        ("delayed_q_d500", "Delayed-Q (D=500)", "#009e73", "v"),
        ("delayed_q_d2000", "Delayed-Q (D=2,000)", "#d55e00", "P"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
    for fk, lbl, col, mk in fams:
        bs = sorted(int(b) for b in bf[fk].keys())
        tvs = [bf[fk][str(b)]["tv_lb_test"][0] for b in bs]
        sreg = [bf[fk][str(b)]["sim_e2e_regret"][0] for b in bs]
        ax1.plot(bs, tvs, marker=mk, color=col, lw=1.8, markersize=5, label=lbl)
        ax2.plot(bs, sreg, marker=mk, color=col, lw=1.8, markersize=5, label=lbl)

    ax1.set_xscale("log")
    ax1.set_ylim(-0.04, 1.06)
    ax1.set_xlabel("Probe Budget B (log scale)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Held-Out Classifier TV_B Lower Bound", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Split-Sample TV_B Lower Bound vs. Budget", fontsize=10, fontweight="bold")
    ax1.grid(alpha=0.25)

    ax2.set_xscale("log")
    ax2.set_xlabel("Probe Budget B (log scale)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Simulated End-to-End Bayes Regret", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Simulated Classifier-Routed Continuation Regret", fontsize=10, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="center right", fontsize=7.8, frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_lecam_frontier.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_cross_domain(exp3: dict, exp4: dict | None = None) -> None:
    """Grouped bar chart comparing Always Keep, Seq. Halving, and Online Sliding UCB across Bertrand & Cournot."""
    domains = [
        ("Bertrand (H=200k)", exp3["domains"]["Bertrand Pricing"]["H=200,000"]),
        ("Cournot (H=200k)", exp3["domains"]["Cournot Quantities"]["H=200,000"]),
    ]

    methods = [
        ("always_keep", "Always Keep", "#999999"),
        ("seq_halving_b1000", "Seq. Halving (B=1k)", "#e69f00"),
        ("online_sliding_ucb", "Online Sliding UCB", "#0072b2"),
    ]

    x = np.arange(len(domains))
    w = 0.24
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    for i, (mk, mlbl, col) in enumerate(methods):
        vals = [d[mk]["balanced_50_50"][0] for _, d in domains]
        lo = [d[mk]["balanced_50_50"][0] - d[mk]["balanced_50_50"][1] for _, d in domains]
        hi = [d[mk]["balanced_50_50"][2] - d[mk]["balanced_50_50"][0] for _, d in domains]
        ax.bar(x + (i - 1) * w, vals, width=w, color=col, yerr=[lo, hi], capsize=3, label=mlbl)

    ax.axhline(0.0, color="#333333", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in domains], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Balanced 50/50 Gain vs. Keep", fontsize=9.5, fontweight="bold")
    ax.set_title("Cross-Domain Comparison: Bertrand Complements vs. Cournot Substitutes", fontsize=10.2, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_cross_domain.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4_info_vs_perturbation(exp5: dict) -> None:
    """Two-panel figure: (a) Pareto frontier TV_B vs irreversible xi_keep; (b) Safety/Return comparison at H=200k."""
    pa = exp5["part_a_pareto_frontier"]
    pb = exp5["part_b_safe_selector_by_horizon"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
    colors = {
        "keep (g1)": "#666666",
        "q1_perturbed": "#999999",
        "match": "#009e73",
        "undercut-1": "#56b4e9",
        "undercut-2": "#0072b2",
        "own_myopic": "#e69f00",
        "const_low": "#d55e00",
        "const_high": "#cc79a7",
    }
    offsets = {
        "keep (g1)": (-0.04, 0.0045),
        "q1_perturbed": (-0.05, -0.0042),
        "const_high": (0.04, 0.0028),
        "match": (-0.15, -0.0018),
        "undercut-1": (-0.19, 0.0002),
        "undercut-2": (-0.19, 0.0022),
        "own_myopic": (-0.21, 0.0010),
        "const_low": (-0.19, 0.0015),
    }
    for an, d in pa.items():
        x = d["tv_qret"][0]
        y = d["xi_keep_qret"][0]
        ax1.scatter(x, y, s=65, color=colors.get(an, "#333333"), zorder=3)
        dx, dy = offsets.get(an, (0.02, 0.001))
        ax1.annotate(
            an,
            (x, y),
            xytext=(x + dx, y + dy),
            fontsize=8.0,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7, "shrinkA": 2, "shrinkB": 4},
        )

    ax1.set_xlim(0.30, 1.06)
    ax1.set_ylim(0.008, 0.049)
    ax1.set_xlabel("Held-Out Diagnostic Distinguishability TV_B (Q-Rivals)", fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Irreversible Safe-Revert Loss xi_keep", fontsize=9.2, fontweight="bold")
    ax1.set_title("(a) Information vs. Perturbation Trade-Off (B=1,000)", fontsize=10, fontweight="bold")
    ax1.grid(alpha=0.25)

    hs = [20_000, 50_000, 100_000, 200_000]
    m_list = [
        ("seq_halving_b1000", "Seq. Halving (B=1k)", "#e69f00", "s"),
        ("online_sliding_ucb", "Online Sliding UCB", "#d55e00", "o"),
        ("perturbation_aware_safe_ucb", "PerturbationAwareSafeUCB", "#0072b2", "^"),
    ]
    for mk, mlbl, col, mar in m_list:
        hrs = [100.0 * pb[f"H={h:,}"][mk]["harm_rate_005"] for h in hs]
        ax2.plot([h // 1000 for h in hs], hrs, marker=mar, color=col, lw=2.0, markersize=6, label=mlbl)
    ax2.set_xlabel("Deployment Horizon H (thousands of periods)", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Harm Rate P(gain < -0.005) [%]", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) Deployment Harm Rate Across Horizons", fontsize=10, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_info_vs_perturbation.pdf", bbox_inches="tight")
    plt.close(fig)


def write_tables(dec: dict, exp1: dict, exp3: dict, exp4: dict | None, exp5: dict) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    # Table 1: Decisive Benchmark split cleanly by Tier 1 (Black-box) and Tier 2 (PI2 known, no g2)
    t1 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Head-to-head comparison across 100 sessions (\texttt{seeds 700--799}) and six opponent families (stationary plus Fictitious Play, Logit QRE, WoLF-PHC, REINFORCE, and Delayed-Q $D=2{,}000$), grouped strictly by information tier. Gains are normalized per-period payoffs relative to \texttt{always\_keep} $= 0$.}",
        r"\label{tab:decisive_benchmark}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Method & $H=20\text{k}$ Bal.\ [95\% CI] & $H=200\text{k}$ Stat. & $H=200\text{k}$ Adap. & $H=200\text{k}$ Bal.\ [95\% CI] \\",
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Tier 1: Strict black-box access (zero $g_2$, zero $\Pi_2$)}} \\",
    ]
    tier1 = [
        ("always_keep", r"\texttt{always\_keep} (status quo)"),
        ("random_pick", r"\texttt{random\_pick} from $\mathcal{M}_{\mathrm{firm}}$"),
        ("passive_log_frozen_br", r"\texttt{passive\_log\_frozen\_br} ($B=0$)"),
        ("seq_halving_b1000", r"\texttt{seq\_halving\_b1000} ($B=1{,}000$)"),
        ("online_sliding_ucb", r"\texttt{online\_sliding\_ucb} (never freezes)"),
        ("online_exp3", r"\texttt{online\_exp3} (never freezes)"),
        ("online_q_relearner", r"\texttt{online\_q\_relearner} (never freezes)"),
    ]
    tier2 = [
        ("robust_mixture_50_50_b0", r"\texttt{robust\_mixture\_50\_50\_b0} ($B=0$)"),
        ("robust_minimax_b0", r"\texttt{robust\_minimax\_b0} ($B=0$)"),
        ("pi2_twostage_probe_b1000", r"\texttt{pi2\_twostage\_probe\_b1000} ($B=1{,}000$)"),
    ]
    h20 = dec["by_horizon"]["H=20,000"]
    h200 = dec["by_horizon"]["H=200,000"]
    for k, lbl in tier1:
        r20, r200 = h20[k], h200[k]
        t1.append(
            f"{lbl} & {_fmt_ci(r20['balanced_50_50'])} & "
            f"{_fmt_num(r200['stationary'][0])} & {_fmt_num(r200['adaptive_mean'][0])} & "
            f"{_fmt_ci(r200['balanced_50_50'])} \\\\"
        )
    t1 += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Tier 2: Structural rival payoff matrix $\Pi_2$ known (zero $g_2$)}} \\"]
    for k, lbl in tier2:
        r20, r200 = h20[k], h200[k]
        t1.append(
            f"{lbl} & {_fmt_ci(r20['balanced_50_50'])} & "
            f"{_fmt_num(r200['stationary'][0])} & {_fmt_num(r200['adaptive_mean'][0])} & "
            f"{_fmt_ci(r200['balanced_50_50'])} \\\\"
        )
    t1 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab1_decisive_benchmark.tex").write_text("\n".join(t1) + "\n")

    # Table 2: Corrected Le Cam Frontier (held-out TV LB + continuation perturbation + probe offset + simulated regret)
    t2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Split-sample held-out trajectory distinguishability $\mathrm{TV}_B^{\mathrm{LB}}$, post-probe menu Bayes risk $\mathrm{VOI}_{\mathrm{post}}$, simulated perturbation $\xi_B$, signed probe offset, and true continuation-simulated Bayes regret across 100 sessions ($H=200{,}000$, $3{,}600/3{,}600$ checks).}",
        r"\label{tab:lecam_frontier}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"Adaptive rival family & $B$ & $\mathrm{TV}_B^{\mathrm{LB}}$ & $\mathrm{VOI}_{\mathrm{post}}$ & $\xi_B$ (pert.) & Probe offset & Sim E2E Regret & \texttt{keep} Regret \\",
        r"\midrule",
    ]
    bf = exp1["by_family"]
    show_rows = [
        ("fictitious_play", "100", "Fictitious Play"),
        ("logit_qre_inertia", "100", "Logit QRE"),
        ("wolf_phc", "100", "WoLF-PHC"),
        ("wolf_phc", "250", "WoLF-PHC"),
        ("wolf_phc", "500", "WoLF-PHC"),
        ("wolf_phc", "1000", "WoLF-PHC"),
        ("reinforce_pg", "100", "REINFORCE"),
        ("delayed_q_d500", "500", "Delayed-Q ($D=500$)"),
        ("delayed_q_d500", "1000", "Delayed-Q ($D=500$)"),
        ("delayed_q_d2000", "1000", "Delayed-Q ($D=2{,}000$)"),
        ("delayed_q_d2000", "2000", "Delayed-Q ($D=2{,}000$)"),
        ("delayed_q_d2000", "4000", "Delayed-Q ($D=2{,}000$)"),
    ]
    for fk, bk, flbl in show_rows:
        c = bf[fk][bk]
        t2.append(
            f"{flbl} & {int(bk):,} & {c['tv_lb_test'][0]:.3f} & {c['voi_post'][0]:.3f} & "
            f"{c['xi_post_pert'][0]:.3f} & {c['probe_offset'][0]:+.4f} & "
            f"{c['sim_e2e_regret'][0]:.3f} & {c['keep_regret_post'][0]:.3f} \\\\"
        )
    t2 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab2_lecam_frontier.tex").write_text("\n".join(t2) + "\n")

    # Table 3: Converged Cross-domain generalization (Bertrand vs Cournot, no degenerate gridworld)
    t3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Cross-domain comparison between Bertrand pricing (strategic complements) and Cournot quantities (strategic substitutes) at $H=200{,}000$ across $100$ converged roots each, reporting balanced gain over \texttt{always\_keep}, worst-regime mean gain, harm rate $\Pr(\Delta < -0.005)$, and $\mathrm{CVaR}_{0.10}$.}",
        r"\label{tab:cross_domain}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Domain (Horizon) & Method & Balanced 50/50 [95\% CI] & Worst Regime & Harm Rate & $\mathrm{CVaR}_{0.10}$ \\",
        r"\midrule",
    ]
    blocks = [
        ("Bertrand ($H=200\\text{k}$)", exp3["domains"]["Bertrand Pricing"]["H=200,000"], ["always_keep", "passive_log_frozen_br", "seq_halving_b1000", "online_sliding_ucb", "online_exp3"]),
        ("Cournot ($H=200\\text{k}$)", exp3["domains"]["Cournot Quantities"]["H=200,000"], ["always_keep", "passive_log_frozen_br", "seq_halving_b1000", "online_sliding_ucb", "online_exp3"]),
    ]
    for b_idx, (dlbl, dd, mkeys) in enumerate(blocks):
        if b_idx > 0:
            t3.append(r"\midrule")
        for mk in mkeys:
            r = dd[mk]
            t3.append(
                f"{dlbl} & \\texttt{{{mk.replace('_', '\\_')}}} & {_fmt_ci(r['balanced_50_50'])} & "
                f"{_fmt_num(r['worst_regime_mean'])} & {100.0*r['harm_rate_005']:.1f}\\% & {_fmt_num(r['cvar_10'])} \\\\"
            )
    t3 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab3_cross_domain.tex").write_text("\n".join(t3) + "\n")

    # Table 4: Experiment 5 Info vs Perturbation Pareto + PerturbationAwareSafeUCB
    pa = exp5["part_a_pareto_frontier"]
    pb = exp5["part_b_safe_selector_by_horizon"]
    t4 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Information-vs.-perturbation trade-off (Panel~A, $B=1{,}000, H=200{,}000$, 100 sessions) and safety-audited performance of \texttt{PerturbationAwareSafeUCB} across all eight rival families (Panel~B). On memory-retaining Q-rivals, aggressive probes (\texttt{const\_low}, \texttt{own\_myopic}) double irreversible safe-revert loss $\xi_{\mathrm{keep}}$ relative to \texttt{keep} ($0.038$--$0.044$ vs.\ $0.018$) and triple it relative to \texttt{match} ($0.012$). Ordering exploration by policy distance with a safe-revert circuit breaker cuts deployment harm from $65.0\%$ (\texttt{online\_sliding\_ucb}) to $5.5\%$ at $H=200{,}000$ while achieving $+0.000$ worst-regime mean.}",
        r"\label{tab:info_vs_perturbation}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\emph{A. Probe policy Pareto frontier ($B=1{,}000$, $H=200{,}000$)}} \\",
        r"Probe policy $\pi$ & $L_1$ Dist.\ from $g_1$ & $\mathrm{TV}_B^{\mathrm{LB}}$ (Q-Rivals) & Irrev.\ $\xi_{\mathrm{keep}}$ (Q-Rivals) & $\mathrm{TV}_B^{\mathrm{LB}}$ (Fast-Adapt) & Irrev.\ $\xi_{\mathrm{keep}}$ (Fast) \\",
        r"\midrule",
    ]
    for an, d in pa.items():
        t4.append(
            f"\\texttt{{{an.replace('_', '\\_')}}} & {d['dist_from_g1']:.3f} & {d['tv_qret'][0]:.3f} & "
            f"{d['xi_keep_qret'][0]:.3f} & {d['tv_fast'][0]:.3f} & {d['xi_keep_fast'][0]:.3f} \\\\"
        )
    t4 += [
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\emph{B. Safety comparison at $H=20{,}000$ and $H=200{,}000$ (8 rival families)}} \\",
        r"Horizon / Method & \multicolumn{2}{r}{Balanced 50/50 Gain [95\% CI]} & Worst Regime & Harm Rate & $\mathrm{CVaR}_{0.10}$ \\",
        r"\midrule",
    ]
    for hk, hlbl in (("H=20,000", "20k"), ("H=200,000", "200k")):
        for mn in ("always_keep", "seq_halving_b1000", "online_sliding_ucb", "perturbation_aware_safe_ucb"):
            r = pb[hk][mn]
            t4.append(
                f"{hlbl}: \\texttt{{{mn.replace('_', '\\_')}}} & \\multicolumn{{2}}{{r}}{{{_fmt_ci(r['balanced_50_50'])}}} & "
                f"{_fmt_num(r['worst_regime_mean'])} & {100.0*r['harm_rate_005']:.1f}\\% & {_fmt_num(r['cvar_10'])} \\\\"
            )
    t4 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab4_info_vs_perturbation.tex").write_text("\n".join(t4) + "\n")


def make_fig5_recovery_and_l1(s2: dict, s3: dict) -> None:
    """Two-panel figure: (a) Stage 2 recovery curves vs T_rev; (b) Stage 3 memory sweep + L1 audit."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))

    trevs = [100, 1000, 10000, 100000, 500000]
    rivals = [
        ("stationary_eps005", "Stationary (eps=0.05)", "#009e73", "o", "-"),
        ("logit_qre_inertia", "Logit QRE", "#56b4e9", "s", "--"),
        ("fictitious_play", "Fictitious Play", "#0072b2", "^", "-"),
        ("threshold_retaliator", "Threshold Retaliator (W=1k)", "#e69f00", "D", "-"),
        ("q_continuing", "Q-Continuing", "#d55e00", "v", "-"),
        ("q_restart01", "Q-Restart", "#cc79a7", "P", ":"),
    ]
    for rk, lbl, col, mk, ls in rivals:
        ys = [s2["results"][rk]["undercut-2"]["1000"]["post_loss"][str(T)][0] for T in trevs]
        ax1.plot(trevs, ys, marker=mk, color=col, ls=ls, lw=1.8, markersize=5, label=lbl)
    ax1.axhline(0.0, color="#333333", lw=0.9, ls=":")
    ax1.set_xscale("log")
    ax1.set_xlabel("Post-Revert Evaluation Horizon T_rev (log scale)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Matched Post-Revert Loss vs Always-Keep", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Stage 2: Post-Revert Recovery (B=1,000 undercut-2)", fontsize=10, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.8, loc="upper right", frameon=True)

    ms = s3["memory_sweep"]
    cfgs = [
        ("alpha=0.02_eps=0.05_D=0", "Q alpha=0.02"),
        ("alpha=0.30_eps=0.05_D=0", "Q alpha=0.30"),
        ("alpha=0.15_eps=0.01_D=0", "Q eps=0.01"),
        ("alpha=0.15_eps=0.05_D=250", "Q D=250"),
        ("alpha=0.15_eps=0.05_D=1000", "Q D=1000 (>=B)"),
        ("fp_decay=0.90", "FP decay=0.90"),
        ("fp_decay=0.99", "FP decay=0.99"),
        ("fp_decay=0.999", "FP decay=0.999"),
    ]
    y_pos = np.arange(len(cfgs))
    vals = [ms[k][0] for k, _ in cfgs]
    lo_err = [max(0.0, ms[k][0] - ms[k][1]) for k, _ in cfgs]
    hi_err = [max(0.0, ms[k][2] - ms[k][0]) for k, _ in cfgs]
    cols = ["#d55e00" if v > 0.01 else "#0072b2" for v in vals]
    ax2.barh(y_pos, vals, xerr=[lo_err, hi_err], color=cols, alpha=0.85, capsize=3)
    ax2.axvline(0.0, color="#333333", lw=0.9, ls=":")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in cfgs], fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlabel("Matched Post-Revert Loss (T_rev=100k) [95% CI]", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Stage 3: Rival Memory Parameters Drive Persistence", fontsize=10, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_recovery_and_l1.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig6_stage4_stage5(s4: dict, s5: dict) -> None:
    """Two-panel figure: (a) Stage 4 black-box TV vs Net Gain; (b) Stage 5 Gain-Harm Frontier at H=200k."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))

    bp_q = s4["by_budget"]["1000"]["by_probe"]["q_rivals"]
    bp_nq = s4["by_budget"]["1000"]["by_probe"]["non_q_rivals"]
    probes = [
        ("keep (g1)", "keep", "#4d4d4d", "o"),
        ("q1_perturbed", "q1_pert", "#999999", "s"),
        ("match", "match", "#009e73", "^"),
        ("own_myopic", "own_myop", "#56b4e9", "D"),
        ("const_low", "const_low", "#0072b2", "*"),
        ("undercut-2", "undercut-2", "#e69f00", "v"),
        ("const_high", "const_high", "#d55e00", "X"),
    ]
    for pk, lbl, col, mk in probes:
        dq = bp_q[pk]
        dn = bp_nq[pk]
        sz = 110 if pk == "const_low" else 65
        ax1.scatter(dq["tv_lcb95"][0], dq["net_gain"][0], color=col, marker=mk, s=sz, label=lbl, zorder=4)
        ax1.scatter(dn["tv_lcb95"][0], dn["net_gain"][0], color=col, marker=mk, s=sz * 0.75, facecolors="none", lw=1.6, zorder=3)
    ax1.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax1.set_xlabel("Strictly Black-Box TV_LCB95 (B=1,000, zero g2)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Net E2E Gain vs Always-Keep", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Stage 4: Active Probing Unlocks Decision Value (Solid=Q, Open=Non-Q)", fontsize=9.5, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.6, loc="upper left", ncol=2, frameon=True)

    d200 = s5["by_horizon"]["H=200,000"]
    eps_keys = ["eps=0.0", "eps=0.001", "eps=0.005", "eps=0.01", "eps=0.025", "eps=0.05"]
    eps_vals = [0.0, 0.001, 0.005, 0.01, 0.025, 0.05]
    methods = [
        ("full_pas_ucb", "PAS-UCB (full, sw=38.8%)", "#0072b2", "o", "-"),
        ("ablate_dist_order", "Ablate dist order (sw=14.6%)", "#56b4e9", "s", "--"),
        ("ablate_revert_check", "Ablate revert check (sw=42.5%)", "#009e73", "^", "-."),
        ("seq_halving_b1000", "Seq. Halving (sw=100%)", "#e69f00", "D", ":"),
        ("online_sliding_ucb", "Sliding UCB (sw=100%)", "#d55e00", "v", "-"),
        ("simple_occasional_5pct", "Occasional 5% (sw=4.3%)", "#cc79a7", "P", "--"),
    ]
    for mk, lbl, col, mkr, ls in methods:
        ys = [100.0 * d200[mk]["harm_curve"][ek] for ek in eps_keys]
        ax2.plot(range(len(eps_vals)), ys, marker=mkr, color=col, ls=ls, lw=1.8, markersize=5, label=lbl)
    ax2.set_xticks(range(len(eps_vals)))
    ax2.set_xticklabels([str(e) for e in eps_vals], fontsize=8.5)
    ax2.set_xlabel("Harm Threshold eps (P(Delta_keep < -eps))", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Session Harm Rate (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Stage 5: Harm-Threshold Curve Across 8 Rivals (H=200,000)", fontsize=9.5, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.3, loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_stage4_stage5.pdf", bbox_inches="tight")
    plt.close(fig)


def write_stage_tables(s2: dict, s3: dict, s4: dict, s5: dict) -> None:
    """Write Stage 2-5 LaTeX tables directly from verified JSONs."""
    # Table 5: Stage 2 & Stage 3 compact summary
    t5 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Matched counterfactual recovery (Stage~2, 50 sessions, $B=1{,}000$ \texttt{undercut-2} unless noted) and opponent-memory / $L_1$ mechanism audit (Stage~3, 50 sessions, $N=1{,}400$ policy audits). Unweighted $L_1$ policy distance exhibits near-zero correlation with matched post-revert loss ($\rho_s = -0.050$) and can mask $+0.657$ worst-case loss even when $L_1 \le 0.05$.}",
        r"\label{tab:stage2_stage3}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\emph{A. Matched post-revert fallback loss across recovery horizons $T_{\mathrm{rev}}$ ($B=1{,}000$)}} \\",
        r"Rival family & Probe $\pi$ & Probe $[0,B)$ & $T_{\mathrm{rev}}=100$ & $T_{\mathrm{rev}}=10\text{k}$ & $T_{\mathrm{rev}}=500\text{k}$ \\",
        r"\midrule",
    ]
    s2_rows = [
        ("stationary_eps005", "undercut-2"),
        ("logit_qre_inertia", "undercut-2"),
        ("fictitious_play", "undercut-2"),
        ("threshold_retaliator", "undercut-2"),
        ("threshold_retaliator", "periodic_10pct"),
        ("q_continuing", "undercut-2"),
        ("q_continuing", "const_low"),
        ("q_restart01", "const_low"),
    ]
    for rk, pk in s2_rows:
        c = s2["results"][rk][pk]["1000"]
        p = c["post_loss"]
        t5.append(
            f"\\texttt{{{rk.replace('_', '\\_')}}} & \\texttt{{{pk.replace('_', '\\_')}}} & "
            f"{_fmt_num(c['probe_loss'][0])} & {_fmt_num(p['100'][0])} & "
            f"{_fmt_num(p['10000'][0])} & {_fmt_num(p['500000'][0])} \\\\"
        )

    l1 = s3["l1_audit"]
    ms = s3["memory_sweep"]
    t5 += [
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\emph{B. Causal memory drivers ($T_{\mathrm{rev}}=100\text{k}$, $B=1{,}000$) and $L_1$ vs.\ occupancy audit ($N=1{,}400$)}} \\",
        r"\multicolumn{3}{@{}l}{Memory setting: matched loss [95\% CI]} & \multicolumn{3}{r}{Policy-distance audit metric} \\",
        r"\midrule",
        f"\\multicolumn{{3}}{{@{{}}l}}{{\\texttt{{alpha=0.02, D=0}}: {_fmt_ci(ms['alpha=0.02_eps=0.05_D=0'], 4)} vs.\\ \\texttt{{alpha=0.30}}: {_fmt_ci(ms['alpha=0.30_eps=0.05_D=0'], 4)}}} & "
        f"\\multicolumn{{3}}{{r}}{{Spearman($L_1$, Q loss): {_fmt_num(l1['spearman_l1_vs_loss_q'], 4)}}} \\\\",
        f"\\multicolumn{{3}}{{@{{}}l}}{{\\texttt{{D=250}}: {_fmt_ci(ms['alpha=0.15_eps=0.05_D=250'], 4)} vs.\\ \\texttt{{D=1000 ($\\ge B$)}}: {_fmt_ci(ms['alpha=0.15_eps=0.05_D=1000'], 4)}}} & "
        f"\\multicolumn{{3}}{{r}}{{Spearman(occ.\\ div., Q loss): {_fmt_num(l1['spearman_occ_vs_loss_q'], 4)}}} \\\\",
        f"\\multicolumn{{3}}{{@{{}}l}}{{\\texttt{{fp\\_decay=0.90}}: {_fmt_ci(ms['fp_decay=0.90'], 4)} vs.\\ \\texttt{{0.999}}: {_fmt_ci(ms['fp_decay=0.999'], 4)}}} & "
        f"\\multicolumn{{3}}{{r}}{{Small-$L_1\\le 0.05$ ($n={l1['small_l1_le_005_count']}$): mean {_fmt_num(l1['small_l1_le_005_mean_loss_q'], 4)}, max {_fmt_num(l1['small_l1_le_005_max_loss_q'], 4)}}} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}",
    ]
    (TAB_DIR / "tab5_stage2_stage3.tex").write_text("\n".join(t5) + "\n")

    # Table 6: Stage 4 Strictly Black-Box Probe Value ($B=1,000$)
    t6 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Stage~4 strictly black-box probe distinguishability ($\mathrm{TV}_{\mathrm{LCB95}}^{\mathrm{BB}}$, zero $g_2$ access) versus end-to-end baseline-relative net gain over \texttt{always\_keep} ($B=1{,}000, H=200{,}000$, 50 sessions, leave-one-session-out cross-fitted objectives).}",
        r"\label{tab:stage4_blackbox}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrr|rrrr@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\emph{Q-Rivals (\texttt{q\_continuing}, \texttt{q\_restart01})}} & \multicolumn{4}{c}{\emph{Non-Q Adaptive Rivals}} \\",
        r"Probe / LOO Objective & Acc & $\mathrm{TV}_{\mathrm{LCB95}}^{\mathrm{BB}}$ & Rev.\ Loss & Net Gain [95\% CI] & Acc & $\mathrm{TV}_{\mathrm{LCB95}}^{\mathrm{BB}}$ & Rev.\ Loss & Net Gain [95\% CI] \\",
        r"\midrule",
    ]
    bp_q = s4["by_budget"]["1000"]["by_probe"]["q_rivals"]
    bp_nq = s4["by_budget"]["1000"]["by_probe"]["non_q_rivals"]
    for pk in ["keep (g1)", "match", "own_myopic", "const_low", "undercut-2", "const_high"]:
        dq, dn = bp_q[pk], bp_nq[pk]
        t6.append(
            f"\\texttt{{{pk.replace('_', '\\_')}}} & "
            f"{100*dq['acc'][0]:.1f}\\% & {dq['tv_lcb95'][0]:.3f} & {dq['rev_loss'][0]:.3f} & {_fmt_ci(dq['net_gain'], 3)} & "
            f"{100*dn['acc'][0]:.1f}\\% & {dn['tv_lcb95'][0]:.3f} & {dn['rev_loss'][0]:.3f} & {_fmt_ci(dn['net_gain'], 3)} \\\\"
        )
    t6.append(r"\midrule")
    bo_q = s4["by_budget"]["1000"]["by_objective"]["q_rivals"]
    bo_nq = s4["by_budget"]["1000"]["by_objective"]["non_q_rivals"]
    for ok in ["max_probe_reward", "max_identification", "max_net_decision_value"]:
        dq, dn = bo_q[ok], bo_nq[ok]
        t6.append(
            f"LOO: \\texttt{{{ok.replace('_', '\\_')}}} & --- & --- & {dq['rev_loss'][0]:.3f} & {_fmt_ci(dq['net_gain'], 3)} & "
            f"--- & --- & {dn['rev_loss'][0]:.3f} & {_fmt_ci(dn['net_gain'], 3)} \\\\"
        )
    t6 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab6_stage4_blackbox.tex").write_text("\n".join(t6) + "\n")

    # Table 7: Stage 5 Ablations & Conditional Switch Audit
    t7 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Stage~5 ablation study and behavioral switch audit across all eight rival families ($100$ sessions per horizon). \texttt{full\_pas\_ucb} actively switches away from $g_1$ in $38.8\%$ of sessions with $+0.0108$ conditional gain at $H=200{,}000$, cutting harm ($<-0.025$) by $9.5\times$ relative to \texttt{online\_sliding\_ucb} ($3.4\%$ vs.\ $32.4\%$), while incurring modest short-horizon screening overhead at $H \le 100{,}000$.}",
        r"\label{tab:stage5_ablations}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Horizon & Method & Balanced 50/50 [95\% CI] & Switch & Explore & Cond.\ Gain $|$ Sw. & Harm ($0.005$) & Harm ($0.025$) \\",
        r"\midrule",
    ]
    for h_idx, (hk, hlbl) in enumerate([("H=20,000", "20k"), ("H=200,000", "200k")]):
        if h_idx > 0:
            t7.append(r"\midrule")
        hd = s5["by_horizon"][hk]
        for mk in ["full_pas_ucb", "ablate_dist_order", "ablate_revert_check", "ablate_lcb_admit", "simple_occasional_5pct", "seq_halving_b1000", "online_sliding_ucb"]:
            d = hd[mk]
            t7.append(
                f"{hlbl} & \\texttt{{{mk.replace('_', '\\_')}}} & {_fmt_ci(d['balanced_50_50'], 4)} & "
                f"{100*d['switch_rate']:.1f}\\% & {100*d['explore_frac']:.2f}\\% & "
                f"{_fmt_num(d['cond_gain_if_switched'], 4)} & "
                f"{100*d['harm_curve']['eps=0.005']:.1f}\\% & {100*d['harm_curve']['eps=0.025']:.1f}\\% \\\\"
            )
    t7 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab7_stage5_ablations.tex").write_text("\n".join(t7) + "\n")


def make_rebuilt_figures_and_tables(ra: dict, rb: dict, rc: dict, rd: dict) -> None:
    """Generate clean figures and LaTeX tables directly from Round 3 fresh-seed JSONs."""
    # Figure 7 (fig_rebuilt_crn_and_dp.pdf):
    #   (a) Rebuilt A paired CRN post-revert loss at T_rev=10,000 across probes & Q_const vs Q_decay vs row-forgetting FP
    #   (b) Rebuilt D full-2^B-history 3-state calibration (B=1..8) with d^+ > 0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
    probes_show = ["keep (g1)", "match", "const_low", "undercut-2", "own_myopic"]
    x = np.arange(len(probes_show))
    w = 0.25
    q_dec = [ra["results"]["q_continuing_decay"][p]["post_loss"]["10000"][0] for p in probes_show]
    q_con = [ra["results"]["q_const_eps005"][p]["post_loss"]["10000"][0] for p in probes_show]
    fp_v = [ra["results"]["fictitious_play"][p]["post_loss"]["10000"][0] for p in probes_show]
    ax1.bar(x - w, q_dec, width=w, color="#d55e00", alpha=0.88, label="Q-learning (decaying eps)")
    ax1.bar(x, q_con, width=w, color="#0072b2", alpha=0.88, label="Q-learning (constant eps=0.05)")
    ax1.bar(x + w, fp_v, width=w, color="#009e73", alpha=0.88, label="Fictitious Play (row forgetting)")
    ax1.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax1.set_xticks(x)
    ax1.set_xticklabels(probes_show, fontsize=8.3, rotation=15)
    ax1.set_ylabel("CRN Post-Revert Loss (T_rev = 10,000)", fontsize=9.2, fontweight="bold")
    ax1.set_title("(a) Paired CRN Carryover & Constant-Eps Control", fontsize=9.8, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=7.8, loc="upper left", frameon=True)

    dp_rows = rd["exact_full_history_3state_dp"]["rows"]
    bs = [r["B"] for r in dp_rows]
    lbs = [r["thm1_lb"] for r in dp_rows]
    regs = [r["bayes_opt_regret"] for r in dp_rows]
    infos = [r["info_term"] for r in dp_rows]
    dplus = [r["d_plus"] for r in dp_rows]
    ax2.plot(bs, regs, marker="o", color="#0072b2", lw=2.0, label="True Bayes Regret")
    ax2.plot(bs, lbs, marker="s", color="#d55e00", lw=2.0, ls="--", label="Theorem 1 Lower Bound")
    ax2.plot(bs, infos, marker="^", color="#009e73", lw=1.6, ls=":", label="Info Term (1-TV)*VOI - d+")
    ax2.plot(bs, dplus, marker="D", color="#cc79a7", lw=1.4, ls="-.", label="Continuation Benefit d+ > 0")
    ax2.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax2.set_xlabel("Probe Budget B (Full 2^B Ordered Histories)", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Normalized Payoff / Regret", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) Exact Full-History Calibration With d+ > 0", fontsize=9.8, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_rebuilt_crn_and_dp.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 8 (fig_rebuilt_deployable_frontier.pdf):
    #   (a) Rebuilt B (B=1,000): Root-Cluster TV vs Deployable Net Gain (Held-out Q_const vs Seen Non-Q)
    #   (b) Rebuilt C (H=200k): Seen vs Held-out Mean Gain vs Severe Harm (>0.025) including always_keep & gated_probe_exploit
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
    bq = rb["by_budget"]["1000"]["held_out_q_const_eps005"]
    bnq = rb["by_budget"]["1000"]["seen_non_q_rivals"]
    p_styles = [
        ("keep (g1)", "#4d4d4d", "o"),
        ("match", "#009e73", "^"),
        ("own_myopic", "#56b4e9", "D"),
        ("undercut-2", "#e69f00", "v"),
        ("const_low", "#0072b2", "*"),
        ("const_high", "#d55e00", "X"),
    ]
    for pname, col, mk in p_styles:
        dq, dn = bq[pname], bnq[pname]
        sz = 120 if pname == "const_low" else 65
        ax1.scatter(dq["root_cluster_tv_ci"][0], dq["deployable_gain"][0], color=col, marker=mk, s=sz, label=pname, zorder=4)
        ax1.scatter(dn["root_cluster_tv_ci"][0], dn["deployable_gain"][0], color=col, marker=mk, s=sz * 0.75, facecolors="none", lw=1.5, zorder=3)
    ax1.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax1.set_xlabel("Root-Level TV Estimate (B=1,000)", fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Balanced 50/50 Deployable Net Gain", fontsize=9.2, fontweight="bold")
    ax1.set_title("(a) Deployable Value (Solid=Unseen Q_const, Open=Non-Q)", fontsize=9.4, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.6, loc="lower left", ncol=2, frameon=True)

    sn200 = rc["seen_families"]["H=200,000"]
    hd200 = rc["held_out_families"]["H=200,000"]
    m_styles = [
        ("always_keep", "always_keep", "#222222", "P"),
        ("gated_probe_exploit", "gated_probe_exploit", "#0072b2", "*"),
        ("gaussian_bayes_ucb", "gaussian_bayes_ucb", "#cc79a7", "o"),
        ("seq_halving_tuned", "seq_halving_tuned", "#e69f00", "D"),
        ("sw_ucb_tuned", "sw_ucb_tuned", "#d55e00", "v"),
        ("conservative_ucb_tuned", "conservative_ucb", "#009e73", "^"),
        ("cc_ucb", "cc_ucb", "#56b4e9", "s"),
    ]
    for mk, lbl, col, mkr in m_styles:
        rs, rh = sn200[mk], hd200[mk]
        sz = 130 if mk in ("always_keep", "gated_probe_exploit") else 70
        ax2.scatter(100.0 * rs["harm_025"], rs["mean_gain_ci"][0], color=col, marker=mkr, s=sz, facecolors="none", lw=1.6, zorder=3)
        ax2.scatter(100.0 * rh["harm_025"], rh["mean_gain_ci"][0], color=col, marker=mkr, s=sz, label=lbl, zorder=4)
    ax2.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax2.set_xlabel("Severe Harm Rate P(Delta < -0.025) (%)", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Mean Net Gain vs. Always-Keep (H=200k)", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) Frontier at H=200k (Open=Seen 6, Solid=Held-Out 3)", fontsize=9.4, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.3, loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_rebuilt_deployable_frontier.pdf", bbox_inches="tight")
    plt.close(fig)

    # Table A: Paired CRN persistence across 1k, 10k, 199k & zero-g2 observed occupancy audit
    edge_end = str(ra["rem_edges"][-1])
    aud = ra["audit_summary"]
    conv = ra["convergence_stats"]
    ta = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Paired CRN fallback loss ($B=1{{,}}000$, $20$ paired rollouts/cell across {ra['n_seeds']} fresh roots \\texttt{{{ra['seed_spec']}}}, converged under Calvano's $100\\text{{k}}$-unchanged rule in ${conv['periods_min']:,}$--${conv['periods_max']:,}$ steps). \\texttt{{keep (g1)}} is exact $0.0000$. Standard row-forgetting Fictitious Play recovers cleanly, whereas Q-learning carryover across $1\\text{{k}}$--$10\\text{{k}}$ steps is nearly identical under constant $\\varepsilon=0.05$ and decaying $\\varepsilon$. Over $N={aud['n_policy_evals']}$ audited policies, zero-$g_2$ observed-state occupancy divergence doubles rank correlation relative to unweighted $L_1$ ($\\rho_s={aud['spearman_occ_vs_q_decay']:+.4f}$ vs.\\ ${aud['spearman_l1_vs_q_decay']:+.4f}$ on decaying $Q$; ${aud['spearman_occ_vs_q_const']:+.4f}$ vs.\\ ${aud['spearman_l1_vs_q_const']:+.4f}$ on constant-$\\varepsilon$ $Q$).}}",
        r"\label{tab:rebuilt_crn}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        f"Rival family & Probe $\\pi$ & Probe $[0,B)$ & Post ($1\\text{{k}}$) [95\\% CI] & Post ($10\\text{{k}}$) [95\\% CI] & Post ($199\\text{{k}}$) [95\\% CI] \\\\",
        r"\midrule",
    ]
    rows_a = [
        ("stationary_eps005", "keep (g1)"),
        ("stationary_eps005", "own_myopic"),
        ("logit_qre_inertia", "own_myopic"),
        ("fictitious_play", "const_low"),
        ("fictitious_play", "undercut-2"),
        ("q_continuing_decay", "keep (g1)"),
        ("q_continuing_decay", "const_low"),
        ("q_continuing_decay", "undercut-2"),
        ("q_continuing_decay", "own_myopic"),
        ("q_const_eps005", "keep (g1)"),
        ("q_const_eps005", "const_low"),
        ("q_const_eps005", "undercut-2"),
        ("q_const_eps005", "own_myopic"),
    ]
    for rk, pk in rows_a:
        c = ra["results"][rk][pk]
        ta.append(
            f"\\texttt{{{rk.replace('_', '\\_')}}} & \\texttt{{{pk.replace('_', '\\_')}}} & "
            f"{_fmt_num(c['probe_loss'][0], 4)} & {_fmt_ci(c['post_loss']['1000'], 4)} & "
            f"{_fmt_ci(c['post_loss']['10000'], 4)} & {_fmt_ci(c['post_loss'][edge_end], 4)} \\\\"
        )
    ta += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab_rebuilt_a.tex").write_text("\n".join(ta) + "\n")

    # Table B: Offline-trained test-time black-box probing with per-regime harm & unseen Q_const
    tb = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Offline-trained, test-time black-box probing ({rb['dev_seeds']} dev roots \\texttt{{800-839}}, {rb['test_seeds']} fresh test roots \\texttt{{900-949}}, $B=1{{,}}000, H={rb['horizon']:,}$), reporting root-clustered $\\mathrm{{TV}}$, 1-draw-per-root independent Clopper--Pearson $\\mathrm{{TV}}_{{\\mathrm{{LCB95}}}}^{{\\mathrm{{indep}}}}$, per-regime Stationary and Adaptive gains (with severe-harm rates $\\Pr(\\Delta < -0.025)$), balanced 50/50 gain, and oracle ceiling.}}",
        r"\label{tab:rebuilt_deployable}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\toprule",
        r"Evaluation Track & Probe $\pi$ & Map & Root TV [95\% CI] & $\mathrm{TV}_{\mathrm{LCB95}}^{\mathrm{indep}}$ & Stat.\ Gain (Harm) & Adap.\ Gain (Harm) & Bal.\ 50/50 [95\% CI] & Oracle \\",
        r"\midrule",
    ]
    tracks_b = [
        ("Seen Q", "seen_q_rivals", ["keep (g1)", "match", "own_myopic", "undercut-2", "const_low"]),
        ("Unseen $Q_{\\varepsilon=0.05}$", "held_out_q_const_eps005", ["keep (g1)", "match", "own_myopic", "undercut-2", "const_low"]),
        ("Seen Non-Q", "seen_non_q_rivals", ["keep (g1)", "match", "own_myopic", "undercut-2", "const_low"]),
    ]
    for t_idx, (tlbl, tkey, pkeys) in enumerate(tracks_b):
        if t_idx > 0:
            tb.append(r"\midrule")
        gd = rb["by_budget"]["1000"][tkey]
        for pk in pkeys:
            d = gd[pk]
            rtv = d["root_cluster_tv_ci"]
            tb.append(
                f"{tlbl} & \\texttt{{{pk.replace('_', '\\_')}}} & ({d['dev_k_stat']},{d['dev_k_ad']}) & "
                f"{rtv[0]:.3f} [{rtv[1]:.3f},{rtv[2]:.3f}] & {d['root_indep_cp_tv_lcb95']:.3f} & "
                f"{_fmt_num(d['stationary_gain'][0], 3)} ({100*d['stationary_harm_025']:.0f}\\%) & "
                f"{_fmt_num(d['adaptive_gain'][0], 3)} ({100*d['adaptive_harm_025']:.0f}\\%) & "
                f"{_fmt_ci(d['deployable_gain'], 4)} & {_fmt_num(d['oracle_ceiling_gain'][0], 4)} \\\\"
            )
    tb += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab_rebuilt_b.tex").write_text("\n".join(tb) + "\n")

    # Table C: Equal-footing tuned baselines, true BPR+, Gated Probe-Exploit, and CC-UCB ablations
    tc = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Equal-footing algorithm comparison across {rc['test_seeds']} fresh roots (\\texttt{{{rc['test_seed_spec']}}}; every tunable method given an equal 4-configuration search on {rc['dev_seeds']} dev roots \\texttt{{800-829}}). \\texttt{{always\\_keep}} strictly dominates \\texttt{{cc\\_ucb}} and its carryover-charge ablations; \\texttt{{gated\\_probe\\_exploit}} leads on seen opponents ($+0.0811$ at $3.6\\%$ harm) but suffers $27.2\\%$ OOD harm on unseen \\texttt{{reinforce\\_pg}}.}}",
        r"\label{tab:rebuilt_cc_ucb}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Track / Horizon & Method & Mean Gain [95\% CI] & Worst Family & Harm ($0.025$) & Any Sw & Final Sw & Off-$g_1$ \\",
        r"\midrule",
    ]
    blocks_c = [
        ("Seen ($20\\text{k}$)", rc["seen_families"]["H=20,000"]),
        ("Seen ($200\\text{k}$)", rc["seen_families"]["H=200,000"]),
        ("Held-out ($20\\text{k}$)", rc["held_out_families"]["H=20,000"]),
        ("Held-out ($200\\text{k}$)", rc["held_out_families"]["H=200,000"]),
    ]
    show_m = [
        "always_keep",
        "gated_probe_exploit",
        "gaussian_bayes_ucb",
        "bpr_true",
        "seq_halving_tuned",
        "sw_ucb_tuned",
        "conservative_ucb_tuned",
        "batched_elim_tuned",
        "cc_ucb",
        "cc_ucb_no_charge",
        "probe_revert_only",
    ]
    for b_idx, (blbl, bdict) in enumerate(blocks_c):
        if b_idx > 0:
            tc.append(r"\midrule")
        for mk in show_m:
            r = bdict[mk]
            tc.append(
                f"{blbl} & \\texttt{{{mk.replace('_', '\\_')}}} & {_fmt_ci(r['mean_gain_ci'], 4)} & "
                f"{_fmt_num(r['worst_family_mean'], 3)} & {100*r['harm_025']:.1f}\\% & "
                f"{100*r['any_post_screen_switch_rate']:.1f}\\% & "
                f"{100*r['final_deploy_switch_rate']:.1f}\\% & {100*r['steps_off_g1_frac']:.2f}\\% \\\\"
            )
    tc += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab_rebuilt_c.tex").write_text("\n".join(tc) + "\n")

    # Table D: Full-2^B-History 3-State Calibration (d+ > 0) + Out-of-Sample tau_fit
    dp_list = rd["exact_full_history_3state_dp"]["rows"]
    td = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Panel~A: Exact full-$2^B$-history calibration across all budgets $B \\in \\{{1,\\dots,8\\}}$ in a 3-state hidden adaptive game with strictly positive continuation benefit $\\bar{{d}}_B^+ > 0$ ($0/8$ violations, $7/8$ positive lower bounds, $5/8$ positive info terms). Panel~B: Non-circular out-of-sample recovery time $\\hat{{\\tau}}_{{\\mathrm{{fit}}}}$ estimated strictly from early \\texttt{{match}} decay ($t \\le 2{{,}}500$) on {rd['dev_seeds']} dev roots vs.\\ $25\\text{{k}}$ CRN fallback loss across held-out probes on {rd['test_seeds']} fresh test roots ($\\rho_s = {rd['oos_occ_times_tau_spearman']:+.4f}$).}}",
        r"\label{tab:rebuilt_theory_tau}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}rrrrrr|lrr@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}c|}{\emph{A. Exact Full-$2^B$-History DP Calibration ($\bar{d}_B^+ > 0$)}} & \multicolumn{3}{c}{\emph{B. Out-of-Sample Recovery Time Audit}} \\",
        r"$B$ & $\mathrm{TV}_{\mathrm{full}}$ & $\bar{d}_B^+$ & Info Term & Thm.~1 LB & Bayes Regret & Rival Family & Dev $\hat{\tau}_{\mathrm{fit}}$ [95\% CI] & Held-Out $25\text{k}$ Loss \\",
        r"\midrule",
    ]
    tau_keys = ["stationary_eps005", "logit_qre_inertia", "fictitious_play", "q_const_eps005", "q_continuing_decay"]
    for idx in range(max(len(dp_list), len(tau_keys))):
        if idx < len(dp_list):
            dr = dp_list[idx]
            left = f"{dr['B']} & {dr['TV_full_history']:.3f} & {dr['d_plus']:.4f} & {_fmt_num(dr['info_term'], 4)} & {_fmt_num(dr['thm1_lb'], 4)} & {_fmt_num(dr['bayes_opt_regret'], 4)}"
        else:
            left = r"& & & & &"
        if idx < len(tau_keys):
            rk = tau_keys[idx]
            tr = rd["out_of_sample_tau_audit"][rk]
            tf = tr["dev_tau_fit_from_match"]
            tl = tr["test_heldout_probes_loss_25k"]
            right = f"\\texttt{{{rk.replace('_', '\\_')}}} & {tf[0]:.1f} [{tf[1]:.1f}, {tf[2]:.1f}] & {_fmt_ci(tl, 4)}"
        else:
            right = r"& &"
        td.append(f"{left} & {right} \\\\")
    td += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab_rebuilt_d.tex").write_text("\n".join(td) + "\n")


def make_round4_figures_and_tables(r4a: dict, r4b: dict, r4c: dict, r4d: dict, r4e: dict, r4f: dict) -> None:
    """Generate publication-quality Round 4 vector PDF figures and LaTeX tables
    directly from the verified Vast.ai Round 4 JSON outputs (`r4_a`..`r4_f`).
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    cell_a = {(c["rival"], c["probe"]): c for c in r4a["summary_cells"]}

    # =========================================================================
    # FIGURE R4-1: Exact 2x2 State-Restoration Factorial & 199k CRN Persistence
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15))

    fams_2x2 = [
        ("stationary_eps005", "Stationary\n(eps=0.05)"),
        ("logit_qre_inertia", "Logit QRE\n(warm)"),
        ("fictitious_play", "Fict. Play\n(warm)"),
        ("threshold_retaliator_stoch", "Threshold\nRetaliator*"),
        ("delayed_q_d500", "Delayed-Q\n(d=500)"),
        ("q_continuing", "Q-Learning\n(decay eps)"),
        ("q_const_eps005", "Q-Learning*\n(const 0.05)"),
    ]
    x = np.arange(len(fams_2x2))
    w = 0.26
    tot_v, tot_err = [], []
    pub_v, pub_err = [], []
    hid_v, hid_err = [], []
    shares = []
    for rk, _ in fams_2x2:
        c = cell_a[(rk, "own_myopic")]
        tci = c["total_post_loss_ci"]["1000"]
        pci = c["public_state_sB_loss_ci"]["1000"]
        hci = c["hidden_thetaB_loss_ci"]["1000"]
        tot_v.append(tci[0])
        tot_err.append([max(0.0, tci[0] - tci[1]), max(0.0, tci[2] - tci[0])])
        pub_v.append(pci[0])
        pub_err.append([max(0.0, pci[0] - pci[1]), max(0.0, pci[2] - pci[0])])
        hid_v.append(hci[0])
        hid_err.append([max(0.0, hci[0] - hci[1]), max(0.0, hci[2] - hci[0])])
        shares.append(c["hidden_theta_share_1k"])

    ax1.bar(x - w, tot_v, width=w, yerr=np.array(tot_err).T, capsize=2.2, color="#1f4e78", alpha=0.92, label="Total 1k Post-Revert Loss")
    ax1.bar(x, pub_v, width=w, yerr=np.array(pub_err).T, capsize=2.2, color="#56b4e9", alpha=0.92, label="Public State s_B Only (restore theta_B)")
    ax1.bar(x + w, hid_v, width=w, yerr=np.array(hid_err).T, capsize=2.2, color="#d55e00", alpha=0.92, label="Opponent Memory theta_B Only (restore s_B)")
    for i, sh in enumerate(shares):
        if sh is not None and tot_v[i] >= 0.015:
            top_y = max(tot_v[i] + tot_err[i][1], hid_v[i] + hid_err[i][1])
            ax1.text(x[i] + 0.05, top_y + 0.004, f"{100.0*sh:.1f}%\ntheta_B", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#9c3d00")
    ax1.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in fams_2x2], fontsize=7.6)
    ax1.set_ylim(-0.01, 0.172)
    ax1.set_ylabel("Paired CRN Post-Revert Loss (T_rev = 1,000)", fontsize=9.0, fontweight="bold")
    ax1.set_title("(a) 2x2 State-Restoration Factorial (own_myopic, N=150)", fontsize=9.6, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=7.3, loc="upper left", frameon=True)

    horizons_a = r4a["rem_horizons"]
    curves_a = [
        ("q_continuing", "own_myopic", "Q-Learning (decaying eps)", "#d55e00", "o", "-"),
        ("q_const_eps005", "own_myopic", "Q-Learning* (constant eps=0.05)", "#0072b2", "s", "--"),
        ("delayed_q_d500", "own_myopic", "Delayed-Q (d=500)", "#cc79a7", "^", "-."),
        ("fictitious_play", "undercut-2", "Fictitious Play (warm-started)", "#009e73", "D", "-"),
        ("logit_qre_inertia", "own_myopic", "Logit QRE (warm-started)", "#e69f00", "v", ":"),
        ("q_continuing", "keep (g1)", "Keep (g1) Null Control (=0.0000)", "#222222", "x", ":"),
    ]
    for rk, pk, lbl, col, mk, ls in curves_a:
        c = cell_a[(rk, pk)]
        ys = [c["total_post_loss_ci"][str(h)][0] for h in horizons_a]
        lo = [c["total_post_loss_ci"][str(h)][1] for h in horizons_a]
        hi = [c["total_post_loss_ci"][str(h)][2] for h in horizons_a]
        ax2.plot(horizons_a, ys, marker=mk, color=col, lw=1.9, ls=ls, markersize=4.8, label=lbl)
        if rk in ("q_continuing", "q_const_eps005") and pk == "own_myopic":
            ax2.fill_between(horizons_a, lo, hi, color=col, alpha=0.12)
    ax2.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax2.set_xscale("log")
    ax2.set_xlabel("Post-Revert Horizon T_rev (Periods After Returning to g1)", fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("Signed CRN Fallback Loss vs. Always-Keep", fontsize=9.0, fontweight="bold")
    ax2.set_title("(b) Post-Revert Persistence Curve (150 Fresh Roots, 40 CRN)", fontsize=9.6, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.2, loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_r4_2x2_and_persistence.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE R4-2: Canary-and-Rollback Backfire & Matched-Risk Pareto Frontier
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    v_order = [
        ("gated_probe_exploit", "Gated Probe\n(shipped)"),
        ("gated_ood_guard", "Gated +\nOOD Guard"),
        ("gated_canary_rollback_2k", "Gated + 2k\nCanary Rollback"),
        ("ctrl_passive_detector", "Passive Only\n(no probe)"),
        ("ctrl_probe_uncond_deploy", "Uncond. Deploy\n(no gate)"),
        ("ctrl_offline_gain_reg_ood", "Offline Gain\nReg. + OOD"),
    ]
    xg = np.arange(len(v_order))
    wg = 0.26
    s_mu, s_err, h_mu, h_err, q_mu = [], [], [], [], []
    for vk, _ in v_order:
        vd = r4b["variants"][vk]
        sci = vd["seen_summary"]["pooled_mean_ci"]
        hci = vd["held_out_summary"]["pooled_mean_ci"]
        s_mu.append(sci[0])
        s_err.append([max(0.0, sci[0] - sci[1]), max(0.0, sci[2] - sci[0])])
        h_mu.append(hci[0])
        h_err.append([max(0.0, hci[0] - hci[1]), max(0.0, hci[2] - hci[0])])
        q_entry = next(f for f in vd["seen_summary"]["per_family_worst_first"] if f["family"] == "q_continuing")
        q_mu.append(q_entry["mean_ci"][0])

    ax1.bar(xg - wg, s_mu, width=wg, yerr=np.array(s_err).T, capsize=2.2, color="#0072b2", alpha=0.9, label="Seen 6 Families Mean")
    ax1.bar(xg, h_mu, width=wg, yerr=np.array(h_err).T, capsize=2.2, color="#d55e00", alpha=0.9, label="Held-Out 3 Unseen Mean")
    ax1.bar(xg + wg, q_mu, width=wg, color="#009e73", alpha=0.82, label="Target Q-Continuing Mean")
    ax1.annotate(
        "76% Canary Aborts!\n(+0.342 -> -0.041)",
        xy=(2 + wg, q_mu[2]),
        xytext=(1.75, 0.24),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.3),
        fontsize=7.4,
        fontweight="bold",
        color="#b22222",
        ha="center",
    )
    ax1.axhline(0.0, color="#333333", lw=0.9, ls=":")
    ax1.set_xticks(xg)
    ax1.set_xticklabels([lbl for _, lbl in v_order], fontsize=7.4)
    ax1.set_ylim(-0.21, 0.62)
    ax1.set_ylabel("Net Gain vs. Always-Keep (H = 200,000)", fontsize=9.0, fontweight="bold")
    ax1.set_title("(a) Canary-and-Rollback Backfire & Gate Controls", fontsize=9.6, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=7.3, loc="lower left", frameon=True)

    fr = r4c["matched_risk_frontier_H_max"]
    ax2.axvspan(0.0, 5.0, color="#009e73", alpha=0.10, label="<= 5% Severe-Harm Budget Zone")
    ax2.axvline(5.0, color="#009e73", lw=1.2, ls="--")

    ood_x = [100.0 * p["held_harm"] for p in fr["gated_ood_curve"]]
    ood_y = [p["held_mean"] for p in fr["gated_ood_curve"]]
    ax2.plot(ood_x, ood_y, marker="*", markersize=8.5, lw=2.1, color="#0072b2", label="Gated + OOD Guard (radius sweep)", zorder=5)
    ax2.annotate(
        "0.6x q95:\n+0.086 @ 3.8% harm",
        xy=(ood_x[1], ood_y[1]),
        xytext=(7.8, 0.083),
        arrowprops=dict(arrowstyle="->", color="#0072b2", lw=1.2),
        fontsize=7.3,
        fontweight="bold",
        color="#005282",
    )

    gb_x = [100.0 * p["held_harm"] for p in fr["gauss_ucb_curve"]]
    gb_y = [p["held_mean"] for p in fr["gauss_ucb_curve"]]
    ax2.plot(gb_x, gb_y, marker="o", markersize=5.5, lw=1.8, color="#cc79a7", label="Gaussian Bayes-UCB (sweep)", zorder=4)

    cv_x = [100.0 * p["held_harm"] for p in fr["cons_valid_curve"]]
    cv_y = [p["held_mean"] for p in fr["cons_valid_curve"]]
    ax2.plot(cv_x, cv_y, marker="^", markersize=5.5, lw=1.6, ls="--", color="#d55e00", label="Valid Conservative UCB (sweep)", zorder=3)

    h200 = r4c["results_by_horizon"]["200000"]
    pts_extra = [
        ("always_keep", "Always Keep", "#222222", "P", 105),
        ("tau_safe_probe", "Thm 2 tau-Safe Probe", "#009e73", "D", 85),
        ("conservative_ucb_oracle_mu0", "Cons-UCB (Oracle mu0)", "#e69f00", "s", 75),
        ("safe_exploit_gift", "Safe Exploit (Gift)", "#8c564b", "v", 70),
        ("fu_conservative_greedy", "Fu Conservative-Greedy", "#7f7f7f", "X", 70),
    ]
    for mk, lbl, col, mkr, sz in pts_extra:
        hd = h200[mk]["held_out"]
        ax2.scatter(100.0 * hd["pooled_harm_ci"][0], hd["pooled_mean_ci"][0], color=col, marker=mkr, s=sz, label=lbl, zorder=6)

    ax2.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax2.set_xlim(-1.2, 37.5)
    ax2.set_ylim(-0.082, 0.103)
    ax2.set_xlabel("Held-Out Severe Harm Rate P(Delta < -0.025) (%)", fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("Held-Out Mean Net Gain (H = 200,000)", fontsize=9.0, fontweight="bold")
    ax2.set_title("(b) Matched-Risk Pareto Frontier on Unseen Opponents", fontsize=9.6, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=6.8, loc="lower right", ncol=2, frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_r4_canary_and_frontier.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE R4-3: Theory Calibration, Exact Planner vs Thm 2, & Misspec Stress
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 3.85))

    dp_rows = r4d["theorem1_full_history_dp"]
    bs = [r["B"] for r in dp_rows]
    ax1.plot(bs, [r["bayes_opt_regret"] for r in dp_rows], marker="o", color="#0072b2", lw=2.0, label="True Bayes Regret")
    ax1.plot(bs, [r["thm1_lb"] for r in dp_rows], marker="s", color="#d55e00", lw=2.0, ls="--", label="Theorem 1 Lower Bound")
    ax1.plot(bs, [r["info_term"] for r in dp_rows], marker="^", color="#009e73", lw=1.6, ls=":", label="Info Term (1-TV)*VOI - d+")
    ax1.plot(bs, [r["d_plus"] for r in dp_rows], marker="D", color="#cc79a7", lw=1.5, ls="-.", label="Benefit d_B+ > 0")
    ax1.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax1.set_xlabel("Probe Budget B (Full 2^B Histories)", fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Normalized Regret / Term", fontsize=8.8, fontweight="bold")
    ax1.set_title("(a) Exact 2^B DP (d_B+ > 0 in 8/8)", fontsize=9.3, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.0, loc="upper right", frameon=True)

    pl_rows = r4d["theorem2_exact_planner_and_misspec_stress"]["planner_comparison"]
    taus = [r["tau_true"] for r in pl_rows]
    ax2.plot(taus, [r["thm2_tau_screener_bayes_gain"] for r in pl_rows], marker="D", color="#009e73", lw=2.1, label="Thm 2 Screener (Bayes Gain)")
    ax2.plot(taus, [r["exact_planner_bayes_gain"] for r in pl_rows], marker="o", color="#0072b2", lw=1.8, ls="--", label="Exact Planner (Bayes Gain)")
    ax2.plot(taus, [r["blind_screener_M_B_return"] for r in pl_rows], marker="X", color="#d55e00", lw=2.0, label="Carryover-Blind (M_B Return)")
    ax2.axhline(-0.04, color="#b22222", lw=1.2, ls=":", label="Safety Budget (-0.04)")
    ax2.axhline(0.0, color="#333333", lw=0.7, ls=":")
    ax2.set_xscale("log")
    ax2.set_xlabel("True Opponent Recovery Time tau_true", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Normalized Payoff vs. Keep", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) Thm 2 Screener vs. Blind & Planner", fontsize=9.3, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=6.9, loc="lower left", frameon=True)

    ms_rows = r4d["theorem2_exact_planner_and_misspec_stress"]["misspecified_tau_stress_test"]
    ratios = [r["tau_hat_over_tau_true"] for r in ms_rows]
    ax3.plot(ratios, [-r["predicted_worst_loss"] for r in ms_rows], marker="s", color="#0072b2", lw=1.8, ls="--", label="-Predicted Worst Loss")
    ax3.plot(ratios, [r["realized_M_B_gain"] for r in ms_rows], marker="o", color="#d55e00", lw=2.1, label="Realized M_B Return")
    ax3.axhline(-0.04, color="#b22222", lw=1.2, ls=":", label="Safety Budget (-0.04)")
    ax3.axvline(1.0, color="#009e73", lw=1.1, ls="-.", label="Well-Specified (tau_hat = tau)")
    ax3.set_xlabel("Misspecification Ratio tau_hat / tau_true", fontsize=8.8, fontweight="bold")
    ax3.set_ylabel("Normalized Return / Bound", fontsize=8.8, fontweight="bold")
    ax3.set_title("(c) Misspecified-tau Stress (tau=40)", fontsize=9.3, fontweight="bold")
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=6.9, loc="lower left", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_r4_theory_planner.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE R4-4: CUDA GPU Deep RL 2x2 Neural Weights & Cross-Benchmark Audit
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 4.15))

    ncell = {(c["neural_rival"], c["probe"]): c for c in r4e["neural_2x2_and_crn_cells"]}
    nfams = [
        ("frozen_mlp_eps005", "const_low_anchor", "Frozen MLP\n(const_low)"),
        ("online_dqn_replay", "const_low_anchor", "Online DQN\n(const_low)"),
        ("online_double_dqn_const", "const_low_anchor", "Double DQN*\n(const_low)"),
        ("neural_trigger_retaliator", "undercut_2", "Neural Trigger*\n(undercut_2)"),
        ("online_mlp_boltzmann", "const_low_anchor", "Soft-Q MLP\n(const_low)"),
        ("online_ppo_ac", "const_low_anchor", "Online PPO-AC*\n(const_low)"),
    ]
    xn = np.arange(len(nfams))
    wn = 0.26
    ntot, npub, nhid, nsh = [], [], [], []
    for rf, pf, _ in nfams:
        c = ncell[(rf, pf)]
        ntot.append(c["total_post_loss_ci"]["1000"][0])
        npub.append(c["public_sB_loss_ci"]["1000"][0])
        nhid.append(c["hidden_weights_replay_loss_ci"]["1000"][0])
        nsh.append(c["hidden_neural_share_1000"])
    ax1.bar(xn - wn, ntot, width=wn, color="#1f4e78", alpha=0.92, label="Total 1k Post-Revert Loss")
    ax1.bar(xn, npub, width=wn, color="#56b4e9", alpha=0.92, label="Public Context s_B in R^6 Only")
    ax1.bar(xn + wn, nhid, width=wn, color="#d55e00", alpha=0.92, label="MLP Weights + Adam + Replay theta_B")
    for i, sh in enumerate(nsh):
        if sh is not None and ntot[i] > 0.03:
            ax1.text(xn[i] + 0.06, max(ntot[i], nhid[i]) + 0.015, f"{100.0*sh:.0f}%\ntheta_B", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#9c3d00")
    ax1.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax1.set_xticks(xn)
    ax1.set_xticklabels([lbl for _, _, lbl in nfams], fontsize=7.4)
    ax1.set_ylim(-0.04, 0.78)
    ax1.set_ylabel("Neural CRN Post-Revert Loss (T_rev = 1,000)", fontsize=9.0, fontweight="bold")
    ax1.set_title("(a) CUDA Deep RL 2x2 Weight Attribution (N=200 Markets)", fontsize=9.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=7.2, loc="upper left", frameon=True)

    envs_f = [
        ("first_price_auction", "First-Price\nAuction"),
        ("commons_congestion", "Commons\nCongestion"),
        ("cournot_substitutes", "Cournot\nSubstitutes"),
    ]
    xe = np.arange(len(envs_f) + 1)
    we = 0.18
    m_compare = [
        ("always_keep", "Always Keep", "#4d4d4d"),
        ("conservative_ucb_valid", "Valid Cons-UCB", "#d55e00"),
        ("conservative_ucb_oracle_mu0", "Cons-UCB (Oracle mu0)", "#e69f00"),
        ("safe_exploit_gift", "Safe Exploit (Gift)", "#56b4e9"),
    ]
    for idx_m, (mk, lbl, col) in enumerate(m_compare):
        vals = [r4f["environments"][ek]["methods"][mk]["held_out"]["pooled_mean_ci"][0] for ek, _ in envs_f]
        vals.append(r4e["neural_method_and_rollback_evaluation"]["methods"][mk]["held_out"]["pooled_mean_ci"][0])
        ax2.bar(xe + (idx_m - 2.0) * we, vals, width=we, color=col, alpha=0.9, label=lbl)

    # Top active method in each benchmark (`gaussian_bayes_ucb` in Exp F, `gated_ood_guard` in Deep RL Exp E)
    top_vals = [r4f["environments"][ek]["methods"]["gaussian_bayes_ucb"]["held_out"]["pooled_mean_ci"][0] for ek, _ in envs_f]
    top_vals.append(r4e["neural_method_and_rollback_evaluation"]["methods"]["gated_ood_guard"]["held_out"]["pooled_mean_ci"][0])
    ax2.bar(xe + 2.0 * we, top_vals, width=we, color="#009e73", alpha=0.92, label="Bayes-UCB (Games) / Gated-OOD (Deep RL)")

    ax2.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax2.set_xticks(xe)
    ax2.set_xticklabels([lbl for _, lbl in envs_f] + ["Deep RL 6D\n(CUDA MLP)"], fontsize=7.9)
    ax2.set_ylabel("Held-Out Unseen Mean Net Gain", fontsize=9.0, fontweight="bold")
    ax2.set_title("(b) Multi-Environment Held-Out Gains & Oracle-mu0 Gap", fontsize=9.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.0, loc="lower left", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_r4_deeprl_and_crossbench.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # TABLE R4-1 (`tab_r4_a_2x2.tex`): Exact 2x2 State-Restoration & 199k CRN
    # =========================================================================
    conv = r4a["calvano_convergence_periods"]
    occ = r4a["occupancy_vs_l1_audit_zero_g2"]
    drift = r4a["baseline_natural_drift_ci"]
    t1 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Exact $2\\times 2$ state-restoration factorial and paired CRN fallback persistence across ${r4a['n_sessions']}$ fresh untouched roots (\\texttt{{1000--1149}}, ${r4a['n_crn_per_cell']}$ paired CRN rollouts/cell = $6{{,}}000$ paired trajectories/cell, $B={r4a['B']:,}$; Calvano $100\\text{{k}}$-unchanged convergence in ${conv['min']:,}$--${conv['max']:,}$ periods, median ${conv['median']:,}$). Maximum null-control error across all four factorial branches for \\texttt{{keep (g1)}} is exact $0.00000000$. Warm-starting Fictitious Play cuts natural $200\\text{{k}}$ baseline drift from ${drift['fictitious_play_cold'][0]:+.4f}$ (cold uniform counts) to ${drift['fictitious_play'][0]:+.4f}$. Across $N={occ['n_policies']}$ zero-$g_2$ root-policy pairs, observed state-occupancy divergence predicts Q fallback loss substantially better than action-table $L_1$ ($\\rho_s = {occ['decay_q_spearman_occ_obs']:+.4f}$ vs.\\ ${occ['decay_q_spearman_l1']:+.4f}$ on decaying $Q$; ${occ['const_eps_q_spearman_occ_obs']:+.4f}$ vs.\\ ${occ['const_eps_q_spearman_l1']:+.4f}$ on constant-$\\varepsilon$ $Q$, $p < 10^{{-110}}$). Stars ($^*$) denote held-out unseen opponent families.}}",
        r"\label{tab:r4_a_2x2}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}llrrrrrrrr@{}}",
        r"\toprule",
        r"Rival Family & Probe $\pi$ & Probe $[0,B)$ & Total ($1\text{k}$) & Public $s_B$ ($1\text{k}$) & Hidden $\theta_B$ ($1\text{k}$) & $\theta_B$ Share & Post ($10\text{k}$) [95\% CI] & $p_{\mathrm{Holm}}$ ($10\text{k}$) & Post ($199\text{k}$) [95\% CI] \\",
        r"\midrule",
    ]
    rows_t1 = [
        ("stationary_eps005", "keep (g1)", False),
        ("stationary_eps005", "own_myopic", False),
        ("fictitious_play", "own_myopic", False),
        ("fictitious_play", "undercut-2", False),
        ("fictitious_play_cold", "own_myopic", False),
        ("logit_qre_inertia", "own_myopic", False),
        ("wolf_phc", "own_myopic", False),
        ("delayed_q_d500", "own_myopic", False),
        ("delayed_q_d500", "undercut-2", False),
        ("q_continuing", "own_myopic", False),
        ("q_continuing", "undercut-2", False),
        ("q_continuing", "const_low", False),
        ("q_const_eps005", "own_myopic", True),
        ("q_const_eps005", "undercut-2", True),
        ("q_const_eps005", "const_low", True),
        ("reinforce_pg", "own_myopic", True),
        ("threshold_retaliator_stoch", "own_myopic", True),
        ("threshold_retaliator_stoch", "const_low", True),
    ]
    for rk, pk, is_unseen in rows_t1:
        c = cell_a[(rk, pk)]
        sh = c["hidden_theta_share_1k"]
        sh_s = f"{100.0*sh:.1f}\\%" if sh is not None else "---"
        ph = c["wilcoxon_10k_p_holm"]
        ph_s = "$<10^{-6}$" if ph < 1e-6 else f"{ph:.3f}"
        if pk == "keep (g1)":
            ph_s = "$1.000$"
        star = "$^*$" if is_unseen else ""
        t1.append(
            f"\\texttt{{{rk.replace('_', '\\_')}}}{star} & \\texttt{{{pk.replace('_', '\\_')}}} & "
            f"{_fmt_num(c['probe_window_loss_ci'][0], 4)} & {_fmt_num(c['total_post_loss_ci']['1000'][0], 4)} & "
            f"{_fmt_num(c['public_state_sB_loss_ci']['1000'][0], 4)} & {_fmt_num(c['hidden_thetaB_loss_ci']['1000'][0], 4)} & "
            f"{sh_s} & {_fmt_ci(c['total_post_loss_ci']['10000'], 4)} & {ph_s} & {_fmt_ci(c['total_post_loss_ci']['199000'], 4)} \\\\"
        )
    t1 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab_r4_a_2x2.tex").write_text("\n".join(t1) + "\n")

    # =========================================================================
    # TABLE R4-2 (`tab_r4_b_gates_canary.tex`): Canary Backfire & Gate Controls
    # =========================================================================
    aud_b = r4b["rollback_approval_audit"]
    cp_q = r4b["classifier_advantage_audit"]["unseen_q_const_vs_stationary"]
    cp_nq = r4b["classifier_advantage_audit"]["seen_non_q_mixture_vs_stationary"]
    t2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Canary-and-rollback backfire, 5-fold OOF 95\\% Mahalanobis OOD guard, and controlled gate ablations ($80$ dev roots \\texttt{{800--879}}, $150$ fresh test roots \\texttt{{1000--1149}}, $H={r4b['H']:,}$, ${r4b['n_mc_crn']}$ paired CRN trajectories/cell; per-family breakdowns report the \\textbf{{worst family first}}). Mixture-sampled 1-draw/root Clopper--Pearson classifier advantage is $\\hat{{J}}={cp_q['youden_J_hat']:.3f}$ ($\\mathrm{{LCB}}_{{95}}={cp_q['cp_lcb95_indep']:.3f} > 0$) on unseen $Q_{{\\varepsilon=0.05}}$ vs.\\ stationary, and $|\\hat{{J}}|={cp_nq['youden_J_abs_hat']:.3f}$ ($\\mathrm{{LCB}}_{{95}}={cp_nq['cp_lcb95_indep']:.3f}$) on the uniform non-$Q$ mixture. Across $N={aud_b['n_candidate_trials']:,}$ candidate trials, short canary checks abort ${100.0*aud_b['missed_beneficial_switch_canary_rate']:.1f}\\%$ of beneficial switches and issue ${100.0*aud_b['false_safe_rollback_cert_rate']:.1f}\\%$ false-safe rollback certificates.}}",
        r"\label{tab:r4_b_gates_canary}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r"Gate / Canary Variant & Seen Mean [95\% CI] & Seen Harm & Seen Worst Family & Held-Out Mean [95\% CI] & Held Harm & Held Worst Family & $Q$ Deploy / Abort & $p_{\mathrm{stat}}^*$ \\",
        r"\midrule",
    ]
    v_list_b = [
        "always_keep",
        "gated_probe_exploit",
        "gated_ood_guard",
        "gated_canary_rollback_2k",
        "gated_ood_canary_rollback_2k",
        "gated_dev_tuned_canary",
        "ctrl_passive_detector",
        "ctrl_probe_uncond_revert",
        "ctrl_probe_uncond_deploy",
        "ctrl_gated_no_revcheck",
        "ctrl_gated_ood_no_revcheck",
        "ctrl_offline_gain_reg_ood",
    ]
    for vk in v_list_b:
        vd = r4b["variants"][vk]
        ss = vd["seen_summary"]
        hs = vd["held_out_summary"]
        swf = ss["worst_family"].replace("_", r"\_")
        hwf = hs["worst_family"].replace("_", r"\_")
        dep_r = 100.0 * vd["q_continuing_init_deploy_rate"]
        abt_r = 100.0 * vd["q_continuing_canary_abort_rate"]
        pst = 100.0 * vd["break_even_stationary_prior_vs_unseen_q"]
        if vk in ("gated_canary_rollback_2k", "ctrl_passive_detector", "ctrl_offline_gain_reg_ood"):
            t2.append(r"\midrule")
        t2.append(
            f"\\texttt{{{vk.replace('_', '\\_')}}} & {_fmt_ci(ss['pooled_mean_ci'], 4)} & "
            f"{100.0*ss['pooled_harm_ci'][0]:.1f}\\% & \\texttt{{{swf}}} ({_fmt_num(ss['worst_family_mean_ci'][0], 3)}) & "
            f"{_fmt_ci(hs['pooled_mean_ci'], 4)} & {100.0*hs['pooled_harm_ci'][0]:.1f}\\% & "
            f"\\texttt{{{hwf}}} ({_fmt_num(hs['worst_family_mean_ci'][0], 3)}) & "
            f"{dep_r:.1f}\\% / {abt_r:.1f}\\% & {pst:.1f}\\% \\\\"
        )
    t2 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab_r4_b_gates_canary.tex").write_text("\n".join(t2) + "\n")

    # =========================================================================
    # TABLE R4-3 (`tab_r4_c_benchmark.tex`): Repaired 7-Pt Equal-Footing Table
    # =========================================================================
    cfgs_c = r4c["dev_selected_7pt_configs"]
    ct_c = r4c["paired_contrasts_H_max_held_out"]
    t3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Equal-footing 7-point grid benchmark across $150$ fresh test roots (\\texttt{{1000--1149}}; tuned on $80$ dev roots \\texttt{{800--879}}). At $H=200{{,}}000$, paired held-out differences are \\texttt{{gated\\_ood\\_guard}} $-$ \\texttt{{gaussian\\_bayes\\_ucb}} $= {_fmt_ci(ct_c['gated_ood_minus_gaussian_bayes_ucb_ci'], 4)}$ and \\texttt{{conservative\\_ucb\\_oracle\\_mu0}} $-$ \\texttt{{conservative\\_ucb\\_valid}} $= {_fmt_ci(ct_c['oracle_mu0_minus_valid_cons_ucb_ci'], 4)}$. ``Grid'' denotes whether the dev optimum lies in the strict interior (\\texttt{{Int}}) or boundary (\\texttt{{Bnd}}) of the 7-point grid.}}",
        r"\label{tab:r4_c_benchmark}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}llrrrrrrrr@{}}",
        r"\toprule",
        r"$H$ & Method & Grid & Seen Mean [95\% CI] & Seen Harm & Seen Worst Family & Held-Out Mean [95\% CI] & Held Harm & Held Worst Family & Held Sw \\",
        r"\midrule",
    ]
    m_order_c = [
        "always_keep",
        "gated_probe_exploit",
        "gated_ood_guard",
        "tau_safe_probe",
        "gaussian_bayes_ucb",
        "conservative_ucb_shipped_b250",
        "conservative_ucb_valid",
        "conservative_ucb_oracle_mu0",
        "bpr_horizon_matched",
        "safe_exploit_gift",
        "fu_conservative_greedy",
        "cert_restricted_resp",
        "sw_ucb_tuned",
        "seq_halving_tuned",
    ]
    # Show full 14-method comparison at H=200k and key representative rows at H=20k
    for h_idx, (hk, hlbl, m_sub) in enumerate(
        [
            (
                "20000",
                "20k",
                [
                    "always_keep",
                    "gated_ood_guard",
                    "tau_safe_probe",
                    "gaussian_bayes_ucb",
                    "conservative_ucb_valid",
                    "conservative_ucb_oracle_mu0",
                    "safe_exploit_gift",
                ],
            ),
            ("200000", "200k", m_order_c),
        ]
    ):
        if h_idx > 0:
            t3.append(r"\midrule")
        hd_all = r4c["results_by_horizon"][hk]
        for mk in m_sub:
            md = hd_all[mk]
            ss, hs = md["seen"], md["held_out"]
            gflag = "---" if mk == "always_keep" else ("Bnd" if cfgs_c[mk]["hit_grid_boundary"] else "Int")
            swf = ss["worst_family"].replace("_", r"\_")
            hwf = hs["worst_family"].replace("_", r"\_")
            sw_r = 100.0 * md.get("held_final_sw", 0.0)
            t3.append(
                f"{hlbl} & \\texttt{{{mk.replace('_', '\\_')}}} & {gflag} & "
                f"{_fmt_ci(ss['pooled_mean_ci'], 4)} & {100.0*ss['pooled_harm_ci'][0]:.1f}\\% & "
                f"\\texttt{{{swf}}} ({_fmt_num(ss['worst_family_mean_ci'][0], 3)}) & "
                f"{_fmt_ci(hs['pooled_mean_ci'], 4)} & {100.0*hs['pooled_harm_ci'][0]:.1f}\\% & "
                f"\\texttt{{{hwf}}} ({_fmt_num(hs['worst_family_mean_ci'][0], 3)}) & {sw_r:.1f}\\% \\\\"
            )
    t3 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab_r4_c_benchmark.tex").write_text("\n".join(t3) + "\n")

    # =========================================================================
    # TABLE R4-4 (`tab_r4_d_theory.tex`): Theory 2, Planner & Calvano Envelope
    # =========================================================================
    fa = r4d["theorem1_finite_system_audit"]
    p2 = r4d["proposition2_and_theorem3_randomized_impossibility"]
    pl_meta = r4d["theorem2_exact_planner_and_misspec_stress"]
    pl_c = pl_meta["planner_comparison"]
    zoo_rows = r4d["calvano_zoo_out_of_sample_tau_verification"]["calvano_zoo_rows"]
    t4 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Panel~A: Exact finite-game belief-MDP constrained planner vs.\\ Theorem~\\ref{{thm:bounded_rec}} $(\\kappa,\\tau)$-screener vs.\\ carryover-blind screener ($\\alpha={pl_meta['alpha_budget']:.2f}$, $H={pl_meta['H']}$; randomized-policy Proposition~\\ref{{prop:imposs}} check: $0/{p2['n_randomized_policies_checked']:,}$ violations, min harm/gain slope ${p2['min_harm_to_gain_slope']:.2f}$; finite-system Theorem~\\ref{{thm:lecam}} check: $0/{fa['thm1_exact_checks']:,}$ violations across ${fa['systems_searched']:,}$ systems). Panel~B: Out-of-sample Calvano carryover envelope ($80$ dev roots $\\to 150$ fresh test roots).}}",
        r"\label{tab:r4_d_theory}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}rrrrr|llrrr@{}}",
        r"\toprule",
        r"\multicolumn{5}{@{}c|}{\emph{A. Planner vs.\ Thm.~2 $\tau$-Screener vs.\ Blind}} & \multicolumn{5}{c}{\emph{B. Out-of-Sample Calvano Carryover Envelope}} \\",
        r"$\tau_{\mathrm{true}}$ & Planner & Thm.~2 Gain & Blind $M_B$ & Blind Viol.\ & Family & Seen & Dev $\hat{\tau}_{\mathrm{fit}}$ & Held-Out $15\text{k}$ Loss [95\% CI] & Viol.\ Rate \\",
        r"\midrule",
    ]
    for idx in range(max(len(pl_c), len(zoo_rows))):
        if idx < len(pl_c):
            pr = pl_c[idx]
            bv = "Yes" if pr["blind_violates_budget"] else "No"
            left = (
                f"{int(pr['tau_true'])} & {_fmt_num(pr['exact_planner_bayes_gain'], 4)} & "
                f"{_fmt_num(pr['thm2_tau_screener_bayes_gain'], 4)} & {_fmt_num(pr['blind_screener_M_B_return'], 4)} & {bv}"
            )
        else:
            left = r"& & & &"
        if idx < len(zoo_rows):
            zr = zoo_rows[idx]
            sn = "Yes" if zr["is_seen"] else "No"
            right = (
                f"\\texttt{{{zr['family'].replace('_', '\\_')}}} & {sn} & {zr['dev_tau_fit']:.1f} & "
                f"{_fmt_ci(zr['held_out_probe_15k_loss_ci'], 4)} & {100.0*zr['thm2_envelope_violation_rate']:.1f}\\%"
            )
        else:
            right = r"& & & &"
        t4.append(f"{left} & {right} \\\\")
    t4 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab_r4_d_theory.tex").write_text("\n".join(t4) + "\n")

    # =========================================================================
    # TABLE R4-5 (`tab_r4_e_deeprl.tex`): CUDA GPU Deep RL 2x2 & Method Eval
    # =========================================================================
    nev = r4e["neural_method_and_rollback_evaluation"]
    t5 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Batched PyTorch CUDA GPU (\\texttt{{{r4e['gpu_name']}}}) continuous-state contextual dynamic market ($s_t \\in \\mathbb{{R}}^6$, $21$ prices, $2$-layer $6\\to {r4e['mlp_hidden_dim']}\\to {r4e['mlp_hidden_dim']}\\to 21$ SiLU MLPs, ${r4e['n_dev_roots']}$ dev markets \\texttt{{800--879}} and ${r4e['n_test_roots']}$ fresh test markets \\texttt{{1000--1199}}, exact $0.00000000$ null error). Short rollback checks yield ${100.0*nev['false_safe_short_rollback_rate']:.1f}\\%$ false-safe approvals. Stars ($^*$) denote held-out unseen neural architectures.}}",
        r"\label{tab:r4_e_deeprl}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\emph{Panel A: $2\times 2$ Neural Weight + Adam + Replay Buffer Attribution ($B_{\mathrm{probe}}=300$, $T_{\mathrm{rev}}=1{,}000$ and $14{,}700$)}} \\",
        r"Neural Opponent & Probe $\pi$ & Probe $[0,B)$ & Total ($1\text{k}$) & Public $s_B$ ($1\text{k}$) & Neural $\theta_B$ ($1\text{k}$) & $\theta_B$ Share & Post ($14.7\text{k}$) [95\% CI] \\",
        r"\midrule",
    ]
    rows_t5a = [
        ("frozen_mlp_eps005", "keep_mlp", False),
        ("frozen_mlp_eps005", "const_low_anchor", False),
        ("online_dqn_replay", "const_low_anchor", False),
        ("online_dqn_replay", "undercut_2", False),
        ("online_mlp_boltzmann", "const_low_anchor", False),
        ("delayed_dqn_target", "const_low_anchor", False),
        ("online_ppo_ac", "const_low_anchor", True),
        ("online_ppo_ac", "undercut_2", True),
        ("online_double_dqn_const", "const_low_anchor", True),
        ("neural_trigger_retaliator", "const_low_anchor", True),
        ("neural_trigger_retaliator", "undercut_2", True),
    ]
    for rf, pf, is_unseen in rows_t5a:
        c = ncell[(rf, pf)]
        sh = c["hidden_neural_share_1000"]
        sh_s = f"{100.0*sh:.1f}\\%" if sh is not None else "---"
        star = "$^*$" if is_unseen else ""
        t5.append(
            f"\\texttt{{{rf.replace('_', '\\_')}}}{star} & \\texttt{{{pf.replace('_', '\\_')}}} & "
            f"{_fmt_num(c['probe_window_loss_ci'][0], 4)} & {_fmt_num(c['total_post_loss_ci']['1000'][0], 4)} & "
            f"{_fmt_num(c['public_sB_loss_ci']['1000'][0], 4)} & {_fmt_num(c['hidden_weights_replay_loss_ci']['1000'][0], 4)} & "
            f"{sh_s} & {_fmt_ci(c['total_post_loss_ci']['14700'], 4)} \\\\"
        )
    t5 += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\emph{Panel B: Deep RL Method \& Canary-Rollback Evaluation ($H_{\mathrm{eval}} = 20{,}000$, Worst Family First)}} \\",
        r"Method & \multicolumn{2}{r}{Seen Mean [95\% CI]} & Seen Harm & Seen Worst Family & \multicolumn{2}{r}{Held-Out Mean [95\% CI]} & Held Harm (Worst Family) \\",
        r"\midrule",
    ]
    for mn, ms in nev["methods"].items():
        ss, hs = ms["seen"], ms["held_out"]
        swf = ss["worst_family"].replace("_", r"\_")
        hwf = hs["worst_family"].replace("_", r"\_")
        t5.append(
            f"\\texttt{{{mn.replace('_', '\\_')}}} & \\multicolumn{{2}}{{r}}{{{_fmt_ci(ss['pooled_mean_ci'], 4)}}} & "
            f"{100.0*ss['pooled_harm_ci'][0]:.1f}\\% & \\texttt{{{swf}}} ({_fmt_num(ss['worst_family_mean_ci'][0], 3)}) & "
            f"\\multicolumn{{2}}{{r}}{{{_fmt_ci(hs['pooled_mean_ci'], 4)}}} & "
            f"{100.0*hs['pooled_harm_ci'][0]:.1f}\\% (\\texttt{{{hwf}}}: {_fmt_num(hs['worst_family_mean_ci'][0], 3)}) \\\\"
        )
    t5 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab_r4_e_deeprl.tex").write_text("\n".join(t5) + "\n")

    # =========================================================================
    # TABLE R4-6 (`tab_r4_f_crossbench.tex`): Multi-Environment Reversal Audit
    # =========================================================================
    t6 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Independent multi-environment rollback and approval benchmark across $150$ fresh roots per game ($H={r4f['H']:,}$, exact $0.0000000000$ null error including \\texttt{{benchmark\\_api.evaluate\\_matched\\_crn}}). Short $2\\text{{k}}$ rollback ranking reverses or decorrelates from matched-CRN evaluation ($\\rho_s \\in [-0.556, +0.074]$) and flips the top-1 selected algorithm in every game.}}",
        r"\label{tab:r4_f_crossbench}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r"Environment & $1\text{k}$ Post Loss [95\% CI] & $\theta_B$ Share & False-Safe & Canary Abort & $\rho_s$ (Short vs.\ CRN) & Top-1 (Short $2\text{k}$ $\to$ CRN) & Held Cons-UCB / Oracle & Held Bayes-UCB \\",
        r"\midrule",
    ]
    for ek in ("first_price_auction", "commons_congestion", "cournot_substitutes"):
        ed = r4f["environments"][ek]
        q2 = ed["q_const_2x2_1k"]
        au = ed["rollback_approval_audit"]
        mv = ed["methods"]
        t1_s = au["top1_short_2k"].replace("_", r"\_")
        t1_c = au["top1_matched_crn"].replace("_", r"\_")
        cu_v = mv["conservative_ucb_valid"]["held_out"]["pooled_mean_ci"][0]
        cu_o = mv["conservative_ucb_oracle_mu0"]["held_out"]["pooled_mean_ci"][0]
        gb_v = mv["gaussian_bayes_ucb"]["held_out"]["pooled_mean_ci"]
        t6.append(
            f"\\texttt{{{ek.replace('_', '\\_')}}} & {_fmt_ci(q2['total_ci'], 4)} & {100.0*q2['hidden_share']:.1f}\\% & "
            f"{100.0*au['false_safe_short_rollback_rate']:.1f}\\% & {100.0*au['missed_beneficial_canary_rate']:.1f}\\% & "
            f"{_fmt_num(au['rank_spearman_matched_vs_short_2k'], 3)} & \\texttt{{{t1_s}}} $\\to$ \\texttt{{{t1_c}}} & "
            f"{_fmt_num(cu_v, 3)} / {_fmt_num(cu_o, 3)} & {_fmt_ci(gb_v, 3)} \\\\"
        )
    t6 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab_r4_f_crossbench.tex").write_text("\n".join(t6) + "\n")


def main() -> int:
    dec = json.load(open(RES / "decisive_robust_vs_probe.json"))
    exp1 = json.load(open(RES / "exp1_distinguishability_frontier.json"))
    exp2 = json.load(open(RES / "exp2_phase_diagram.json"))
    exp3 = json.load(open(RES / "exp3_multi_domain_scaling.json"))
    exp5 = json.load(open(RES / "exp5_info_vs_perturbation.json"))
    exp4_p = RES / "exp4_gridworld_benchmark.json"
    exp4 = json.load(open(exp4_p)) if exp4_p.exists() else None

    make_fig1_phase_diagram(exp2)
    make_fig2_lecam_frontier(exp1)
    make_fig3_cross_domain(exp3, exp4)
    make_fig4_info_vs_perturbation(exp5)
    write_tables(dec, exp1, exp3, exp4, exp5)

    s2_p = RES / "stage2_matched_fallback.json"
    s3_p = RES / "stage3_mechanisms_l1_audit.json"
    s4_p = RES / "stage4_id_vs_decision_value.json"
    s5_p = RES / "stage5_ablations_switch_audit.json"
    if s2_p.exists() and s3_p.exists() and s4_p.exists() and s5_p.exists():
        s2 = json.load(open(s2_p))
        s3 = json.load(open(s3_p))
        s4 = json.load(open(s4_p))
        s5 = json.load(open(s5_p))
        make_fig5_recovery_and_l1(s2, s3)
        make_fig6_stage4_stage5(s4, s5)
        write_stage_tables(s2, s3, s4, s5)

    ra_p = RES / "rebuilt_a_paired_persistence.json"
    rb_p = RES / "rebuilt_b_deployable_stage4.json"
    rc_p = RES / "rebuilt_c_principled_cc_ucb.json"
    rd_p = RES / "rebuilt_d_theory_calibration.json"
    if ra_p.exists() and rb_p.exists() and rc_p.exists() and rd_p.exists():
        make_rebuilt_figures_and_tables(json.load(open(ra_p)), json.load(open(rb_p)), json.load(open(rc_p)), json.load(open(rd_p)))
        print("Generated all rebuilt Phase A/B figures and LaTeX tables cleanly.")

    r4_paths = [
        RES / "r4_a_mechanism_2x2_and_crn.json",
        RES / "r4_b_rollback_audit_and_gate_controls.json",
        RES / "r4_c_equal_footing_and_safe_exploit.json",
        RES / "r4_d_bounded_recovery_theory_and_planner.json",
        RES / "r4_e_deep_rl_gpu_domain.json",
        RES / "r4_f_cross_benchmark_audit.json",
    ]
    if all(p.exists() for p in r4_paths):
        make_round4_figures_and_tables(*[json.load(open(p)) for p in r4_paths])
        print("Generated all Round 4 figures (fig_r4_*.pdf) and LaTeX tables (tab_r4_*.tex) cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
