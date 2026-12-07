#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures and LaTeX tables
directly from the verified JSON outputs in adaptive_intervention_benchmark/results/.
"""
from __future__ import annotations

import json
from pathlib import Path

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
