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


def make_fig3_cross_domain(exp3: dict, exp4: dict | None) -> None:
    """Grouped bar chart comparing Always Keep, Seq. Halving, and Online Sliding UCB across converged domains."""
    domains = [
        ("Bertrand (H=200k)", exp3["domains"]["Bertrand Pricing"]["H=200,000"]),
        ("Cournot (H=200k)", exp3["domains"]["Cournot Quantities"]["H=200,000"]),
    ]
    if exp4 is not None and "H=50,000" in exp4.get("by_horizon", {}):
        domains.append(("Gridworld (H=50k)", exp4["by_horizon"]["H=50,000"]))

    methods = [
        ("always_keep", "Always Keep", "#999999"),
        ("seq_halving_b1000", "Seq. Halving (B=1k)", "#e69f00"),
        ("online_sliding_ucb", "Online Sliding UCB", "#0072b2"),
    ]

    x = np.arange(len(domains))
    w = 0.24
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for i, (mk, mlbl, col) in enumerate(methods):
        vals = [d[mk]["balanced_50_50"][0] for _, d in domains]
        lo = [d[mk]["balanced_50_50"][0] - d[mk]["balanced_50_50"][1] for _, d in domains]
        hi = [d[mk]["balanced_50_50"][2] - d[mk]["balanced_50_50"][0] for _, d in domains]
        ax.bar(x + (i - 1) * w, vals, width=w, color=col, yerr=[lo, hi], capsize=3, label=mlbl)

    ax.axhline(0.0, color="#333333", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in domains], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Balanced 50/50 Gain vs. Keep", fontsize=9.5, fontweight="bold")
    ax.set_title("Cross-Domain Generalization (Converged 1M-Step Incumbents)", fontsize=10.5, fontweight="bold")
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

    # Table 3: Converged Cross-domain generalization with safety metrics
    t3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Converged cross-domain generalization (100 1M-step converged roots each on Bertrand and Cournot at $H=200{,}000$; 40 roots on Contested Gridworld at $H=50{,}000$), reporting balanced gain over \texttt{always\_keep} alongside formal safety metrics: worst-regime mean gain, harm rate $\Pr(\Delta < -0.005)$, and $\mathrm{CVaR}_{0.10}$.}",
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
    if exp4 is not None and "H=50,000" in exp4.get("by_horizon", {}):
        t3.append(r"\midrule")
        g50 = exp4["by_horizon"]["H=50,000"]
        for mk in ["always_keep", "random_pick", "seq_halving_b1000", "online_sliding_ucb"]:
            r = g50[mk]
            w_reg = min(r["stationary"][0], r["adaptive_mean"][0])
            t3.append(
                f"Contested Gridworld ($H=50\\text{{k}}$) & \\texttt{{{mk.replace('_', '\\_')}}} & {_fmt_ci(r['balanced_50_50'])} & "
                f"{_fmt_num(w_reg)} & --- & --- \\\\"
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
    print("Generated all 4 figures and 4 LaTeX tables cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
