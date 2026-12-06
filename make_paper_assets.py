#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures and LaTeX tables
directly from the verified JSON outputs in adaptive_intervention_benchmark/results/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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

    # Map winner to integer code: 0=always_keep, 1=seq_halving, 2=online_sliding_ucb, 3=online_q_relearner
    code_grid = np.zeros((len(priors), len(horizons)), dtype=np.int64)
    val_grid = np.zeros((len(priors), len(horizons)), dtype=np.float64)
    lbl_grid = [["" for _ in horizons] for _ in priors]

    for j, H in enumerate(horizons):
        hk = f"H={H:,}"
        for i, p in enumerate(priors):
            pk = f"p={p:.2f}"
            cell = pd[hk][pk]
            w = cell["winner"]
            g = cell["methods"][w][0]
            val_grid[i, j] = g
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
    from matplotlib.colors import ListedColormap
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
    ax.set_title("Black-Box Decision Phase Diagram Across Horizon H and Regime Prior p (200 Sessions)", fontsize=11, fontweight="bold")

    # Legend patches
    import matplotlib.patches as mpatches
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
    """Two-panel figure: (a) TV_B(P0, P1) vs B; (b) Le Cam LB vs realized Keep / Oracle regret."""
    bf = exp1["by_family"]
    fams = [
        ("fictitious_play", "Fictitious Play", "#0072b2", "o"),
        ("logit_qre_inertia", "Logit QRE", "#56b4e9", "s"),
        ("wolf_phc", "WoLF-PHC", "#e69f00", "^"),
        ("reinforce_pg", "REINFORCE", "#cc79a7", "D"),
        ("delayed_q_d500", "Delayed-Q (D=500)", "#009e73", "v"),
        ("delayed_q_d2000", "Delayed-Q (D=2,000)", "#d55e00", "P"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))
    for fk, lbl, col, mk in fams:
        bs = sorted(int(b) for b in bf[fk].keys())
        tvs = [bf[fk][str(b)]["tv_b"][0] for b in bs]
        lbs = [bf[fk][str(b)]["lecam_lb"][0] for b in bs]
        ax1.plot(bs, tvs, marker=mk, color=col, lw=1.8, markersize=5, label=lbl)
        ax2.plot(bs, lbs, marker=mk, color=col, lw=1.8, markersize=5, label=lbl)

    ax1.set_xscale("log")
    ax1.set_ylim(-0.04, 1.06)
    ax1.set_xlabel("Probe Budget B (log scale)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Trajectory Distinguishability TV_B(P0, P1)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Empirical Distinguishability vs. Probe Budget", fontsize=10, fontweight="bold")
    ax1.grid(alpha=0.25)

    ax2.set_xscale("log")
    ax2.set_xlabel("Probe Budget B (log scale)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Le Cam Lower Bound VOI_0.5 * (1 - TV_B)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Unavoidable Bayes Regret Lower Bound (0/9,600 Violations)", fontsize=10, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_lecam_frontier.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_cross_domain(exp3: dict, exp4: dict | None) -> None:
    """Grouped bar chart comparing Always Keep, Seq. Halving, and Online Sliding UCB across domains."""
    domains = []
    # Bertrand H=100k, Cournot H=100k, Gridworld H=50k
    b100 = exp3["domains"]["Bertrand Pricing"]["H=100,000"]
    c100 = exp3["domains"]["Cournot Quantities"]["H=100,000"]
    domains.append(("Bertrand (H=100k)", b100))
    domains.append(("Cournot (H=100k)", c100))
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
    ax.set_title("Cross-Domain Generalization Against Independent Adaptive Opponents", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_cross_domain.pdf", bbox_inches="tight")
    plt.close(fig)


def write_tables(dec: dict, exp1: dict, exp2: dict, exp3: dict, exp4: dict | None) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    # Table 1: Decisive Benchmark at H=20k and H=200k
    t1 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Equal-information head-to-head benchmark across 100 sessions (\texttt{seeds 700--799}) and six opponent families (stationary plus Fictitious Play, Logit QRE, WoLF-PHC, REINFORCE, and Delayed-Q $D=2{,}000$). Gains are normalized per-period payoffs relative to keeping the incumbent (\texttt{always\_keep} $= 0$).}",
        r"\label{tab:decisive_benchmark}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Method & Info regime & $H=20\text{k}$ Bal.\ [95\% CI] & $H=200\text{k}$ Stat. & $H=200\text{k}$ Adap. & $H=200\text{k}$ Bal.\ [95\% CI] \\",
        r"\midrule",
    ]
    labels = [
        ("always_keep", r"\texttt{always\_keep} (status quo)"),
        ("random_pick", r"\texttt{random\_pick} from $\mathcal{M}_{\mathrm{firm}}$"),
        ("passive_log_frozen_br", r"\texttt{passive\_log\_frozen\_br} ($B=0$)"),
        ("seq_halving_b1000", r"\texttt{seq\_halving\_b1000} ($B=1{,}000$)"),
        ("online_sliding_ucb", r"\texttt{online\_sliding\_ucb} (never freezes)"),
        ("online_exp3", r"\texttt{online\_exp3} (never freezes)"),
        ("online_q_relearner", r"\texttt{online\_q\_relearner} (never freezes)"),
        ("robust_mixture_50_50_b0", r"\texttt{robust\_mixture\_50\_50\_b0} ($B=0$)"),
        ("robust_minimax_b0", r"\texttt{robust\_minimax\_b0} ($B=0$)"),
        ("pi2_twostage_probe_b1000", r"\texttt{pi2\_twostage\_probe\_b1000} ($B=1{,}000$)"),
    ]
    h20 = dec["by_horizon"]["H=20,000"]
    h200 = dec["by_horizon"]["H=200,000"]
    for k, lbl in labels:
        r20 = h20[k]
        r200 = h200[k]
        info = r"$\Pi_2$, no $g_2$" if r200["info"].startswith("PI2") else "Black-box"
        t1.append(
            f"{lbl} & {info} & {_fmt_ci(r20['balanced_50_50'])} & "
            f"{_fmt_num(r200['stationary'][0])} & {_fmt_num(r200['adaptive_mean'][0])} & "
            f"{_fmt_ci(r200['balanced_50_50'])} \\\\"
        )
    t1 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab1_decisive_benchmark.tex").write_text("\n".join(t1) + "\n")

    # Table 2: Le Cam Frontier summary
    t2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Le Cam trajectory distinguishability $\mathrm{TV}_B(P_0, P_1)$, menu Bayes risk $\mathrm{VOI}_{0.5}(\mathcal{M})$, and lower bound $\mathrm{VOI}_{0.5}(1-\mathrm{TV}_B)$ across 200 sessions ($H=200{,}000$, $0/9{,}600$ bound violations).}",
        r"\label{tab:lecam_frontier}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Adaptive rival family & $B$ & $\mathrm{TV}_B(P_0, P_1)$ & $\mathrm{VOI}_{0.5}(\mathcal{M})$ & Le Cam LB & \texttt{keep} regret & Oracle-probe regret \\",
        r"\midrule",
    ]
    bf = exp1["by_family"]
    show_rows = [
        ("fictitious_play", "50", "Fictitious Play"),
        ("fictitious_play", "500", "Fictitious Play"),
        ("logit_qre_inertia", "50", "Logit QRE"),
        ("wolf_phc", "50", "WoLF-PHC"),
        ("wolf_phc", "250", "WoLF-PHC"),
        ("wolf_phc", "1000", "WoLF-PHC"),
        ("reinforce_pg", "50", "REINFORCE"),
        ("delayed_q_d500", "500", "Delayed-Q ($D=500$)"),
        ("delayed_q_d500", "1000", "Delayed-Q ($D=500$)"),
        ("delayed_q_d2000", "2000", "Delayed-Q ($D=2{,}000$)"),
        ("delayed_q_d2000", "4000", "Delayed-Q ($D=2{,}000$)"),
    ]
    for fk, bk, flbl in show_rows:
        c = bf[fk][bk]
        t2.append(
            f"{flbl} & {int(bk):,} & {c['tv_b'][0]:.3f} & {c['voi_05'][0]:.3f} & "
            f"{c['lecam_lb'][0]:.3f} & {c['keep_regret'][0]:.3f} & {c['oracle_probe_regret'][0]:.3f} \\\\"
        )
    t2 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab2_lecam_frontier.tex").write_text("\n".join(t2) + "\n")

    # Table 3: Cross-domain generalization
    t3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Cross-domain generalization against independent adaptive opponents (stationary, Fictitious Play, Logit QRE, REINFORCE, Delayed-Q). Bertrand and Cournot evaluate 60 roots at $H=100{,}000$; Contested Gridworld evaluates 40 roots at $H=50{,}000$.}",
        r"\label{tab:cross_domain}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}llrrr@{}}",
        r"\toprule",
        r"Domain (Horizon) & Method & Stationary & Adaptive mean & Balanced 50/50 [95\% CI] \\",
        r"\midrule",
    ]
    blocks = [
        ("Bertrand ($H=100\\text{k}$)", exp3["domains"]["Bertrand Pricing"]["H=100,000"], ["always_keep", "passive_log_frozen_br", "seq_halving_b1000", "online_sliding_ucb", "online_exp3"]),
        ("Cournot ($H=100\\text{k}$)", exp3["domains"]["Cournot Quantities"]["H=100,000"], ["always_keep", "passive_log_frozen_br", "seq_halving_b1000", "online_sliding_ucb", "online_exp3"]),
    ]
    if exp4 is not None and "H=50,000" in exp4.get("by_horizon", {}):
        blocks.append(("Contested Gridworld ($H=50\\text{k}$)", exp4["by_horizon"]["H=50,000"], ["always_keep", "random_pick", "seq_halving_b1000", "online_sliding_ucb"]))
    for b_idx, (dlbl, dd, mkeys) in enumerate(blocks):
        if b_idx > 0:
            t3.append(r"\midrule")
        for mk in mkeys:
            r = dd[mk]
            t3.append(
                f"{dlbl} & \\texttt{{{mk.replace('_', '\\_')}}} & {_fmt_num(r['stationary'][0])} & "
                f"{_fmt_num(r['adaptive_mean'][0])} & {_fmt_ci(r['balanced_50_50'])} \\\\"
            )
    t3 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB_DIR / "tab3_cross_domain.tex").write_text("\n".join(t3) + "\n")


def main() -> int:
    dec = json.load(open(RES / "decisive_robust_vs_probe.json"))
    exp1 = json.load(open(RES / "exp1_distinguishability_frontier.json"))
    exp2 = json.load(open(RES / "exp2_phase_diagram.json"))
    exp3 = json.load(open(RES / "exp3_multi_domain_scaling.json"))
    exp4_p = RES / "exp4_gridworld_benchmark.json"
    exp4 = json.load(open(exp4_p)) if exp4_p.exists() else None

    make_fig1_phase_diagram(exp2)
    make_fig2_lecam_frontier(exp1)
    make_fig3_cross_domain(exp3, exp4)
    write_tables(dec, exp1, exp2, exp3, exp4)
    print("Generated figures and LaTeX tables in paper/figures and paper/tables.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
