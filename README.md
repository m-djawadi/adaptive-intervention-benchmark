# Adaptive Intervention Benchmark

**Central Research Question:** *How can an evaluator safely improve on an incumbent policy $g_1$ when an interactive intervention both reveals information ($\mathrm{TV}_B$) and perturbs the opponent's state ($\xi_B$)?*

This repository formalizes and benchmarks the **Information--Perturbation Trade-Off** across Bertrand pricing, Cournot quantities, and contested spatial gridworlds against stationary, Q-learning, Fictitious Play, Logit QRE, WoLF-PHC, REINFORCE, and delayed-Q opponents.

## Contents

- [`gate1_verify_foundations.py`](gate1_verify_foundations.py): Gate 1 mathematical & statistical verification (`0/64,000` Theorem 1 LB violations, `0/56,000` Proposition 1 matched identity violations, strictly black-box $\mathrm{TV}_{\mathrm{LCB95}}^{\mathrm{BB}}$).
- [`benchmark_api.py`](benchmark_api.py): Clean `Evaluator` protocol for external algorithms under matched information tiers.
- [`exp1_distinguishability_frontier.py`](exp1_distinguishability_frontier.py): Split-sample held-out trajectory TV lower bound ($\mathrm{TV}_B^{\mathrm{LB}}$) and continuation-exact Le Cam regret checks (`3,600/3,600` satisfied).
- [`exp2_horizon_budget_phase_diagram.py`](exp2_horizon_budget_phase_diagram.py): 200-session $(H \times B \times p)$ crossover phase diagram ($H \in [1\text{k}, 500\text{k}]$).
- [`exp3_multi_domain_scaling.py`](exp3_multi_domain_scaling.py): Converged 1M-step cross-domain generalization across Bertrand & Cournot with formal safety metrics (worst-regime gain, harm rate, $\mathrm{CVaR}_{0.10}$).
- [`exp4_gridworld_benchmark.py`](exp4_gridworld_benchmark.py): 40-root $3\times 3$ Contested Spatial Gridworld evaluation.
- [`exp5_info_vs_perturbation.py`](exp5_info_vs_perturbation.py): Probe Pareto frontier $(\mathrm{TV}_B^{\mathrm{LB}}, \xi_{\mathrm{keep}})$ and `PerturbationAwareSafeUCB` vs. baselines.
- [`stage2_matched_fallback_recovery.py`](stage2_matched_fallback_recovery.py): Matched counterfactual recovery sweep across $B \in [10, 10\text{k}]$ and $T_{\mathrm{rev}} \in [100, 500\text{k}]$, including finite-window `threshold_retaliator`.
- [`stage3_mechanisms_and_l1_audit.py`](stage3_mechanisms_and_l1_audit.py): Opponent memory-parameter sweep ($\alpha, \varepsilon, D, \gamma_{\mathrm{FP}}$) and $N=1{,}400$ audit showing unweighted $L_1$ policy distance fails to predict post-revert Q-loss.
- [`stage4_id_vs_decision_value.py`](stage4_id_vs_decision_value.py): Strictly black-box ($\mathrm{TV}_{\mathrm{LCB95}}^{\mathrm{BB}}$, zero $g_2$) LOO evaluation of probe identification vs. net E2E decision value.
- [`stage5_ablations_and_switch_audit.py`](stage5_ablations_and_switch_audit.py): Component ablations (`ablate_dist_order`, `ablate_revert_check`, `ablate_lcb_admit`, `ablate_horizon_guard`) and conditional behavioral switch audit.
- [`make_paper_assets.py`](make_paper_assets.py) & [`paper/main.pdf`](paper/main.pdf): Reproducible vector figures, LaTeX tables, and compiled manuscript.

## Reproduction

```bash
cd ~/Desktop/antigravity-1st-project/adaptive_intervention_benchmark
bash run_all_heavy.sh
bash run_stages2_to_5.sh
../paper1_pricing_audits/.venv/bin/python make_paper_assets.py
```
