# Adaptive Intervention Benchmark

**Central Research Question:** *When can an evaluator safely improve on the status quo (`always_keep`) when the intervention changes the adaptive agent being evaluated?*

This project is a standalone successor/companion track to `paper1_pricing_audits/`, built around:
1. **General Information-Theoretic Theory (Le Cam / TV-Distinguishability vs. Bayes Decision Gap):**
   Replacing $D$-delay-specific bounds with a general trade-off connecting trajectory-level distinguishability $\mathrm{TV}_B(P_0, P_1)$, menu Bayes risk $\mathrm{VOI}_p(\mathcal{M})$ (including `keep` and compromise actions), probe cost, and unavoidable regret.
2. **Equal-Information Decision Benchmark:**
   Head-to-head comparison of `always_keep`, passive-log frozen optimization, distributionally robust mixture/minimax rules, budgeted commit-after-probe rules, and continuous online controllers (`online_sliding_ucb`, `online_exp3`, `online_q_relearner`).
3. **Independent Opponent Families & Cross-Domain Evaluation:**
   Tested against Fictitious Play, Logit Quantal-Response Equilibrium (QRE), WoLF-PHC, REINFORCE policy gradient, and delayed Q-learning across Bertrand Pricing, Cournot Quantities, and Contested Spatial Gridworlds.

## Scripts

- `exp1_distinguishability_frontier.py`: Monte Carlo trajectory TV-distinguishability $\mathrm{TV}_B(P_0, P_1)$, Le Cam lower bound $\mathrm{VOI}_p(\mathcal{M})(1 - \mathrm{TV}_B)$, and empirical regret frontier across all 6 opponent families and 8 budgets.
- `exp2_horizon_budget_phase_diagram.py`: Full $(H \times B \times p)$ phase diagram mapping the exact dominance regions of `always_keep`, `seq_halving`, `online_sliding_ucb`, and $\Pi_2$-aware selectors across $H \in [1\text{k}, 500\text{k}]$.
- `exp3_multi_domain_scaling.py`: Cross-domain benchmark across Bertrand Pricing, Cournot Quantities, and Contested Spatial Gridworld with independent adaptive opponents.
- `run_all_heavy.sh`: Launches all three heavy experiments sequentially (uses `../paper1_pricing_audits/.venv/bin/python`).

## Quick Smoke Test

```bash
cd ~/Desktop/antigravity-1st-project/adaptive_intervention_benchmark
../paper1_pricing_audits/.venv/bin/python exp1_distinguishability_frontier.py --smoke
../paper1_pricing_audits/.venv/bin/python exp2_horizon_budget_phase_diagram.py --smoke
../paper1_pricing_audits/.venv/bin/python exp3_multi_domain_scaling.py --smoke
```

## Full Heavy Run

```bash
cd ~/Desktop/antigravity-1st-project/adaptive_intervention_benchmark
bash run_all_heavy.sh
```
