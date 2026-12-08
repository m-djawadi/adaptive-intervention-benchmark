# Adaptive Intervention Benchmark (Round 4 Full CPU + CUDA GPU Suite)

**Central Research Question:** *How can an evaluator safely improve upon an incumbent policy $g_1$ when testing alternatives alters a learning counterparty's internal state $\theta_t$, creating a history-dependent fallback and causing standard canary-and-rollback safeguards to fail?*

This repository is **fully standalone** (all core game environments, rival learners, and statistical utilities are vendored in [`vendor/`](vendor/)) and provides:
1. **Exact $2\times 2$ Counterfactual State-Restoration Factorials & Paired CRN Evaluation** (`0.00000000` null-control error across `150` fresh untouched converged Bertrand roots `1000-1149` $\times 40$ CRN pairs, `200` CUDA GPU continuous-state Deep RL markets `1000-1199`, and `3` independent multi-agent games),
2. **Operational Canary-and-Rollback Backfire & Rollback Approval Audits**, plus a **5-Fold Out-of-Fold Mahalanobis OOD Guard** and **5 Controlled Gate Ablations**,
3. **Equal 7-Point Grid Benchmark (`14` methods)** including repaired & oracle-$\mu_0$ Conservative UCB, game-theoretic safe-exploitation baselines (`safe_exploit_gift`, `fu_conservative_greedy`, `cert_restricted_resp`, `bpr_horizon_matched`), and our **Theorem 2 Bounded-Recovery Screener (`tau_safe_probe`)**,
4. **Batched PyTorch CUDA GPU Continuous-State Contextual Deep RL Market (`s_t in R^6`)** across **7 live neural architectures** (`frozen_mlp_eps005`, `online_dqn_replay`, `online_mlp_boltzmann`, `delayed_dqn_target`, and unseen `online_ppo_ac`, `online_double_dqn_const`, `neural_trigger_retaliator`),
5. **Reusable Matched-CRN Evaluation API** ([`benchmark_api.py`](benchmark_api.py): `evaluate_matched_crn`, `SEEN_OPPONENT_SPLIT`, `HELD_OUT_OPPONENT_SPLIT`).

---

## Quick Start (Standalone Setup & Fast Smoke Verification)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_vastai.txt

# Fast end-to-end smoke check across all 6 Round 4 modules (~1 minute on CPU)
python r4_a_mechanism_2x2_and_crn.py --smoke
python r4_b_rollback_audit_and_gate_controls.py --smoke
python r4_c_equal_footing_and_safe_exploit.py --smoke
python r4_d_bounded_recovery_theory_and_planner.py --smoke
python r4_e_deep_rl_gpu_domain.py --smoke
python r4_f_cross_benchmark_audit.py --smoke
```

## Full Heavy Round 4 CPU + CUDA GPU Suite

```bash
bash run_round4_vastai.sh
python make_paper_assets.py
```

## Round 4 Modules & Saved Results

- [`r4_shared.py`](r4_shared.py): Multi-core Calvano root loader with `.npz` caching, warm-started pre-$t=0$ equilibrium opponent initialization, empirical-Bernstein radii, break-even stationary prior $p_{\mathrm{stat}}^*$, and worst-family-first per-family summaries.
- [`r4_a_mechanism_2x2_and_crn.py`](r4_a_mechanism_2x2_and_crn.py) $\to$ [`results/r4_a_mechanism_2x2_and_crn.md`](results/r4_a_mechanism_2x2_and_crn.md): Exact $2\times 2$ state-restoration factorial ($s_B$ vs. $\theta_B$), warm vs. cold Fictitious Play drift control, $199\text{k}$-step CRN persistence (`150` fresh roots `1000-1149`, `40` CRN pairs/cell), and zero-$g_2$ observed occupancy audit.
- [`r4_b_rollback_audit_and_gate_controls.py`](r4_b_rollback_audit_and_gate_controls.py) $\to$ [`results/r4_b_rollback_audit_and_gate_controls.md`](results/r4_b_rollback_audit_and_gate_controls.md): $2{,}000$-step and dev-tuned canary-and-rollback backfire, 5-fold OOF 95% Mahalanobis OOD guard, 5 controlled gate ablations (including matched-offline-data gain regression), mixture-sampled Clopper--Pearson bounds, and rollback approval audit.
- [`r4_c_equal_footing_and_safe_exploit.py`](r4_c_equal_footing_and_safe_exploit.py) $\to$ [`results/r4_c_equal_footing_and_safe_exploit.md`](results/r4_c_equal_footing_and_safe_exploit.md): 7-point interior tuning grids across $14$ methods ($H \in \{20\text{k}, 50\text{k}, 100\text{k}, 200\text{k}\}$), repaired & oracle-$\mu_0$ Conservative UCB, safe-exploitation baselines, `tau_safe_probe`, and matched-risk Pareto frontier.
- [`r4_d_bounded_recovery_theory_and_planner.py`](r4_d_bounded_recovery_theory_and_planner.py) $\to$ [`results/r4_d_bounded_recovery_theory_and_planner.md`](results/r4_d_bounded_recovery_theory_and_planner.md): Full-$2^B$-history Theorem 1 DP ($\bar{d}_B^+ > 0$), $5{,}000$-system finite audit, $2{,}000$-policy randomized Proposition 2 check, Theorem 2 $(\kappa,\tau)$ safety screener vs. exact belief-MDP planner, Theorem 3 $\Omega(\tau)$ lower bound, misspecified-$\tau$ stress test, and out-of-sample Calvano carryover envelope.
- [`r4_e_deep_rl_gpu_domain.py`](r4_e_deep_rl_gpu_domain.py) $\to$ [`results/r4_e_deep_rl_gpu_domain.md`](results/r4_e_deep_rl_gpu_domain.md): Batched PyTorch CUDA GPU 6D continuous-state contextual market (`80` dev + `200` test markets, `6 -> 128 -> 128 -> 21` SiLU MLPs) across 7 live neural opponent architectures with $2\times 2$ weight/Adam/replay restoration.
- [`r4_f_cross_benchmark_audit.py`](r4_f_cross_benchmark_audit.py) $\to$ [`results/r4_f_cross_benchmark_audit.md`](results/r4_f_cross_benchmark_audit.md): Multi-environment rollback and top-1 decision-reversal benchmark across First-Price Sealed-Bid Auctions, Common-Pool Resource Congestion, and Cournot Strategic Substitutes (`150` fresh roots/game at $H=100{,}000$).
- [`make_paper_assets.py`](make_paper_assets.py) & [`paper/main.pdf`](paper/main.pdf): Programmatic generation of all vector PDF figures and LaTeX tables and compiled manuscript PDF.
