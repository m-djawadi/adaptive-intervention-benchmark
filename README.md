# Adaptive Intervention Benchmark

**Central Research Question:** *How can an evaluator safely improve on a baseline policy $g_1$ when testing alternatives alters the counterparty's learned state, creating a history-dependent fallback?*

This repository is **fully standalone** (all core game environments, rival families, and statistical utilities are vendored in [`vendor/`](vendor/)) and includes exact finite-sample Clopper--Pearson distinguishability bounds, a common-random-numbers (CRN) paired counterfactual evaluator, a zero-oracle dev/test deployment pipeline, and carryover-aware conservative bandit baselines.

## Quick Start (Standalone Setup)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Fast end-to-end smoke test (~1 minute on CPU)
python gate1_verify_foundations.py --smoke
python rebuilt_a_paired_persistence.py --smoke
python rebuilt_b_deployable_stage4.py --smoke
python rebuilt_c_principled_cc_ucb.py --smoke
python rebuilt_d_theory_calibration.py --smoke
```

## Full Rebuilt Benchmark Suite

```bash
PYTHON_BIN=python bash run_rebuilt_benchmark.sh
python gate1_verify_foundations.py --systems 2000 --seeds 700-749 --mc-traj 100
python make_paper_assets.py
```

## Core Rebuilt Experiments & Modules

- [`rebuilt_a_paired_persistence.py`](rebuilt_a_paired_persistence.py): Paired CRN counterfactual persistence (`keep` null control = `0.0000`), constant-$\varepsilon=0.05$ Q-learning control (`q_const_eps005`), and passive-log on-path occupancy divergence audit.
- [`rebuilt_b_deployable_stage4.py`](rebuilt_b_deployable_stage4.py): Strictly zero-oracle dev/test end-to-end deployment protocol alongside oracle continuation ceilings and Bonferroni Clopper--Pearson $\mathrm{TV}_{\mathrm{LCB95}}^{\mathrm{CP}}$ bounds.
- [`rebuilt_c_principled_cc_ucb.py`](rebuilt_c_principled_cc_ucb.py): Dev-tuned Carryover-Aware Conservative UCB (`cc_ucb`) vs. `always_keep`, bug-fixed `seq_halving_b1000`, Garivier--Moulines `sw_ucb_true`, Wu et al. `conservative_ucb`, Haghtalab et al. `batched_min_reactive`, and Zheng et al. `bpr_plus` across seen and held-out unseen opponent families.
- [`rebuilt_d_theory_calibration.py`](rebuilt_d_theory_calibration.py): Non-vacuous Theorem 1 calibration on an exact 2-regime DP game and empirical recovery burden $\hat{\tau}_{\mathrm{eff}}$ across Calvano rival families.
- [`gate1_verify_foundations.py`](gate1_verify_foundations.py): Finite-system checks for Theorem 1 / Proposition 1 and observable Clopper--Pearson $\mathrm{TV}_{\mathrm{LCB95}}^{\mathrm{CP}}$ bounds.
- [`vendor/`](vendor/), [`benchmark_api.py`](benchmark_api.py), [`make_paper_assets.py`](make_paper_assets.py), [`paper/main.pdf`](paper/main.pdf), [`LICENSE`](LICENSE).
