# Adaptive Intervention Benchmark

**Central Research Question:** *How can an evaluator safely improve on a baseline policy $g_1$ when testing alternatives alters the counterparty's learned state, creating a history-dependent fallback?*

This repository is **fully standalone** (all core game environments, rival families, and statistical utilities are vendored in [`vendor/`](vendor/)) and includes exact finite-sample Clopper--Pearson distinguishability bounds, a common-random-numbers (CRN) paired counterfactual evaluator on untouched converged test roots (`900-959`), an offline-trained zero-oracle deployment pipeline, and equal-footing carryover-aware and adaptive bandit baselines.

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

## Full Rebuilt Benchmark Suite (Round 3 Fresh Test Roots `900-959`)

```bash
PYTHON_BIN=python bash run_rebuilt_benchmark.sh
python gate1_verify_foundations.py --systems 2000 --seeds 900-949 --mc-traj 100
python make_paper_assets.py
```

## Core Rebuilt Experiments & Modules

- [`rebuilt_a_paired_persistence.py`](rebuilt_a_paired_persistence.py): Paired CRN counterfactual persistence (`keep` null control = `0.0000` on fresh roots `900-949`), natural `always_keep` drift audit, row-forgetting Fictitious Play (`0.99` row decay), constant-$\varepsilon=0.05$ Q-learning control (`q_const_eps005`), and strictly zero-$g_2$ observed-history state occupancy divergence audit.
- [`rebuilt_b_deployable_stage4.py`](rebuilt_b_deployable_stage4.py): Offline simulator training (`dev 800-839`) and test-time black-box probing (`test 900-949`), reporting root-clustered $\mathrm{TV}$, 1-draw-per-root independent Clopper--Pearson $\mathrm{TV}_{\mathrm{LCB95}}^{\mathrm{indep}}$, per-regime Stationary vs. Adaptive gains/harm, and zero-shot transfer to held-out `q_const_eps005`.
- [`rebuilt_c_principled_cc_ucb.py`](rebuilt_c_principled_cc_ucb.py): Equal 4-configuration dev tuning (`dev 800-829`) evaluated on 60 fresh test roots (`900-959`) across 6 seen and 3 held-out unseen opponent families (`q_const_eps005`, `reinforce_pg`, `threshold_retaliator_stoch`), comparing `always_keep`, `gated_probe_exploit`, `gaussian_bayes_ucb`, opponent-type `bpr_true`, `seq_halving_tuned`, `sw_ucb_tuned`, `conservative_ucb_tuned`, `batched_elim_tuned`, and `cc_ucb` plus carryover-charge ablations (`cc_ucb_no_charge`, `probe_revert_only`).
- [`rebuilt_d_theory_calibration.py`](rebuilt_d_theory_calibration.py): Exact full-$2^B$-history Theorem 1 calibration across $B \in \{1,\dots,8\}$ with strictly positive $\bar{d}_B^+ > 0$, constructive short-check impossibility verification (`TV_{B+W} = 0`), and non-circular out-of-sample recovery time $\hat{\tau}_{\mathrm{fit}}$ (`dev 800-819` -> `test 900-929`).
- [`gate1_verify_foundations.py`](gate1_verify_foundations.py): Finite-system checks for Theorem 1 / Proposition 1 and observable Clopper--Pearson $\mathrm{TV}_{\mathrm{LCB95}}^{\mathrm{CP}}$ bounds.
- [`vendor/`](vendor/), [`benchmark_api.py`](benchmark_api.py), [`make_paper_assets.py`](make_paper_assets.py), [`paper/main.pdf`](paper/main.pdf), [`LICENSE`](LICENSE).
