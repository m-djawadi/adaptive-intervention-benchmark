#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PY="../paper1_pricing_audits/.venv/bin/python"

echo "=== [1/4] Experiment 1 (Corrected): Held-Out TV Lower Bound & Exact Continuation Checks ==="
"$PY" exp1_distinguishability_frontier.py --seeds 700-799 --mc-traj 64 --horizon 200000

echo "=== [2/4] Experiment 3 (Converged 1M-Step): Cross-Domain Generalization & Safety Metrics ==="
"$PY" exp3_multi_domain_scaling.py --roots 100

echo "=== [3/4] Experiment 5: Information vs. Perturbation Pareto Frontier & PerturbationAwareSafeUCB ==="
"$PY" exp5_info_vs_perturbation.py --seeds 700-799 --mc-traj 40

echo "=== ALL UPDATED HEAVY EXPERIMENTS COMPLETE ==="
