#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PY="../paper1_pricing_audits/.venv/bin/python"

echo "=== [1/3] Experiment 1: Le Cam TV-Distinguishability Frontier (200 seeds, 64 MC traj) ==="
"$PY" exp1_distinguishability_frontier.py --seeds 700-899 --mc-traj 64 --horizon 200000

echo "=== [2/3] Experiment 2: Full (H x B x p) Phase Diagram (200 seeds, up to H=500k) ==="
"$PY" exp2_horizon_budget_phase_diagram.py --seeds 700-899

echo "=== [3/3] Experiment 3: Cross-Domain Generalization (60 roots/domain) ==="
"$PY" exp3_multi_domain_scaling.py --roots 60

echo "=== ALL HEAVY EXPERIMENTS COMPLETE ==="
