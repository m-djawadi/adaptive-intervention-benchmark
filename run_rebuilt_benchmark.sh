#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PY="${PYTHON_BIN:-../paper1_pricing_audits/.venv/bin/python}"
if ! command -v "$PY" >/dev/null 2>&1 && [ ! -x "$PY" ]; then
  PY="python3"
fi

echo "=== [Rebuilt A] Paired CRN Persistence, Constant-Eps Control & Occupancy Audit ==="
"$PY" rebuilt_a_paired_persistence.py --seeds 700-749 --mc-crn 20

echo "=== [Rebuilt B] Deployable Zero-Oracle Stage 4 vs. Oracle Ceiling ==="
"$PY" rebuilt_b_deployable_stage4.py --dev-seeds 800-839 --test-seeds 700-749 --mc-traj 16

echo "=== [Rebuilt C] Principled CC-UCB vs. Conservative/Batched/BPR+/SW-UCB (Seen + Held-Out) ==="
"$PY" rebuilt_c_principled_cc_ucb.py --dev-seeds 800-829 --test-seeds 700-759

echo "=== [Rebuilt D] Theorem 1 Non-Vacuousness Calibration & Recovery-Time tau Scaling ==="
"$PY" rebuilt_d_theory_calibration.py --seeds 700-729

echo "=== REBUILT BENCHMARK SUITE COMPLETE ==="
