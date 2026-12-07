#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PY="${PYTHON_BIN:-../paper1_pricing_audits/.venv/bin/python}"
if ! command -v "$PY" >/dev/null 2>&1 && [ ! -x "$PY" ]; then
  PY="python3"
fi

echo "=== [Rebuilt A - Round 3] Paired CRN Persistence, Row-Forgetting FP & Zero-g2 Occupancy (Seeds 900-949) ==="
"$PY" rebuilt_a_paired_persistence.py --seeds 900-949 --mc-crn 20

echo "=== [Rebuilt B - Round 3] Offline-Trained Test-Time Black-Box Probing, Per-Regime Harm & Unseen Q (Test 900-949) ==="
"$PY" rebuilt_b_deployable_stage4.py --dev-seeds 800-839 --test-seeds 900-949 --mc-traj 12

echo "=== [Rebuilt C - Round 3] Equal-Footing Tuned Baselines, True BPR+, & Gated Probe-Exploit (Test 900-959) ==="
"$PY" rebuilt_c_principled_cc_ucb.py --dev-seeds 800-829 --test-seeds 900-959

echo "=== [Rebuilt D - Round 3] Full-2^B-History Calibration (d+ > 0), Impossibility & Out-of-Sample tau (Test 900-929) ==="
"$PY" rebuilt_d_theory_calibration.py --dev-seeds 800-819 --test-seeds 900-929

echo "=== ROUND 3 BENCHMARK SUITE COMPLETE ==="
