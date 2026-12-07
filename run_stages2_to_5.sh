#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PY="../paper1_pricing_audits/.venv/bin/python"

echo "=== [Stage 2] Matched Counterfactual Fallback Loss & Recovery Sweep ==="
"$PY" stage2_matched_fallback_recovery.py --seeds 700-749

echo "=== [Stage 3] Opponent Memory Sweep & L1 Policy-Distance Audit ==="
"$PY" stage3_mechanisms_and_l1_audit.py --seeds 700-749

echo "=== [Stage 4] Opponent Identification vs. Decision-Value Frontier ==="
"$PY" stage4_id_vs_decision_value.py --seeds 700-749 --mc-traj 60

echo "=== [Stage 5] PerturbationAwareSafeUCB Ablations & Conditional Switch Audit ==="
"$PY" stage5_ablations_and_switch_audit.py --seeds 700-799

echo "=== STAGES 2-5 COMPLETE ==="
