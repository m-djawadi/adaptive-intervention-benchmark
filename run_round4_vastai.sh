#!/usr/bin/env bash
# ==============================================================================
# Heavy Round 4 Vast.ai CPU + CUDA GPU Master Benchmark Suite
# ==============================================================================
# Usage on Vast.ai (PyTorch CUDA template recommended):
#   unzip adaptive_intervention_round4_vastai.zip
#   cd adaptive_intervention_benchmark
#   bash run_round4_vastai.sh
#
# Optional environment overrides:
#   WORKERS=32              # CPU worker processes (default: auto-detected nproc)
#   MODE=max                # "max" (heaviest GPU+CPU) or "standard"
# ==============================================================================
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p results

PY="${PYTHON_BIN:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
  PY="python"
fi

echo "=================================================================="
echo " [Setup] Inspecting Vast.ai Python, CPU Cores, and NVIDIA CUDA GPU"
echo "=================================================================="
"$PY" --version
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
fi

# Install lightweight scientific dependencies without clobbering preinstalled Vast.ai CUDA PyTorch
"$PY" -c "import numpy, scipy, numba, matplotlib" 2>/dev/null || {
  echo "[Setup] Installing numpy, scipy, numba, matplotlib..."
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install numpy scipy numba matplotlib
}

"$PY" -c "import torch; print('[Setup] PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())" 2>/dev/null || {
  echo "[Setup] PyTorch not found; installing PyTorch..."
  "$PY" -m pip install torch
}

WORKERS="${WORKERS:-$("$PY" -c "import os; print(max(1, min(os.cpu_count() or 8, 64)))")}"
MODE="${MODE:-max}"

# Avoid oversubscribing BLAS/OpenMP threads inside multi-process CPU workers
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "[Setup] Using WORKERS=${WORKERS} CPU processes | MODE=${MODE}"

LOG_FILE="results/round4_vastai_full.log"
: > "$LOG_FILE"

echo "==================================================================" | tee -a "$LOG_FILE"
echo " [Warmup] Pre-compiling Numba JIT caches on 1 worker (prevents multi-process cache races)" | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"
"$PY" r4_a_mechanism_2x2_and_crn.py --smoke >/dev/null
"$PY" r4_b_rollback_audit_and_gate_controls.py --smoke >/dev/null
"$PY" r4_c_equal_footing_and_safe_exploit.py --smoke >/dev/null
"$PY" r4_d_bounded_recovery_theory_and_planner.py --smoke >/dev/null
"$PY" r4_f_cross_benchmark_audit.py --smoke >/dev/null
echo "[Warmup] Numba JIT kernels compiled cleanly." | tee -a "$LOG_FILE"

if [ "$MODE" = "max" ]; then
  DEV_SEEDS="800-879"        # 80 converged dev roots
  TEST_SEEDS="1000-1149"     # 150 fresh untouched converged test roots!
  CRN_A=40                   # 40 paired CRN rollouts per cell in Exp A
  TRAJ_B=12                  # 12 paired CRN trajectories per cell in Exp B
  NEURAL_DEV="800-879"       # 80 pre-trained 2-agent MLP markets (dev)
  NEURAL_TEST="1000-1199"    # 200 fresh pre-trained 2-agent MLP markets (test, batched on GPU!)
  NEURAL_HDIM=128            # 2-layer 128-128 SiLU MLP
  NEURAL_PRETRAIN=25000      # 25,000 batched GPU pretraining steps
  NEURAL_HEVAL=20000         # 20,000 online Deep RL evaluation steps
  FINITE_SYS=5000            # 5,000 random non-stationary finite systems
else
  DEV_SEEDS="800-859"
  TEST_SEEDS="1000-1099"
  CRN_A=30
  TRAJ_B=8
  NEURAL_DEV="800-859"
  NEURAL_TEST="1000-1099"
  NEURAL_HDIM=96
  NEURAL_PRETRAIN=18000
  NEURAL_HEVAL=15000
  FINITE_SYS=2000
fi

T_START=$(date +%s)

echo "" | tee -a "$LOG_FILE"
echo "=== [Round 4 - Exp A] Exact 2x2 State-Restoration Factorial & Paired CRN (${TEST_SEEDS}, CRN=${CRN_A}) ===" | tee -a "$LOG_FILE"
"$PY" r4_a_mechanism_2x2_and_crn.py \
  --seeds "$TEST_SEEDS" \
  --mc-crn "$CRN_A" \
  --B 1000 \
  --workers "$WORKERS" | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "=== [Round 4 - Exp B] Canary-and-Rollback Backfire, Gate Controls & Approval Decision Audit ===" | tee -a "$LOG_FILE"
"$PY" r4_b_rollback_audit_and_gate_controls.py \
  --dev-seeds "$DEV_SEEDS" \
  --test-seeds "$TEST_SEEDS" \
  --H 200000 \
  --mc-traj "$TRAJ_B" \
  --workers "$WORKERS" | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "=== [Round 4 - Exp C] Repaired Equal-Footing 7-Point Grid Benchmark, Oracle-mu0 & Safe Exploitation ===" | tee -a "$LOG_FILE"
"$PY" r4_c_equal_footing_and_safe_exploit.py \
  --dev-seeds "$DEV_SEEDS" \
  --test-seeds "$TEST_SEEDS" \
  --workers "$WORKERS" | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "=== [Round 4 - Exp D] Positive Bounded-Recovery Theorem, Exact Planner & Misspecified-tau Stress Test ===" | tee -a "$LOG_FILE"
"$PY" r4_d_bounded_recovery_theory_and_planner.py \
  --dev-seeds "$DEV_SEEDS" \
  --test-seeds "$TEST_SEEDS" \
  --n-systems "$FINITE_SYS" \
  --workers "$WORKERS" | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "=== [Round 4 - Exp E] PyTorch CUDA GPU Continuous-State Deep RL Domain (DQN + Replay, PPO/AC, 2x2 Neural Weights) ===" | tee -a "$LOG_FILE"
# Re-enable multi-threading for PyTorch GPU/CPU tensor dispatcher
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" r4_e_deep_rl_gpu_domain.py \
  --dev-seeds "$NEURAL_DEV" \
  --test-seeds "$NEURAL_TEST" \
  --hidden-dim "$NEURAL_HDIM" \
  --pretrain-steps "$NEURAL_PRETRAIN" \
  --B-probe 300 \
  --H-eval "$NEURAL_HEVAL" \
  --device auto | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "=== [Round 4 - Exp F] Multi-Environment Independent Rollback Benchmark (First-Price Auction, Commons, Cournot) ===" | tee -a "$LOG_FILE"
"$PY" r4_f_cross_benchmark_audit.py \
  --test-seeds "$TEST_SEEDS" \
  --H 100000 \
  --workers "$WORKERS" | tee -a "$LOG_FILE"

T_END=$(date +%s)
ELAPSED=$((T_END - T_START))

echo "" | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"
echo " ALL ROUND 4 EXPERIMENTS (A-F) COMPLETED IN ${ELAPSED}s!" | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"

# Package lightweight results bundle (excluding internal _root_cache) for easy download back from Vast.ai
tar -czf round4_results_bundle.tar.gz \
  results/r4_a_mechanism_2x2_and_crn.json \
  results/r4_a_mechanism_2x2_and_crn.md \
  results/r4_b_rollback_audit_and_gate_controls.json \
  results/r4_b_rollback_audit_and_gate_controls.md \
  results/r4_c_equal_footing_and_safe_exploit.json \
  results/r4_c_equal_footing_and_safe_exploit.md \
  results/r4_d_bounded_recovery_theory_and_planner.json \
  results/r4_d_bounded_recovery_theory_and_planner.md \
  results/r4_e_deep_rl_gpu_domain.json \
  results/r4_e_deep_rl_gpu_domain.md \
  results/r4_f_cross_benchmark_audit.json \
  results/r4_f_cross_benchmark_audit.md \
  results/round4_vastai_full.log

echo "[Done] Packaged all Round 4 outputs -> $(pwd)/round4_results_bundle.tar.gz"
echo "Download 'round4_results_bundle.tar.gz' back to your Mac and share it in chat!"
