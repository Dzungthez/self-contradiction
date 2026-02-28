#!/usr/bin/env bash
# End-to-end self-contradiction detection pipeline.
#
# Usage:
#   bash scripts/run_pipeline.sh <DATA_FILE>
#
# Example:
#   bash scripts/run_pipeline.sh data/MATH_task1.jsonl

set -euo pipefail

DATA_FILE="${1:?Usage: bash scripts/run_pipeline.sh <DATA_FILE>}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "============================================================"
echo "Self-Contradiction Detection Pipeline"
echo "Data file: $DATA_FILE"
echo "Start time: $(date)"
echo "============================================================"

# ── Step 1: Generate rollouts (4 shards x TP=2) ───────────────────────────
echo ""
echo "[Step 1] Generating rollouts (4 parallel shards, TP=2)..."

CUDA_VISIBLE_DEVICES=0,1 python scripts/step1_generate_rollouts.py \
    --data_file "$DATA_FILE" --num_shards 4 --shard_id 0 --tensor_parallel_size 2 &
PID0=$!

CUDA_VISIBLE_DEVICES=2,3 python scripts/step1_generate_rollouts.py \
    --data_file "$DATA_FILE" --num_shards 4 --shard_id 1 --tensor_parallel_size 2 &
PID1=$!

CUDA_VISIBLE_DEVICES=4,5 python scripts/step1_generate_rollouts.py \
    --data_file "$DATA_FILE" --num_shards 4 --shard_id 2 --tensor_parallel_size 2 &
PID2=$!

CUDA_VISIBLE_DEVICES=6,7 python scripts/step1_generate_rollouts.py \
    --data_file "$DATA_FILE" --num_shards 4 --shard_id 3 --tensor_parallel_size 2 &
PID3=$!

echo "Waiting for rollout generation (PIDs: $PID0 $PID1 $PID2 $PID3)..."
wait $PID0 $PID1 $PID2 $PID3
echo "[Step 1] Done."

# ── Step 2: Postprocess steps (CPU) ───────────────────────────────────────
echo ""
echo "[Step 2] Postprocessing: segmenting steps, extracting answers..."
python scripts/step2_postprocess_steps.py
echo "[Step 2] Done."

# ── Step 3: Judge contradictions (2 shards x TP=4) ────────────────────────
echo ""
echo "[Step 3] Judging contradictions (2 parallel shards, TP=4)..."

CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/step3_judge_contradictions.py \
    --num_shards 2 --shard_id 0 --tensor_parallel_size 4 &
PID_J0=$!

CUDA_VISIBLE_DEVICES=4,5,6,7 python scripts/step3_judge_contradictions.py \
    --num_shards 2 --shard_id 1 --tensor_parallel_size 4 &
PID_J1=$!

echo "Waiting for judgment (PIDs: $PID_J0 $PID_J1)..."
wait $PID_J0 $PID_J1
echo "[Step 3] Done."

# ── Step 4: Aggregate (CPU) ───────────────────────────────────────────────
echo ""
echo "[Step 4] Aggregating results..."
python scripts/step4_aggregate_output.py
echo "[Step 4] Done."

# ── Step 5: Visualize (CPU) ───────────────────────────────────────────────
echo ""
echo "[Step 5] Generating visualizations..."
python scripts/step5_visualize.py
echo "[Step 5] Done."

echo ""
echo "============================================================"
echo "Pipeline complete at $(date)"
echo "Results: output/results/"
echo "Visualizations: output/visualizations/"
echo "============================================================"
