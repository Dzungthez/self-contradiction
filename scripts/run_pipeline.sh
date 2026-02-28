#!/usr/bin/env bash
# End-to-end self-contradiction detection pipeline.
#
# Usage:
#   bash scripts/run_pipeline.sh <DATA_FILE> [NUM_GPUS]
#
# Examples:
#   bash scripts/run_pipeline.sh data/MATH_task1.jsonl        # auto-detect GPUs
#   bash scripts/run_pipeline.sh data/MATH_task1.jsonl 8      # use 8 GPUs
#   bash scripts/run_pipeline.sh data/MATH_task1.jsonl 4      # use 4 GPUs
#   bash scripts/run_pipeline.sh data/MATH_task1.jsonl 2      # use 2 GPUs

set -euo pipefail

DATA_FILE="${1:?Usage: bash scripts/run_pipeline.sh <DATA_FILE> [NUM_GPUS]}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# ── GPU detection ──────────────────────────────────────────────────────────
if [ -n "${2:-}" ]; then
    NUM_GPUS="$2"
else
    NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 1)
fi

# Step 1 config: 7B model, TP=2 per instance
ROLLOUT_TP=2
ROLLOUT_SHARDS=$((NUM_GPUS / ROLLOUT_TP))
if [ "$ROLLOUT_SHARDS" -lt 1 ]; then
    ROLLOUT_SHARDS=1
    ROLLOUT_TP=$NUM_GPUS
fi

# Step 3 config: 27B model, TP=4 per instance (min 4 GPUs, else use all)
if [ "$NUM_GPUS" -ge 4 ]; then
    JUDGE_TP=4
else
    JUDGE_TP=$NUM_GPUS
fi
JUDGE_SHARDS=$((NUM_GPUS / JUDGE_TP))
if [ "$JUDGE_SHARDS" -lt 1 ]; then
    JUDGE_SHARDS=1
fi

echo "============================================================"
echo "Self-Contradiction Detection Pipeline"
echo "Data file:   $DATA_FILE"
echo "GPUs:        $NUM_GPUS"
echo "Step1:       $ROLLOUT_SHARDS shard(s) x TP=$ROLLOUT_TP"
echo "Step3:       $JUDGE_SHARDS shard(s) x TP=$JUDGE_TP"
echo "Start time:  $(date)"
echo "============================================================"

# ── Helper: ask to skip or rerun a step ────────────────────────────────────
# Usage: check_output <step_name> <glob_pattern> <description>
# Returns 0 if step should run, 1 if skip.
check_output() {
    local step_name="$1"
    local check_pattern="$2"
    local description="$3"

    local found
    found=$(find $check_pattern 2>/dev/null | head -1)

    if [ -n "$found" ]; then
        echo ""
        echo "[${step_name}] Output already exists: ${description}"
        if [ -t 0 ]; then
            # Interactive terminal — ask the user
            read -rp "  Rerun ${step_name}? [y/N] " answer
            case "$answer" in
                [yY]|[yY][eE][sS]) return 0 ;;
                *) echo "  Skipping ${step_name}."; return 1 ;;
            esac
        else
            # Non-interactive — skip automatically
            echo "  Non-interactive mode, skipping ${step_name}."
            return 1
        fi
    fi
    return 0
}

# ── Helper: build CUDA_VISIBLE_DEVICES string for a shard ─────────────────
# Usage: gpu_range <tp_size> <shard_id>
gpu_range() {
    local tp="$1"
    local shard="$2"
    local start=$((shard * tp))
    local devices=""
    for ((g = start; g < start + tp; g++)); do
        if [ -n "$devices" ]; then devices="${devices},"; fi
        devices="${devices}${g}"
    done
    echo "$devices"
}

# ── Step 1: Generate rollouts ─────────────────────────────────────────────
if check_output "Step 1" "output/rollouts/rollouts_shard*.jsonl" "rollout shard files"; then
    echo ""
    echo "[Step 1] Generating rollouts (${ROLLOUT_SHARDS} shard(s), TP=${ROLLOUT_TP})..."

    PIDS=()
    for ((s = 0; s < ROLLOUT_SHARDS; s++)); do
        devs=$(gpu_range "$ROLLOUT_TP" "$s")
        echo "  Shard $s on GPUs: $devs"
        CUDA_VISIBLE_DEVICES="$devs" python scripts/step1_generate_rollouts.py \
            --data_file "$DATA_FILE" \
            --num_shards "$ROLLOUT_SHARDS" \
            --shard_id "$s" \
            --tensor_parallel_size "$ROLLOUT_TP" &
        PIDS+=($!)
    done

    echo "Waiting for rollout generation (PIDs: ${PIDS[*]})..."
    for pid in "${PIDS[@]}"; do wait "$pid"; done
    echo "[Step 1] Done."
fi

# ── Step 2: Postprocess steps (CPU) ───────────────────────────────────────
if check_output "Step 2" "output/steps/steps_all.jsonl" "steps_all.jsonl"; then
    echo ""
    echo "[Step 2] Postprocessing: segmenting steps, extracting answers..."
    python scripts/step2_postprocess_steps.py
    echo "[Step 2] Done."
fi

# ── Step 3: Judge contradictions ──────────────────────────────────────────
if check_output "Step 3" "output/judgments/judgments_shard*.jsonl" "judgment shard files"; then
    echo ""
    echo "[Step 3] Judging contradictions (${JUDGE_SHARDS} shard(s), TP=${JUDGE_TP})..."

    PIDS=()
    for ((s = 0; s < JUDGE_SHARDS; s++)); do
        devs=$(gpu_range "$JUDGE_TP" "$s")
        echo "  Shard $s on GPUs: $devs"
        CUDA_VISIBLE_DEVICES="$devs" python scripts/step3_judge_contradictions.py \
            --num_shards "$JUDGE_SHARDS" \
            --shard_id "$s" \
            --tensor_parallel_size "$JUDGE_TP" &
        PIDS+=($!)
    done

    echo "Waiting for judgment (PIDs: ${PIDS[*]})..."
    for pid in "${PIDS[@]}"; do wait "$pid"; done
    echo "[Step 3] Done."
fi

# ── Step 4: Aggregate (CPU) ───────────────────────────────────────────────
if check_output "Step 4" "output/results/results.jsonl" "results.jsonl"; then
    echo ""
    echo "[Step 4] Aggregating results..."
    python scripts/step4_aggregate_output.py
    echo "[Step 4] Done."
fi

# ── Step 5: Visualize (CPU) ──────────────────────────────────────────────
if check_output "Step 5" "output/visualizations/*.pdf" "visualization PDFs"; then
    echo ""
    echo "[Step 5] Generating visualizations..."
    python scripts/step5_visualize.py
    echo "[Step 5] Done."
fi

echo ""
echo "============================================================"
echo "Pipeline complete at $(date)"
echo "Results:        output/results/"
echo "Visualizations: output/visualizations/"
echo "============================================================"
