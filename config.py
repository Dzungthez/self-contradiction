"""Shared constants for the self-contradiction detection pipeline."""

# ── Models ──────────────────────────────────────────────────────────────────
ROLLOUT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
JUDGE_MODEL = "Qwen/Qwen3-32B"

# ── Generation parameters (Step 1) ─────────────────────────────────────────
N_ROLLOUTS = 20
ROLLOUT_TEMPERATURE = 0.7
ROLLOUT_TOP_P = 0.9
ROLLOUT_TOP_K = 40
ROLLOUT_MAX_TOKENS = 16384

# ── Judge parameters (Step 3) ──────────────────────────────────────────────
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 64
JUDGE_WINDOW_SIZE = 2  # context window around step_i

# ── GPU layout ──────────────────────────────────────────────────────────────
# Step 1: 4 vLLM instances x TP=2 (7B model)
ROLLOUT_TP = 2
ROLLOUT_NUM_SHARDS = 4

# Step 3: 2 vLLM instances x TP=4 (27B model)
JUDGE_TP = 4
JUDGE_NUM_SHARDS = 2

# ── Paths ───────────────────────────────────────────────────────────────────
DATA_DIR = "data"
OUTPUT_DIR = "output"
ROLLOUT_DIR = f"{OUTPUT_DIR}/rollouts"
STEPS_DIR = f"{OUTPUT_DIR}/steps"
JUDGMENTS_DIR = f"{OUTPUT_DIR}/judgments"
RESULTS_DIR = f"{OUTPUT_DIR}/results"
VIZ_DIR = f"{OUTPUT_DIR}/visualizations"
