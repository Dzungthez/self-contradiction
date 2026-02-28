#!/usr/bin/env python3
"""Step 3: Judge contradictions between step pairs using vLLM.

GPU strategy: 2 instances x TP=4 (each on 4 GPUs) for 27B model.
Launch via run_pipeline.sh which sets CUDA_VISIBLE_DEVICES per shard.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vllm import LLM, SamplingParams

import config
from src.data_utils import load_jsonl, save_jsonl, shard_data
from src.judge_prompt import SYSTEM_PROMPT, build_judge_prompt


VALID_LABELS = {"contradict", "support", "irrelevant"}


def parse_judgment(raw: str) -> str:
    """Extract the first valid label word from the judge output."""
    raw_lower = raw.strip().lower()
    for label in VALID_LABELS:
        if re.search(r'\b' + label + r'\b', raw_lower):
            return label
    return "irrelevant"  # default fallback


def main():
    parser = argparse.ArgumentParser(description="Judge step-pair contradictions with vLLM.")
    parser.add_argument("--input_dir", default=config.STEPS_DIR)
    parser.add_argument("--output_dir", default=config.JUDGMENTS_DIR)
    parser.add_argument("--num_shards", type=int, default=config.JUDGE_NUM_SHARDS)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--tensor_parallel_size", type=int, default=config.JUDGE_TP)
    parser.add_argument("--model", default=config.JUDGE_MODEL)
    parser.add_argument("--window_size", type=int, default=config.JUDGE_WINDOW_SIZE)
    args = parser.parse_args()

    steps_file = Path(args.input_dir) / "steps_all.jsonl"
    all_rollouts = load_jsonl(str(steps_file))
    shard = shard_data(all_rollouts, args.num_shards, args.shard_id)
    print(f"[Shard {args.shard_id}/{args.num_shards}] Judging {len(shard)} rollouts")

    # Build all (rollout, i, j) prompts
    prompt_items = []  # (rollout_id, step_i, step_j, prompt_text)
    for rec in shard:
        steps = rec["steps"]
        n = len(steps)
        if n < 2:
            continue
        for i in range(n):
            for j in range(i + 1, n):
                prompt_text = build_judge_prompt(
                    question=rec["question"],
                    steps=steps,
                    step_i=i,
                    step_j=j,
                    window_size=args.window_size,
                )
                prompt_items.append((rec["rollout_id"], i, j, prompt_text))

    if not prompt_items:
        print("No step pairs to judge.")
        return

    print(f"Total step pairs to judge: {len(prompt_items)}")

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=4096,
        trust_remote_code=True,
    )

    sampling_params = SamplingParams(
        temperature=config.JUDGE_TEMPERATURE,
        max_tokens=config.JUDGE_MAX_TOKENS,
    )

    # Build conversations for chat-style model
    conversations = []
    for _, _, _, prompt_text in prompt_items:
        conversations.append([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ])

    outputs = llm.chat(conversations, sampling_params)

    records = []
    for (rollout_id, si, sj, _), output in zip(prompt_items, outputs):
        raw = output.outputs[0].text
        label = parse_judgment(raw)
        records.append({
            "rollout_id": rollout_id,
            "step_i": si,
            "step_j": sj,
            "judgment": label,
            "judge_raw_output": raw.strip(),
        })

    out_path = Path(args.output_dir) / f"judgments_shard{args.shard_id}.jsonl"
    save_jsonl(records, str(out_path))

    n_contra = sum(1 for r in records if r["judgment"] == "contradict")
    print(f"[Shard {args.shard_id}] Saved {len(records)} judgments to {out_path}")
    print(f"  Contradictions: {n_contra}, Support: {sum(1 for r in records if r['judgment'] == 'support')}, "
          f"Irrelevant: {sum(1 for r in records if r['judgment'] == 'irrelevant')}")


if __name__ == "__main__":
    main()
