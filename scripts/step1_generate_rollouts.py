#!/usr/bin/env python3
"""Step 1: Generate multiple reasoning rollouts per question using vLLM.

GPU strategy: 4 instances x TP=2 (each on 2 GPUs) for 7B model.
Launch via run_pipeline.sh which sets CUDA_VISIBLE_DEVICES per shard.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vllm import LLM, SamplingParams

import config
from src.data_utils import load_questions, save_jsonl, make_rollout_id, shard_data


def build_prompt(question: str) -> str:
    """Wrap the question for DeepSeek-R1 generation."""
    return f"<|begin▁of▁sentence|><|User|>{question}<|Assistant|><think>\n"


def main():
    parser = argparse.ArgumentParser(description="Generate reasoning rollouts with vLLM.")
    parser.add_argument("--data_file", required=True, help="Input JSONL with questions.")
    parser.add_argument("--output_dir", default=config.ROLLOUT_DIR)
    parser.add_argument("--num_shards", type=int, default=config.ROLLOUT_NUM_SHARDS)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--n_rollouts", type=int, default=config.N_ROLLOUTS)
    parser.add_argument("--tensor_parallel_size", type=int, default=config.ROLLOUT_TP)
    parser.add_argument("--model", default=config.ROLLOUT_MODEL)
    args = parser.parse_args()

    questions = load_questions(args.data_file)
    shard = shard_data(questions, args.num_shards, args.shard_id)
    print(f"[Shard {args.shard_id}/{args.num_shards}] Processing {len(shard)} questions")

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_prefix_caching=True,
        max_model_len=config.ROLLOUT_MAX_TOKENS + 1024,
        trust_remote_code=True,
    )

    sampling_params = SamplingParams(
        n=args.n_rollouts,
        temperature=config.ROLLOUT_TEMPERATURE,
        top_p=config.ROLLOUT_TOP_P,
        top_k=config.ROLLOUT_TOP_K,
        max_tokens=config.ROLLOUT_MAX_TOKENS,
    )

    prompts = [build_prompt(q["question"]) for q in shard]

    outputs = llm.generate(prompts, sampling_params)

    records = []
    for question_data, request_output in zip(shard, outputs):
        qid = question_data["question_id"]
        for ridx, completion in enumerate(request_output.outputs):
            records.append({
                "rollout_id": make_rollout_id(qid, ridx),
                "question_id": qid,
                "rollout_idx": ridx,
                "question": question_data["question"],
                "final_answer": question_data["final_answer"],
                "generated_text": completion.text,
            })

    out_path = Path(args.output_dir) / f"rollouts_shard{args.shard_id}.jsonl"
    save_jsonl(records, str(out_path))
    print(f"[Shard {args.shard_id}] Saved {len(records)} rollouts to {out_path}")


if __name__ == "__main__":
    main()
