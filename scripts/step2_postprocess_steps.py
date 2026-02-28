#!/usr/bin/env python3
"""Step 2: Post-process rollouts — segment into steps, extract answers, score.

CPU-only. Reads all rollout shard files, applies step segmentation,
extracts predicted answers, and compares against ground truth.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.data_utils import load_jsonl, save_jsonl
from src.step_segmentation import segment_steps
from src.answer_utils import extract_answer_from_rollout, compare_answers


def main():
    parser = argparse.ArgumentParser(description="Postprocess rollouts into steps.")
    parser.add_argument("--input_dir", default=config.ROLLOUT_DIR)
    parser.add_argument("--output_dir", default=config.STEPS_DIR)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    shard_files = sorted(input_dir.glob("rollouts_shard*.jsonl"))
    if not shard_files:
        print(f"No rollout shard files found in {input_dir}")
        return

    all_records = []
    for sf in shard_files:
        all_records.extend(load_jsonl(str(sf)))
    print(f"Loaded {len(all_records)} rollouts from {len(shard_files)} shard(s)")

    processed = []
    for rec in all_records:
        text = rec["generated_text"]

        # Segment into reasoning steps
        steps = segment_steps(text)

        # Extract predicted answer
        answer = extract_answer_from_rollout(text)

        # Score against ground truth
        score = 1.0 if compare_answers(answer, rec["final_answer"]) else 0.0

        processed.append({
            "rollout_id": rec["rollout_id"],
            "question_id": rec["question_id"],
            "rollout_idx": rec["rollout_idx"],
            "question": rec["question"],
            "final_answer": rec["final_answer"],
            "generated_text": rec["generated_text"],
            "steps": steps,
            "answer": answer,
            "score": score,
        })

    out_path = Path(args.output_dir) / "steps_all.jsonl"
    save_jsonl(processed, str(out_path))

    correct = sum(1 for r in processed if r["score"] == 1.0)
    print(f"Saved {len(processed)} processed rollouts to {out_path}")
    print(f"Accuracy: {correct}/{len(processed)} ({100*correct/len(processed):.1f}%)")
    print(f"Avg steps per rollout: {sum(len(r['steps']) for r in processed)/len(processed):.1f}")


if __name__ == "__main__":
    main()
