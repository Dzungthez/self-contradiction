#!/usr/bin/env python3
"""Step 4: Aggregate judgments with step data into final result JSONLs.

Produces two output files:
- results.jsonl: per-rollout summary with contradicting pairs
- contradiction_details.jsonl: lightweight lookup for individual contradictions
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.data_utils import load_jsonl, save_jsonl


def main():
    parser = argparse.ArgumentParser(description="Aggregate judgments into final results.")
    parser.add_argument("--steps_dir", default=config.STEPS_DIR)
    parser.add_argument("--judgments_dir", default=config.JUDGMENTS_DIR)
    parser.add_argument("--output_dir", default=config.RESULTS_DIR)
    args = parser.parse_args()

    # Load all steps
    steps_file = Path(args.steps_dir) / "steps_all.jsonl"
    all_rollouts = load_jsonl(str(steps_file))
    rollout_map = {r["rollout_id"]: r for r in all_rollouts}
    print(f"Loaded {len(all_rollouts)} rollouts")

    # Load all judgment shards
    judgment_dir = Path(args.judgments_dir)
    shard_files = sorted(judgment_dir.glob("judgments_shard*.jsonl"))
    all_judgments = []
    for sf in shard_files:
        all_judgments.extend(load_jsonl(str(sf)))
    print(f"Loaded {len(all_judgments)} judgments from {len(shard_files)} shard(s)")

    # Group contradictions by rollout_id
    contradictions_by_rollout: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for j in all_judgments:
        if j["judgment"] == "contradict":
            contradictions_by_rollout[j["rollout_id"]].append((j["step_i"], j["step_j"]))

    # Build main results
    results = []
    for rollout in all_rollouts:
        rid = rollout["rollout_id"]
        pairs = contradictions_by_rollout.get(rid, [])
        results.append({
            "rollout_id": rid,
            "question_id": rollout["question_id"],
            "rollout_idx": rollout["rollout_idx"],
            "question": rollout["question"],
            "final_answer": rollout["final_answer"],
            "steps": rollout["steps"],
            "answer": rollout["answer"],
            "score": rollout["score"],
            "contradicting_pairs": sorted(pairs),
            "num_contradictions": len(pairs),
        })

    # Build contradiction detail records
    details = []
    for j in all_judgments:
        if j["judgment"] != "contradict":
            continue
        rollout = rollout_map.get(j["rollout_id"])
        if rollout is None:
            continue
        steps = rollout["steps"]
        details.append({
            "rollout_id": j["rollout_id"],
            "step_i_idx": j["step_i"],
            "step_j_idx": j["step_j"],
            "step_i_text": steps[j["step_i"]] if j["step_i"] < len(steps) else "",
            "step_j_text": steps[j["step_j"]] if j["step_j"] < len(steps) else "",
            "judgment": "contradict",
        })

    out_dir = Path(args.output_dir)
    save_jsonl(results, str(out_dir / "results.jsonl"))
    save_jsonl(details, str(out_dir / "contradiction_details.jsonl"))

    # Print summary stats
    total = len(results)
    with_contra = sum(1 for r in results if r["num_contradictions"] > 0)
    correct = sum(1 for r in results if r["score"] == 1.0)
    incorrect = total - correct

    correct_with_contra = sum(1 for r in results if r["score"] == 1.0 and r["num_contradictions"] > 0)
    incorrect_with_contra = sum(1 for r in results if r["score"] == 0.0 and r["num_contradictions"] > 0)

    avg_contra = sum(r["num_contradictions"] for r in results) / total if total else 0
    avg_contra_correct = (
        sum(r["num_contradictions"] for r in results if r["score"] == 1.0) / correct
        if correct else 0
    )
    avg_contra_incorrect = (
        sum(r["num_contradictions"] for r in results if r["score"] == 0.0) / incorrect
        if incorrect else 0
    )

    print("\n" + "=" * 60)
    print("AGGREGATION SUMMARY")
    print("=" * 60)
    print(f"Total rollouts:              {total}")
    print(f"Rollouts with contradiction: {with_contra} ({100*with_contra/total:.1f}%)")
    print(f"Total contradiction pairs:   {len(details)}")
    print(f"Avg contradictions/rollout:  {avg_contra:.2f}")
    print(f"  Correct rollouts:          {correct} (avg {avg_contra_correct:.2f} contradictions)")
    print(f"  Incorrect rollouts:        {incorrect} (avg {avg_contra_incorrect:.2f} contradictions)")
    print(f"  Correct w/ contradiction:  {correct_with_contra}")
    print(f"  Incorrect w/ contradiction:{incorrect_with_contra}")
    print(f"\nResults: {out_dir / 'results.jsonl'}")
    print(f"Details: {out_dir / 'contradiction_details.jsonl'}")


if __name__ == "__main__":
    main()
