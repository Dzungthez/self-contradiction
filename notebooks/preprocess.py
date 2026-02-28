"""
Preprocess hallucination data: extract question and final answer from pos_reasoning_paths_split.

Usage:
    python preprocess.py --input data_zhong/R1-7B/hallucination/MATH_task1.jsonl
    python preprocess.py --input data_zhong/R1-7B/hallucination/Science_task2.jsonl --output_dir data/
"""

import argparse
import json
import re
from pathlib import Path


def extract_answer(last_step: str) -> str | None:
    """Extract the answer from the last reasoning step via \\boxed{...}."""
    match = re.search(r"\\boxed\{(.+?)\}", last_step, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def preprocess(input_path: str, output_dir: str) -> None:
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / input_path.name

    records_out = []
    skipped = 0

    with open(input_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)

            question = d["question"]
            pos_paths = d["pos_reasoning_paths_split"]

            # take the first path; last element is the final step
            last_step = pos_paths[0][-1]
            answer = extract_answer(last_step)

            if answer is None:
                print(f"[WARN] line {i+1}: could not extract \\boxed answer, skipping.")
                skipped += 1
                continue

            records_out.append({"question": question, "final_answer": answer})

    with open(output_path, "w", encoding="utf-8") as f:
        for record in records_out:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved {len(records_out)} records to {output_path}  (skipped {skipped})")


def main():
    parser = argparse.ArgumentParser(description="Preprocess hallucination JSONL data.")
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input .jsonl file (e.g. data_zhong/R1-7B/hallucination/MATH_task1.jsonl)",
    )
    parser.add_argument(
        "--output_dir",
        default="data/",
        help="Directory to save the output file (default: data/)",
    )
    args = parser.parse_args()
    preprocess(args.input, args.output_dir)


if __name__ == "__main__":
    main()
