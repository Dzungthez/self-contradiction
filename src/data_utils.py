"""JSONL I/O, sharding, and ID helpers."""

import json
from pathlib import Path


def load_questions(path: str) -> list[dict]:
    """Load a JSONL file and add sequential ``question_id`` to each record."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec["question_id"] = idx
            records.append(rec)
    return records


def save_jsonl(records: list[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def make_rollout_id(question_id: int, rollout_idx: int) -> str:
    """Create a composite ID like ``'3_7'``."""
    return f"{question_id}_{rollout_idx}"


def parse_rollout_id(rollout_id: str) -> tuple[int, int]:
    """Inverse of :func:`make_rollout_id`."""
    qid, ridx = rollout_id.split("_", 1)
    return int(qid), int(ridx)


def shard_data(data: list, num_shards: int, shard_id: int) -> list:
    """Return the slice of *data* belonging to *shard_id*."""
    return data[shard_id::num_shards]
