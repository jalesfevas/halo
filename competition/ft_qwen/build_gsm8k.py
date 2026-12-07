"""Build the GSM8K train/test JSONL files used by the White Circle offline-GRPO run.

Source: openai/gsm8k, main split (train 7,473 rows; test 1,319 rows).
Sample: random.Random(42).sample(range(n), k), sorted, so the files are deterministic.
"""
import json
import random

import pyarrow.parquet as pq

RAW = "gsm8k/_raw/main"
INSTRUCTION = "\n\nSolve the problem step by step and put your final numeric answer in \\boxed{}."
SIZES = {"train": 1000, "test": 500}


def build(split: str) -> list[dict]:
    table = pq.read_table(f"{RAW}/{split}-00000-of-00001.parquet").to_pylist()
    indices = sorted(random.Random(42).sample(range(len(table)), SIZES[split]))
    rows = []
    for i in indices:
        question = table[i]["question"]
        answer = table[i]["answer"].split("####")[-1].strip()
        rows.append({"prompt": [{"role": "user", "content": question + INSTRUCTION}], "answer": answer})
    return rows


if __name__ == "__main__":
    for split in ("train", "test"):
        rows = build(split)
        with open(f"gsm8k/{split}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(split, len(rows))
