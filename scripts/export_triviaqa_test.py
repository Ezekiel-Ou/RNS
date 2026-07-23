"""Export a deterministic subset of the local TriviaQA test split to JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_from_disk


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path("data/trivia_qa/rc_nocontext"),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("dataset/trivia_qa_validation_2000.jsonl"),
    )
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--num-samples", type=int, default=2000)
    args = parser.parse_args()

    dataset = load_from_disk(str(args.dataset_path))[args.split]
    if not 0 < args.num_samples <= len(dataset):
        raise ValueError(f"num_samples must be in [1, {len(dataset)}]")

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as output_file:
        for row in dataset.select(range(args.num_samples)):
            record = {
                "id": row["question_id"],
                "question": row["question"],
                "answer": row["answer"]["value"],
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Exported {args.num_samples} samples to {args.output_path}")


if __name__ == "__main__":
    main()
