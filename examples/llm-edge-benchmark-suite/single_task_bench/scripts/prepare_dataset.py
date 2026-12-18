#!/usr/bin/env python3
# Copyright 2026 The KubeEdge Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare sample JSONL data for the llm-edge-benchmark-suite single_task_bench example."""

import argparse
import json
from pathlib import Path

SAMPLE_ROWS = [
    {
        "question": (
            "Which of the following numbers is the smallest prime number?\n"
            "A. 0\nB. 1\nC. 2\nD. 4"
        ),
        "answer": "C",
    },
    {
        "question": "What is the capital of France?\nA. Berlin\nB. Madrid\nC. Paris\nD. Rome",
        "answer": "C",
    },
    {
        "question": "What is 2 + 2?\nA. 3\nB. 4\nC. 5\nD. 6",
        "answer": "B",
    },
]


def main():
    """Write sample Q&A JSONL records to the configured output path."""
    parser = argparse.ArgumentParser(
        description="Generate sample JSONL dataset for single_task_bench."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./dataset/data.jsonl"),
        help="Output JSONL file path (default: ./dataset/data.jsonl).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        print(f"Dataset already exists at {args.output}; pass --overwrite to replace it.")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in SAMPLE_ROWS:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(SAMPLE_ROWS)} samples to {args.output}")


if __name__ == "__main__":
    main()
