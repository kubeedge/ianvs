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

"""Prepare the GovAff dataset for the government benchmark.

Downloads the dataset with kagglehub (anonymous download, no Kaggle
account needed) and normalizes it into the schema that
sedna's JSONMetaDataParse expects:

    test_data/metadata.json   dataset metadata, consumed via test_data_info
    test_data/data.jsonl      one JSON object per line with the keys
                              "query", "response", "level_3_dim", "level_4_dim"
                              ("prompt", "explanation", "judge_prompt" optional)
    train_data/data.jsonl     empty; this benchmark does not train

The raw objective split uses a different schema
("question", "options", "answer"), so it is rewritten: the options list
is rendered into the query text and the answer letter becomes the
response. The subjective split already matches the expected schema and
is copied through.

Run from the repository root:

    python examples/government/singletask_learning_bench/scripts/prepare_dataset.py

For a quick smoke test with fewer rows:

    python examples/government/singletask_learning_bench/scripts/prepare_dataset.py --smoke 5
"""

import argparse
import json
import os
import shutil

KAGGLE_DATASET = "kubeedgeianvs/the-government-affairs-dataset-govaff"
OBJECTIVE_SOURCE = os.path.join("government", "multi-choice questions")
SUBJECTIVE_SOURCE = os.path.join("government", "subjective questions")
ANSWER_INSTRUCTION = "\n请直接回答正确选项的字母。"


def render_options(options):
    letters = ["A", "B", "C", "D"]
    return "\n".join(f"{letters[i]}. {option}" for i, option in enumerate(options))


def normalize_objective(rows):
    normalized = []
    for row in rows:
        question = row["question"].strip()
        query = question + "\n" + render_options(row["options"]) + ANSWER_INSTRUCTION
        normalized.append({
            "query": query,
            "response": row["answer"].strip(),
            "level_3_dim": "Q&A",
            "level_4_dim": "government",
        })
    return normalized


def normalize_subjective(rows):
    normalized = []
    for row in rows:
        for key in ("query", "response", "level_3_dim", "level_4_dim"):
            if key not in row:
                raise ValueError(f"subjective row misses the required key {key!r}: {str(row)[:120]}")
        normalized.append(row)
    return normalized


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_split(source_dir, target_dir, normalize, smoke, empty_train=True):
    rows = normalize(read_jsonl(os.path.join(source_dir, "data.jsonl")))
    if smoke:
        rows = rows[:smoke]
    test_dir = os.path.join(target_dir, "test_data")
    write_jsonl(os.path.join(test_dir, "data.jsonl"), rows)
    shutil.copyfile(os.path.join(source_dir, "metadata.json"),
                    os.path.join(test_dir, "metadata.json"))
    train_file = os.path.join(target_dir, "train_data", "data.jsonl")
    if empty_train:
        write_jsonl(train_file, [])
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", type=int, default=0,
                        help="keep only this many rows per split, for a fast smoke run")
    parser.add_argument("--output", default="./dataset/government",
                        help="output directory (default: ./dataset/government)")
    parser.add_argument("--source", default="",
                        help="use an already downloaded dataset directory instead of kagglehub")
    args = parser.parse_args()

    if args.source:
        source_root = args.source
    else:
        try:
            import kagglehub
        except ImportError as err:
            raise SystemExit(
                "kagglehub is not installed; run: pip install kagglehub\n"
                "or pass --source with an already downloaded copy of the dataset."
            ) from err
        print(f"downloading {KAGGLE_DATASET} with kagglehub ...")
        source_root = kagglehub.dataset_download(KAGGLE_DATASET)

    counts = {}
    for split, source_subdir, normalize in (
        ("objective", OBJECTIVE_SOURCE, normalize_objective),
        ("subjective", SUBJECTIVE_SOURCE, normalize_subjective),
    ):
        source_dir = os.path.join(source_root, source_subdir)
        if not os.path.isdir(source_dir):
            raise SystemExit(f"dataset directory not found: {source_dir}")
        count = write_split(source_dir, os.path.join(args.output, split),
                            normalize, args.smoke)
        counts[split] = count
        print(f"{split}: wrote {count} test rows to {os.path.join(args.output, split)}")

    print("done. train_data/data.jsonl is empty on purpose: "
          "this benchmark does not train the model.")


if __name__ == "__main__":
    main()
