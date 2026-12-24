# Copyright 2022 The KubeEdge Authors.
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

""" Dataset utils to read data from file and partition data """
# pylint: disable=W1203
import json
import os
from pathlib import Path
import random
import tempfile
import numpy as np
from sedna.datasources import BaseDataSource
from core.common.log import LOGGER


def read_data_from_file_to_npy(files: BaseDataSource):
    """
    read data from file to numpy array

    Parameters
    ---------
    files: list
        the address url of data file.

    Returns
    -------
    list
        data in numpy array.

    """
    x_train = []
    y_train = []
    for i, file in enumerate(files.x):
        x_data = np.load(file)
        y_data = np.full((x_data.shape[0],), (files.y[i]).astype(np.int32))
        x_train.append(x_data)
        y_train.append(y_data)
    x_train = np.concatenate(x_train, axis=0)
    y_train = np.concatenate(y_train, axis=0)
    return x_train, y_train

def partition_data(datasets, client_number, data_partition="iid", non_iid_ratio=0.6):
    """
    Partition data into clients.

    Parameters
    ----------
    datasets: list
        The list containing the data and labels (x_data, y_data).
    client_number: int
        The number of clients.
    partition_methods: str
        The partition method, either 'iid' or 'non-iid'.

    Returns
    -------
    list
        A list of data for each client in numpy array format.
    """
    LOGGER.info(data_partition)
    data = []
    if data_partition == "iid":
        x_data = datasets[0]
        y_data = datasets[1]
        indices = np.arange(len(x_data))
        np.random.shuffle(indices)
        for i in range(client_number):
            start = i * len(x_data) // client_number
            end = (i + 1) * len(x_data) // client_number
            data.append([x_data[indices[start:end]], y_data[indices[start:end]]])
    elif data_partition == "non-iid":
        class_num = len(np.unique(datasets[1]))
        x_data = datasets[0]
        y_data = datasets[1]

        for i in range(client_number):
            sample_number = int(class_num * non_iid_ratio)
            current_class = random.sample(range(class_num), sample_number)
            LOGGER.info(f"for client{i} the class is {current_class}")
            indices = np.where(y_data == current_class)[0]
            data.append([x_data[indices], y_data[indices]])
    else:
        raise ValueError("paritiion_methods must be 'iid' or 'non-iid'")
    return data

def partition_llm_data(data_source, client_number):
    """
    Partition data for llm federated learning paradigm
    Parameters
    ----------
    data_source: BaseDataSource
        The data source containing the data and labels (x_data, y_data).
    client_number: int
        The number of clients.
    Returns
    -------
    list
        A list of data for each client in numpy array format.
    """
    x_data, y_data = data_source.x, data_source.y
    x_arr, y_arr = np.asarray(x_data), np.asarray(y_data)
    assert len(x_arr) == len(y_arr), "x and y data length mismatch"
    shuffled_idx = np.random.permutation(len(x_arr))
    splits = np.array_split(shuffled_idx, client_number)
    partitions = [
        (x_arr[idx].tolist(), y_arr[idx].tolist()) for idx in splits
    ]
    return partitions

_JSONL_ALIAS_PAIRS = (
    ("prompt", "response"),
    ("instruction", "response"),
)


def _normalize_jsonl_row(obj):
    """Return ``(normalized_row, changed)`` without overwriting target keys."""
    if not isinstance(obj, dict):
        raise ValueError("each JSONL line must be a JSON object")
    if "question" in obj and "answer" in obj:
        return obj, False
    if "question" in obj or "answer" in obj:
        raise ValueError(
            "JSONL record has only one of 'question'/'answer'; "
            "refusing positional rename to avoid data loss"
        )
    matching_pairs = [
        (src_question, src_answer)
        for src_question, src_answer in _JSONL_ALIAS_PAIRS
        if src_question in obj and src_answer in obj
    ]
    if len(matching_pairs) > 1:
        raise ValueError(
            "conflicting JSONL alias pairs found; "
            "refusing to choose one silently"
        )
    if len(matching_pairs) == 1:
        src_question, src_answer = matching_pairs[0]
        normalized = dict(obj)
        normalized["question"] = normalized.pop(src_question)
        normalized["answer"] = normalized.pop(src_answer)
        return normalized, True
    keys = list(obj.keys())
    if len(keys) < 2:
        raise ValueError("no enough keys in JSONL line")
    if len(keys) > 2:
        raise ValueError(
            "ambiguous JSONL keys without 'question'/'answer'; "
            "refusing positional rename to avoid data loss"
        )
    # Retained solely for backward compatibility with legacy 2-key JSONL files
    # without known target or alias keys; 2-key records with metadata (such as
    # {"id": 1, "text": "Hello"}) remain semantically ambiguous.
    key_one, key_two = keys[0], keys[1]
    normalized = dict(obj)
    normalized["question"] = normalized.pop(key_one)
    normalized["answer"] = normalized.pop(key_two)
    return normalized, True


def rename_keys_jsonl(path: str, encoding: str = "utf-8"):
    """
    Normalize JSONL rows to expose "question" and "answer" keys without
    overwriting existing target keys or leaking temporary files on failure.

    Rows that already contain both "question" and "answer" are preserved
    regardless of key order or extra metadata; files that need no changes are
    left untouched. (Non-destructive sibling-file output is tracked separately
    in #492 / #784.)
    """
    src = Path(path)
    has_rows = False
    needs_rewrite = False
    with src.open("r", encoding=encoding) as file_handle:
        for raw_line in file_handle:
            if not raw_line.strip():
                continue
            has_rows = True
            _, changed = _normalize_jsonl_row(json.loads(raw_line))
            if changed:
                needs_rewrite = True
    if not has_rows:
        raise RuntimeError("the JSONL file is empty or contains only empty lines")
    if not needs_rewrite:
        LOGGER.info("keys are already in the correct format, no need to rename")
        return

    file_descriptor, tmp_path = tempfile.mkstemp(suffix=".jsonl", dir=src.parent)
    os.close(file_descriptor)
    try:
        with src.open("r", encoding=encoding) as fin, \
             open(tmp_path, "w", encoding=encoding) as fout:
            for line in fin:
                if not line.strip():
                    continue
                obj, _ = _normalize_jsonl_row(json.loads(line))
                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        os.replace(tmp_path, src)
    finally:
        Path(tmp_path).unlink(missing_ok=True)
