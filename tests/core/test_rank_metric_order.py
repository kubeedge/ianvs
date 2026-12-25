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

"""Metric discovery order and leaderboard column reproducibility."""

import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from core.storymanager.rank.rank import Rank


def test_metric_names_keep_first_seen_order_without_changing_results():
    results = {
        1: ({"z_accuracy": 0.5, "a_latency": 2}, "fixed"),
        2: ({"a_latency": 1, "MATRIX": {"all": [[0.5]]}, "z_accuracy": 0.9}, "fixed"),
    }
    original = copy.deepcopy(results)
    assert Rank._get_all_metric_names(results) == ["z_accuracy", "a_latency", "MATRIX"]
    assert results == original


@pytest.mark.parametrize("results", [{}, {1: ({}, "fixed")}])
def test_metric_names_without_metrics(results):
    assert Rank._get_all_metric_names(results) == []


@pytest.mark.parametrize("selected_metrics", [["all"], ["throughput", "accuracy"]])
def test_rank_csv_metric_order(tmp_path, selected_metrics):
    cases = [
        SimpleNamespace(
            id=index,
            algorithm=SimpleNamespace(
                name="algorithm", paradigm_type="singletasklearning", modules={}),
            output_dir=f"run-{index}",
        )
        for index in (1, 2)
    ]
    results = {
        1: ({"accuracy": 0.5, "latency": 2}, "fixed"),
        2: ({"latency": 1, "throughput": 3, "accuracy": 0.9}, "fixed"),
    }
    rank = Rank({
        "sort_by": [{"accuracy": "descend"}],
        "selected_dataitem": {
            "paradigms": ["all"], "modules": ["all"],
            "hyperparameters": ["all"], "metrics": selected_metrics,
        },
    })
    rank.save(cases, results, str(tmp_path))
    for filename, metrics in (
        ("all_rank.csv", ["accuracy", "latency", "throughput"]),
        ("selected_rank.csv", ["accuracy", "latency", "throughput"]
         if selected_metrics == ["all"] else selected_metrics),
    ):
        with (tmp_path / "rank" / filename).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames == ["rank", "algorithm", *metrics, "paradigm", "time", "url"]
            rows = list(reader)
        assert [float(row["accuracy"]) for row in rows] == [0.9, 0.5]
        assert float(rows[0]["throughput"]) == 3
        assert rows[1]["throughput"] == "N/A"


@pytest.mark.parametrize("seed", ["0", "1", "2"])
def test_metric_order_does_not_depend_on_hash_seed(seed):
    source = """
import json
from core.storymanager.rank.rank import Rank
results = {1: ({"accuracy": .5, "latency": 2, "throughput": 3}, "fixed")}
print(json.dumps(Rank._get_all_metric_names(results)))
"""
    result = subprocess.check_output(
        [sys.executable, "-c", source],
        cwd=Path(__file__).resolve().parents[2],
        env=dict(os.environ, PYTHONHASHSEED=seed, MPLBACKEND="Agg"),
        text=True,
    )
    assert json.loads(result) == ["accuracy", "latency", "throughput"]
