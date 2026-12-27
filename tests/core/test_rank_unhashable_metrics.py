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

"""Rank must save leaderboards whose metric values are dicts or lists.

The MATRIX system metric returns a dict, so selecting it (by name or through
"all") used to crash Rank._get_selected with
TypeError: unhashable type: 'dict'.
"""

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core.storymanager.rank.rank import Rank


def _test_case(case_id, learning_rate):
    module = SimpleNamespace(type="basemodel", name="BaseModel",
                             hyperparameters={"learning_rate": learning_rate})
    algorithm = SimpleNamespace(name="rfnet_lifelong_learning",
                                paradigm_type="lifelonglearning",
                                modules={"basemodel": module})
    return SimpleNamespace(id=case_id, algorithm=algorithm,
                           output_dir=f"/workspace/{case_id}")


def _rank(metrics, save_mode="selected_and_all"):
    return Rank({
        "sort_by": [{"accuracy": "descend"}],
        "selected_dataitem": {
            "paradigms": ["all"],
            "modules": ["all"],
            "hyperparameters": ["all"],
            "metrics": metrics,
        },
        "save_mode": save_mode,
    })


def _results(*cases):
    return {
        case.id: ({"accuracy": 0.5, "MATRIX": {"all": [[0.1, 0.2], [0.3, 0.4]]},
                   "task_list": ["front", "garden"]},
                  "2026-12-05 10:00:00")
        for case in cases
    }


def _selected(output_dir):
    return pd.read_csv(os.path.join(output_dir, "rank", "selected_rank.csv"))


@pytest.mark.parametrize("metrics", [["all"], ["accuracy", "MATRIX"]])
def test_selected_leaderboard_accepts_dict_and_list_metrics(tmp_path, metrics):
    case = _test_case(1, 0.0001)
    _rank(metrics).save([case], _results(case), output_dir=str(tmp_path))

    selected = _selected(tmp_path)
    assert len(selected) == 1
    assert selected.loc[0, "MATRIX"] == str({"all": [[0.1, 0.2], [0.3, 0.4]]})


def test_rows_with_same_dict_metric_are_still_deduplicated(tmp_path):
    # same algorithm, hyperparameters and metrics: only the url differs
    cases = [_test_case(1, 0.0001), _test_case(2, 0.0001)]
    _rank(["all"]).save(cases, _results(*cases), output_dir=str(tmp_path))

    assert len(_selected(tmp_path)) == 1


def test_large_arrays_that_differ_are_kept(tmp_path):
    # str() of a big numpy array is abbreviated ("[0. 0. 0. ... 0. 0. 0.]"),
    # so different arrays must not be compared by that text
    cases = [_test_case(1, 0.0001), _test_case(2, 0.0001)]
    first, second = np.zeros(2000), np.zeros(2000)
    second[1000] = 1
    results = {
        1: ({"accuracy": 0.5, "per_sample": first}, "2026-12-05 10:00:00"),
        2: ({"accuracy": 0.5, "per_sample": second}, "2026-12-05 10:00:00"),
    }
    _rank(["all"]).save(cases, results, output_dir=str(tmp_path))

    assert len(_selected(tmp_path)) == 2


def test_rows_that_differ_are_kept(tmp_path):
    cases = [_test_case(1, 0.0001), _test_case(2, 0.001)]
    _rank(["all"]).save(cases, _results(*cases), output_dir=str(tmp_path))

    assert len(_selected(tmp_path)) == 2
