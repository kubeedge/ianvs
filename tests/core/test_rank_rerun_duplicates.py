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

"""Rerunning a benchmark into the same workspace must not duplicate rows.

Rank stores hyperparameter values as strings, but used to read them back
from all_rank.csv as numbers, so the newest run never matched earlier rows
and selected_rank.csv kept an extra copy of the same configuration.
"""

import os
from types import SimpleNamespace

import pandas as pd

from core.storymanager.rank.rank import Rank


def _test_case(hyperparameters):
    module = SimpleNamespace(type="basemodel", name="BaseModel",
                             hyperparameters=hyperparameters)
    algorithm = SimpleNamespace(name="rfnet_lifelong_learning",
                                paradigm_type="lifelonglearning",
                                modules={"basemodel": module})
    return SimpleNamespace(id=1, algorithm=algorithm, output_dir="/workspace/1")


def _run(output_dir, hyperparameters, accuracy=0.5):
    case = _test_case(hyperparameters)
    rank = Rank({
        "sort_by": [{"accuracy": "descend"}],
        "selected_dataitem": {
            "paradigms": ["all"],
            "modules": ["all"],
            "hyperparameters": ["all"],
            "metrics": ["all"],
        },
        "save_mode": "selected_and_all",
    })
    rank.save([case], {case.id: ({"accuracy": accuracy}, "2026-12-05 10:00:00")},
              output_dir=str(output_dir))


def _read(output_dir, name):
    return pd.read_csv(os.path.join(output_dir, "rank", name))


def test_rerunning_same_config_keeps_one_selected_row(tmp_path):
    hyperparameters = {"learning_rate": 0.0001, "epochs": 1,
                       "origins": ["front", "garden"]}
    for _ in range(3):
        _run(tmp_path, hyperparameters)

    assert len(_read(tmp_path, "all_rank.csv")) == 3
    assert len(_read(tmp_path, "selected_rank.csv")) == 1


def test_rerun_with_different_result_is_kept(tmp_path):
    _run(tmp_path, {"learning_rate": 0.0001}, accuracy=0.5)
    _run(tmp_path, {"learning_rate": 0.0001}, accuracy=0.6)

    assert len(_read(tmp_path, "selected_rank.csv")) == 2


def test_rerun_with_different_hyperparameters_is_kept(tmp_path):
    _run(tmp_path, {"learning_rate": 0.0001})
    _run(tmp_path, {"learning_rate": 0.001})

    assert len(_read(tmp_path, "selected_rank.csv")) == 2
