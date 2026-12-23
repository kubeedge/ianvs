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

"""selected_dataitem.hyperparameters is required, like the other selected columns."""

import pytest

from core.storymanager.rank import Rank


def _rank_config(selected_dataitem):
    return {
        "sort_by": [],
        "visualization": {"mode": "selected_only", "method": "print_table"},
        "selected_dataitem": selected_dataitem,
        "save_mode": "selected_and_all",
    }


@pytest.mark.parametrize("selected_dataitem", [
    {"paradigms": ["all"], "modules": ["all"], "metrics": ["all"]},
    {"paradigms": ["all"], "modules": ["all"], "metrics": ["all"],
     "hyperparameters": None},
    {"paradigms": ["all"], "modules": ["all"], "metrics": ["all"],
     "hyperparameters": []},
])
def test_missing_hyperparameters_raises_before_the_run(selected_dataitem):
    with pytest.raises(ValueError, match="not found hyperparameters"):
        Rank(_rank_config(selected_dataitem))


def test_explicit_hyperparameters_are_kept():
    rank = Rank(_rank_config({
        "paradigms": ["all"],
        "modules": ["all"],
        "hyperparameters": ["all"],
        "metrics": ["all"],
    }))

    assert rank.selected_dataitem["hyperparameters"] == ["all"]
