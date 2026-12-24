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

"""Rank._check_fields validates selected_dataitem (core/storymanager/rank/rank.py).

paradigms, modules and metrics were already required. hyperparameters is
documented as required too (docs/user_interface/how-to-config-benchmarkingjob.md)
but was not checked, so a missing/empty value passed construction and only
surfaced later, as an opaque TypeError, when the leaderboard was built.
"""

import pandas as pd
import pytest

from core.storymanager.rank.rank import Rank


def _config(**selected_dataitem_overrides):
    selected_dataitem = {
        "paradigms": ["all"],
        "modules": ["all"],
        "hyperparameters": ["all"],
        "metrics": ["Accuracy"],
    }
    selected_dataitem.update(selected_dataitem_overrides)
    return {
        "sort_by": [],
        "visualization": {"mode": "selected_only", "method": "print_table"},
        "selected_dataitem": selected_dataitem,
        "save_mode": "selected_and_all",
    }


def test_valid_config_constructs_and_selects():
    rank = Rank(_config())
    rank.all_df = pd.DataFrame(columns=["algorithm", "Accuracy", "paradigm", "time", "url"])

    selected_df = rank._get_selected({}, {})

    assert list(selected_df.columns) == ["algorithm", "Accuracy", "paradigm", "time", "url"]


@pytest.mark.parametrize("hyperparameters", [None, [], ""])
def test_missing_or_empty_hyperparameters_raises_value_error(hyperparameters):
    with pytest.raises(ValueError, match="hyperparameters"):
        Rank(_config(hyperparameters=hyperparameters))


def test_hyperparameters_key_absent_raises_value_error():
    config = _config()
    del config["selected_dataitem"]["hyperparameters"]

    with pytest.raises(ValueError, match="hyperparameters"):
        Rank(config)
