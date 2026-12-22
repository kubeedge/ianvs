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

"""A partial *_data_setting in the algorithm config keeps the other defaults."""

import pytest

from core.testcasecontroller.algorithm import Algorithm


@pytest.mark.parametrize("key", ["incremental_learning_data_setting",
                                 "lifelong_learning_data_setting",
                                 "fl_data_setting"])
def test_partial_data_setting_keeps_defaults(tmp_path, key):
    model = tmp_path / "model.py"
    model.write_text("", encoding="utf-8")
    config = {"algorithm": {
        "paradigm_type": "incrementallearning",
        "modules": [{"type": "basemodel", "name": "model", "url": str(model)}]}}
    defaults = getattr(Algorithm("a", config), key)

    config["algorithm"][key] = {"train_ratio": 0.5}

    assert getattr(Algorithm("a", config), key) == {**defaults, "train_ratio": 0.5}
