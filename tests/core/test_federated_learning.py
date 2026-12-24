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

"""Unit tests for FederatedLearning and FederatedClassIncrementalLearning."""

import json
import numpy as np
import pytest
from sedna.datasources import BaseDataSource

from core.common.constant import ModuleType, SystemMetricType
from core.testcasecontroller.algorithm.paradigm.federated_learning.federated_class_incremental_learning import (  # pylint: disable=line-too-long
    FederatedClassIncrementalLearning,
)
from core.testcasecontroller.algorithm.paradigm.federated_learning.federated_learning import (
    FederatedLearning,
)


def _dummy_aggregation_modules():
    agg_mod = type(
        "AggMod",
        (),
        {"get_module_instance": staticmethod(lambda _mtype: ("fedavg", object()))},
    )()
    return {ModuleType.AGGREGATION.value: agg_mod}


def _make_fl(mode=False, datasets_by_file=None):
    fl = FederatedLearning.__new__(FederatedLearning)
    fl.mode = mode
    seen_inputs = []

    def _load_data(file, _data_type):
        return datasets_by_file[file]

    fl.dataset = type("DummyDataset", (), {"load_data": staticmethod(_load_data)})()
    fl.clients = [
        type(
            "DummyClient",
            (),
            {
                "inference": staticmethod(lambda x: seen_inputs.append(x) or x),
                "set_weights": staticmethod(lambda _weights: None),
            },
        )()
    ]
    return fl, seen_inputs


def test_federated_learning_predict_single_string_path():
    """predict() should pass test_dataset.x directly for a single string path."""
    ds = BaseDataSource(data_type="eval")
    ds.x = ["a", "b"]
    fl, seen = _make_fl(mode=False, datasets_by_file={"eval.txt": ds})

    result = fl.predict("eval.txt")

    assert result == ["a", "b"]
    assert seen == [["a", "b"]]


def test_federated_learning_predict_list_of_files():
    """predict() should flatten .x across all BaseDataSource entries for a list input."""
    ds1 = BaseDataSource(data_type="eval")
    ds1.x = [1, 2]
    ds2 = BaseDataSource(data_type="eval")
    ds2.x = [3, 4]
    fl, seen = _make_fl(mode=False, datasets_by_file={"e1.txt": ds1, "e2.txt": ds2})

    result = fl.predict(["e1.txt", "e2.txt"])

    assert result == [1, 2, 3, 4]
    assert seen == [[1, 2, 3, 4]]


def test_federated_learning_predict_list_llm_mode_renames_and_stringifies(tmp_path):
    """In LLM mode, predict() with a list should normalize JSONL keys per file."""
    f1 = tmp_path / "p1.jsonl"
    f2 = tmp_path / "p2.jsonl"
    f1.write_text(json.dumps({"prompt": "q1", "response": "a1"}) + "\n", encoding="utf-8")
    f2.write_text(json.dumps({"prompt": "q2", "response": "a2"}) + "\n", encoding="utf-8")

    ds1 = BaseDataSource(data_type="eval")
    ds1.x = ["q1"]
    ds2 = BaseDataSource(data_type="eval")
    ds2.x = ["q2"]
    fl, _ = _make_fl(mode=True, datasets_by_file={str(f1): ds1, str(f2): ds2})

    result = fl.predict([str(f1), str(f2)])

    assert result == ["q1", "q2"]
    assert json.loads(f1.read_text(encoding="utf-8").strip()) == {"question": "q1", "answer": "a1"}
    assert json.loads(f2.read_text(encoding="utf-8").strip()) == {"question": "q2", "answer": "a2"}


def test_federated_learning_predict_empty_list():
    """predict() with an empty list should pass an empty list to inference."""
    fl, seen = _make_fl(mode=False, datasets_by_file={})

    result = fl.predict([])

    assert result == []
    assert seen == [[]]


@pytest.mark.parametrize(
    "extra_kwargs",
    [
        {},
        {"model_eval": None},
        {"model_eval": {}},
        {"model_eval": {"model_metric": None}},
    ],
)
def test_fcil_init_raises_value_error_when_model_eval_missing(tmp_path, extra_kwargs):
    """FCIL.__init__ should raise a clear ValueError when model_eval.model_metric is absent."""
    with pytest.raises(ValueError, match="model_eval.model_metric"):
        FederatedClassIncrementalLearning(
            workspace=str(tmp_path),
            modules=_dummy_aggregation_modules(),
            fl_data_setting={},
            **extra_kwargs,
        )


def test_fcil_init_succeeds_with_valid_model_eval(tmp_path):
    """FCIL.__init__ should initialize accuracy_func when model_eval.model_metric is valid."""
    fcil = FederatedClassIncrementalLearning(
        workspace=str(tmp_path),
        modules=_dummy_aggregation_modules(),
        fl_data_setting={},
        model_eval={"model_metric": {"name": "task_avg_acc"}},
    )

    assert callable(fcil.accuracy_func)


def test_fcil_split_label_unlabel_and_evaluation(tmp_path):
    """Verify FCIL semi-supervised splitting and multi-round forget rate calculation."""
    fcil = FederatedClassIncrementalLearning(
        workspace=str(tmp_path),
        modules=_dummy_aggregation_modules(),
        fl_data_setting={"label_data_ratio": 0.5},
        model_eval={"model_metric": {"name": "task_avg_acc"}},
    )

    splits = fcil.split_label_unlabel_data(
        [[np.array([1, 2, 3, 4]), np.array([0, 0, 1, 1])]]
    )
    assert len(splits[0]["label_x"]) == 2
    assert len(splits[0]["unlabel_x"]) == 2

    scores = iter([1.0, 0.5])
    fcil.accuracy_func = lambda _y, _res: next(scores)
    fcil.clients = [type("C", (), {"inference": staticmethod(lambda x: x)})()]

    round0_forget = fcil.evaluation([{"x": ["s0"], "y": [0]}], incremental_round=0)
    round1_forget = fcil.evaluation([{"x": ["s0"], "y": [0]}], incremental_round=1)

    assert round0_forget == 0.0
    assert round1_forget == 0.5
    assert fcil.system_metric_info[SystemMetricType.TASK_AVG_ACC.value]["accuracy"] == 0.5
