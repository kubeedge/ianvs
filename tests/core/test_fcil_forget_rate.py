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

"""Tests for the forget rate of FederatedClassIncrementalLearning."""

import types

import pytest

from core.common.constant import SystemMetricType
from core.testcasecontroller.algorithm.paradigm.federated_learning import (
    federated_class_incremental_learning as fcil,
)
from core.testcasecontroller.metrics.metrics import forget_rate_func


def _run(tasks, remembers):
    """Run the paradigm with one class per task and a model that knows remembers(cls, newest)."""
    newest = {"task": -1}
    paradigm = fcil.FederatedClassIncrementalLearning.__new__(
        fcil.FederatedClassIncrementalLearning)
    paradigm.incremental_rounds = tasks
    paradigm.rounds = 1
    paradigm.aggregate_clients = []
    paradigm.train_infos = []
    paradigm.accuracy_per_round = []
    paradigm.accuracy_func = lambda y_true, y_pred: float(y_true == y_pred)
    paradigm.system_metric_info = {
        SystemMetricType.FORGET_RATE.value: [],
        SystemMetricType.TASK_AVG_ACC.value: {},
    }
    paradigm.dataset = types.SimpleNamespace(test_url="")
    paradigm.aggregator = types.SimpleNamespace(aggregate=lambda clients: None)
    paradigm.init_client = lambda: None
    paradigm._split_dataset = lambda times: None
    paradigm._split_test_dataset = lambda times: [{"x": [c], "y": [c]} for c in range(times)]
    paradigm.task_definition = lambda files, task_id: ([], 1)
    paradigm.train = lambda data, task_id, **kwargs: newest.update(task=task_id)
    paradigm.send_weights_to_clients = lambda weights: None
    paradigm.predict = lambda url: {}
    paradigm.get_global_model = lambda: types.SimpleNamespace(
        inference=lambda data: [c if remembers(c, newest["task"]) else -1 for c in data])
    _, info = paradigm.run()
    return forget_rate_func(info)


@pytest.mark.parametrize("tasks", [2, 3, 10])
def test_forgetting_every_old_class_is_one(tasks):
    assert _run(tasks, lambda cls, newest: cls == newest) == 1.0


@pytest.mark.parametrize("tasks", [2, 3, 10])
def test_remembering_everything_is_zero(tasks):
    assert _run(tasks, lambda cls, newest: True) == 0.0


def test_forgetting_one_of_two_old_classes():
    # after task 2 nothing is lost, after task 3 one of the two old classes is
    assert _run(3, lambda cls, newest: not (cls == 0 and newest == 2)) == 0.25


def test_single_task_has_nothing_to_forget():
    assert _run(1, lambda cls, newest: True) == 0.0
