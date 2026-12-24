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

"""Regression tests for duplicate hyperparameter names."""

import pytest

from core.testcasecontroller.algorithm.module.module import Module


def _make_module(**config):
    return Module({"type": "basemodel", "name": "TestModel", **config})


@pytest.mark.parametrize("values", [
    [0.3, 0.4],
    [0.1, 0.2],
])
def test_duplicate_hyperparameter_names_are_rejected(values):
    with pytest.raises(ValueError, match="duplicate hyperparameter name: lr"):
        _make_module(hyperparameters=[
            {"lr": {"values": [0.1, 0.2]}},
            {"batch_size": {"values": [32]}},
            {"lr": {"values": values}},
        ])


def test_unique_names_preserve_cartesian_product():
    module = _make_module(hyperparameters=[
        {"lr": {"values": [0.1, 0.2]}},
        {"batch_size": {"values": [16, 32]}},
        {"device": {"values": ["cpu"]}},
    ])

    assert module.hyperparameters_list == [
        {"lr": 0.1, "batch_size": 16, "device": "cpu"},
        {"lr": 0.1, "batch_size": 32, "device": "cpu"},
        {"lr": 0.2, "batch_size": 16, "device": "cpu"},
        {"lr": 0.2, "batch_size": 32, "device": "cpu"},
    ]


def test_same_name_in_separate_modules_is_allowed():
    first = _make_module(hyperparameters=[
        {"lr": {"values": [0.1]}},
    ])
    second = _make_module(hyperparameters=[
        {"lr": {"values": [0.2]}},
    ])

    assert first.hyperparameters_list == [{"lr": 0.1}]
    assert second.hyperparameters_list == [{"lr": 0.2}]


def test_hyperparameter_names_are_case_and_whitespace_sensitive():
    module = _make_module(hyperparameters=[
        {"lr": {"values": [1]}},
        {"LR": {"values": [2]}},
        {" lr ": {"values": [3]}},
    ])

    assert module.hyperparameters_list == [
        {"lr": 1, "LR": 2, " lr ": 3},
    ]


def test_empty_hyperparameters_preserve_default_combination():
    assert _make_module(hyperparameters=[]).hyperparameters_list == [{}]


def test_omitted_hyperparameters_preserve_default():
    assert _make_module().hyperparameters_list == []


def test_null_hyperparameters_remain_invalid():
    with pytest.raises(TypeError):
        _make_module(hyperparameters=None)


def test_explicit_sweep_preserves_external_default_override(tmp_path):
    defaults = tmp_path / "defaults.yaml"
    defaults.write_text("lr: 0.01\nbatch_size: 32\n", encoding="utf-8")

    module = _make_module(hyperparameters=[
        {"other_hyperparameters": {"values": [str(defaults)]}},
        {"lr": {"values": [0.1, 0.2]}},
    ])

    assert module.hyperparameters_list == [
        {"lr": 0.1, "batch_size": 32},
        {"lr": 0.2, "batch_size": 32},
    ]
