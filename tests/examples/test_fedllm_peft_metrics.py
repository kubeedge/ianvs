# Copyright 2025 The KubeEdge Authors.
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

import inspect
import sys
from unittest.mock import MagicMock
import pytest

# Ensure evaluate is mocked before loading modules that import it
mock_evaluate = MagicMock()
sys.modules["evaluate"] = mock_evaluate

from core.common.utils import load_module
from sedna.common.class_factory import ClassFactory, ClassType

# Load metric modules using Ianvs module loader
load_module("examples/federated-llm/fedllm-peft/testenv/bleu4_metric.py")
load_module("examples/federated-llm/fedllm-peft/testenv/rouge1_metric.py")
load_module("examples/federated-llm/fedllm-peft/testenv/rouge2_metric.py")
load_module("examples/federated-llm/fedllm-peft/testenv/rougel_metric.py")

bleu4_metric = ClassFactory.get_cls(ClassType.GENERAL, "bleu4_metric")
rouge1_metric = ClassFactory.get_cls(ClassType.GENERAL, "rouge1_metric")
rouge2_metric = ClassFactory.get_cls(ClassType.GENERAL, "rouge2_metric")
rougel_metric = ClassFactory.get_cls(ClassType.GENERAL, "rougel_metric")


# --- 1. Parameter Signature and Naming Tests ---

@pytest.mark.parametrize("metric_fn", [bleu4_metric, rouge1_metric, rouge2_metric, rougel_metric])
def test_metric_signature_parameter_order(metric_fn):
    """Verify (y_true, y_pred, **kwargs) signature matching Ianvs core convention."""
    sig = inspect.signature(metric_fn)
    params = list(sig.parameters.keys())
    assert len(params) >= 2, f"{metric_fn.__name__} must accept at least 2 parameters"
    assert params[0] == "y_true", f"{metric_fn.__name__} must take y_true as first parameter"
    assert params[1] == "y_pred", f"{metric_fn.__name__} must take y_pred as second parameter"
    assert "kwargs" in params, f"{metric_fn.__name__} must accept **kwargs"


# --- 2. Sedna ClassFactory Registration Tests ---

@pytest.mark.parametrize("alias,metric_fn", [
    ("bleu4_metric", bleu4_metric),
    ("rouge1_metric", rouge1_metric),
    ("rouge2_metric", rouge2_metric),
    ("rougel_metric", rougel_metric),
])
def test_classfactory_registration(alias, metric_fn):
    """Verify each metric is properly registered in Sedna ClassFactory."""
    registered = ClassFactory.get_cls(ClassType.GENERAL, alias)
    assert registered is not None
    assert registered is metric_fn


# --- 3. Dictionary Sample Alignment Tests ---

def test_bleu4_metric_dictionary_key_alignment():
    """Verify sample pairing matches shared keys regardless of dict insertion order."""
    mock_metric = MagicMock()
    mock_metric.compute.return_value = {"bleu": 0.85234}
    mock_evaluate.load.return_value = mock_metric

    # Dicts with opposite insertion order
    y_true = {"id_a": "target text A", "id_b": "target text B"}
    y_pred = {"id_b": "pred text B", "id_a": "pred text A"}

    score = bleu4_metric(y_true, y_pred)

    assert score == 0.8523
    mock_evaluate.load.assert_called_with("bleu")
    mock_metric.compute.assert_called_once_with(
        predictions=["pred text A", "pred text B"],
        references=[["target text A"], ["target text B"]],
    )


def test_rouge1_metric_dictionary_key_alignment():
    """Verify ROUGE-1 aligns predictions and references using dict keys."""
    mock_metric = MagicMock()
    mock_metric.compute.return_value = {"rouge1": 0.76543}
    mock_evaluate.load.return_value = mock_metric

    y_true = {"s1": "ground truth 1", "s2": "ground truth 2"}
    y_pred = {"s2": "generation 2", "s1": "generation 1"}

    score = rouge1_metric(y_true, y_pred)

    assert score == 0.7654
    mock_evaluate.load.assert_called_with("rouge")
    mock_metric.compute.assert_called_once_with(
        predictions=["generation 1", "generation 2"],
        references=["ground truth 1", "ground truth 2"],
        use_stemmer=True,
    )


def test_rouge2_metric_dictionary_key_alignment():
    """Verify ROUGE-2 aligns predictions and references using dict keys."""
    mock_metric = MagicMock()
    mock_metric.compute.return_value = {"rouge2": 0.65432}
    mock_evaluate.load.return_value = mock_metric

    y_true = {"k1": "reference one", "k2": "reference two"}
    y_pred = {"k2": "hypo two", "k1": "hypo one"}

    score = rouge2_metric(y_true, y_pred)

    assert score == 0.6543
    mock_evaluate.load.assert_called_with("rouge")
    mock_metric.compute.assert_called_once_with(
        predictions=["hypo one", "hypo two"],
        references=["reference one", "reference two"],
        use_stemmer=True,
    )


def test_rougel_metric_dictionary_key_alignment():
    """Verify ROUGE-L aligns predictions and references using dict keys."""
    mock_metric = MagicMock()
    mock_metric.compute.return_value = {"rougeL": 0.54321}
    mock_evaluate.load.return_value = mock_metric

    y_true = {"docA": "ref A", "docB": "ref B"}
    y_pred = {"docB": "hyp B", "docA": "hyp A"}

    score = rougel_metric(y_true, y_pred)

    assert score == 0.5432
    mock_evaluate.load.assert_called_with("rouge")
    mock_metric.compute.assert_called_once_with(
        predictions=["hyp A", "hyp B"],
        references=["ref A", "ref B"],
        use_stemmer=True,
    )


# --- 4. List / Sequence Input Tests ---

def test_metrics_with_list_inputs():
    """Verify metrics work seamlessly with list inputs."""
    mock_bleu = MagicMock()
    mock_bleu.compute.return_value = {"bleu": 0.91234}
    mock_evaluate.load.return_value = mock_bleu

    y_true = ["reference sentence"]
    y_pred = ["candidate sentence"]

    score = bleu4_metric(y_true, y_pred)

    assert score == 0.9123
    mock_bleu.compute.assert_called_once_with(
        predictions=["candidate sentence"],
        references=[["reference sentence"]],
    )


# --- 5. Empty and Disjoint Input Handling Tests ---

@pytest.mark.parametrize("metric_fn", [bleu4_metric, rouge1_metric, rouge2_metric, rougel_metric])
def test_metrics_empty_inputs(metric_fn):
    """Verify 0.0 is returned safely on empty or disjoint inputs without invoking compute."""
    mock_evaluate.load.reset_mock()
    assert metric_fn([], []) == 0.0
    assert metric_fn({}, {}) == 0.0
    assert metric_fn({"a": "text"}, {"b": "other"}) == 0.0  # Disjoint keys
    mock_evaluate.load.assert_not_called()
