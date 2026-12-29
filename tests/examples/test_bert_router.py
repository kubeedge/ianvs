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

"""The BERTRouter of the cloud-edge LLM example must route any question text,
including questions that contain the word "query"."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROUTER_FILE = (
    Path(__file__).resolve().parents[2]
    / "examples/cloud-edge-collaborative-inference-for-llm"
    / "testalgorithms/query-routing/hard_sample_mining.py"
)


@pytest.fixture(name="route")
def _route(monkeypatch):
    """Route one sample with BERTRouter; return the text its classifier was given."""
    seen = []

    def classifier(text, top_k=None):
        # pylint: disable=unused-argument
        seen.append(text)
        return [{"label": "LABEL_0", "score": 0.7}, {"label": "LABEL_1", "score": 0.3}]

    # torch and transformers are heavy and only provide the classifier here
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    transformers = ModuleType("transformers")
    transformers.pipeline = lambda *args, **kwargs: classifier
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    spec = importlib.util.spec_from_file_location("query_routing_hem", ROUTER_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def _run(sample, **kwargs):
        module.BERTFilter(**kwargs)(sample)
        return seen[-1]

    return _run


@pytest.mark.parametrize("question", [
    "What is the capital of China?",
    "Which SQL query returns every row in a table?",
])
def test_question_text_reaches_the_classifier(route, question):
    assert route({"query": question, "gold": "A"}) == question


def test_nested_query_is_unwrapped(route):
    assert route({"query": {"query": "What is 2 + 2?"}}) == "What is 2 + 2?"


def test_question_is_cut_to_max_length(route):
    assert route({"query": "a long question"}, max_length=6) == "a long"
