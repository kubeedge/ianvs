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

"""Response cache of examples/cloud-edge-collaborative-inference-for-llm.

The edge model and the cloud model of a test case share one cache.json.
"""

import importlib.util
import json
from pathlib import Path

import pytest

BASE_LLM = (Path(__file__).resolve().parents[2] / "examples"
            / "cloud-edge-collaborative-inference-for-llm" / "testalgorithms"
            / "query-routing" / "models" / "base_llm.py")
SPEC = importlib.util.spec_from_file_location("query_routing_base_llm", BASE_LLM)
base_llm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base_llm)


class FakeLLM(base_llm.BaseLLM):
    """Answers with its own model name and counts how often it is asked."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.calls = 0

    def _load(self, model):
        pass

    def _infer(self, messages):
        self.calls += 1
        return self._format_response(self.model_name, 1, 1, 0.1, 0.1, 10.0)


@pytest.fixture(name="cache_file")
def fixture_cache_file(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULT_SAVED_URL", str(tmp_path))
    return tmp_path / "cache.json"


def ask(llm, *queries):
    return [llm.inference({"query": q, "gold": "A"})["completion"] for q in queries]


def cached(cache_file):
    """[(model, queries)] in the order of the file."""
    entries = json.loads(cache_file.read_text(encoding="utf-8"))
    return [(e["config"]["model"], [i["query"] for i in e["result"]]) for e in entries]


@pytest.mark.parametrize("first, second", [("edge", "cloud"), ("cloud", "edge")])
def test_both_models_keep_their_answers(cache_file, first, second):
    models = {"edge": FakeLLM(model="edge"), "cloud": FakeLLM(model="cloud")}
    for llm in models.values():
        ask(llm, "q1", "q2")

    models[first].save_cache()
    models[second].save_cache()

    assert cached(cache_file) == [(first, ["q1", "q2"]), (second, ["q1", "q2"])]
    for name in models:
        again = FakeLLM(model=name)
        assert ask(again, "q1", "q2") == [name, name]
        assert again.calls == 0


def test_a_model_with_only_cache_hits_does_not_drop_new_answers(cache_file):
    cloud = FakeLLM(model="cloud")
    ask(cloud, "q1")
    cloud.save_cache()

    edge, cloud = FakeLLM(model="edge"), FakeLLM(model="cloud")
    ask(edge, "q1")
    ask(cloud, "q1")
    edge.save_cache()
    cloud.save_cache()

    assert cloud.calls == 0
    assert cached(cache_file) == [("cloud", ["q1"]), ("edge", ["q1"])]


def test_new_answers_are_added_to_existing_entries(cache_file):
    old = FakeLLM(model="edge")
    ask(old, "q1")
    old.save_cache()
    before = json.loads(cache_file.read_text(encoding="utf-8"))[0]["result"]

    new = FakeLLM(model="edge")
    ask(new, "q1", "q2")
    new.save_cache()

    assert new.calls == 1
    assert cached(cache_file) == [("edge", ["q1", "q2"])]
    assert json.loads(cache_file.read_text(encoding="utf-8"))[0]["result"][:1] == before


def test_repeated_saves_change_nothing(cache_file):
    llm = FakeLLM(model="edge")
    ask(llm, "q1")
    llm.save_cache()
    saved = cache_file.read_bytes()

    llm.save_cache()
    assert cache_file.read_bytes() == saved

    ask(llm, "q2")
    llm.save_cache()
    assert cached(cache_file) == [("edge", ["q1", "q2"])]


def test_models_with_the_same_config_share_one_entry(cache_file):
    one, two = FakeLLM(model="same"), FakeLLM(model="same")
    ask(one, "q1", "q2")
    ask(two, "q2", "q3")
    one.save_cache()
    two.save_cache()

    assert cached(cache_file) == [("same", ["q1", "q2", "q3"])]


def test_the_same_question_is_kept_per_config(cache_file):
    cold, warm = FakeLLM(model="m", temperature=0), FakeLLM(model="m", temperature=1)
    ask(cold, "q1")
    ask(warm, "q1")
    cold.save_cache()
    warm.save_cache()

    entries = json.loads(cache_file.read_text(encoding="utf-8"))
    assert [e["config"]["temperature"] for e in entries] == [0, 1]


@pytest.mark.parametrize("content", [None, "[]"])
def test_missing_or_empty_cache(cache_file, content):
    llm = FakeLLM(model="edge")
    if content is not None:
        cache_file.write_text(content, encoding="utf-8")
    ask(llm, "q1")
    llm.save_cache()
    assert cached(cache_file) == [("edge", ["q1"])]


def test_a_failed_save_does_not_break_the_file(cache_file):
    edge, cloud = FakeLLM(model="edge"), FakeLLM(model="cloud")
    ask(edge, "q1")
    ask(cloud, "q1")
    edge.cache["result"][0]["response"] = object()

    with pytest.raises(TypeError):
        edge.save_cache()
    cloud.save_cache()

    assert cached(cache_file) == [("cloud", ["q1"])]


def test_an_unused_model_does_not_write(cache_file):
    FakeLLM(model="edge").save_cache()
    assert not cache_file.exists()
