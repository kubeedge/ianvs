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

"""APIBasedLLM of the cloud-edge LLM example must count the whole prompt when it
estimates the prompt tokens of a Groq request."""

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

QUERY_ROUTING = (
    Path(__file__).resolve().parents[2]
    / "examples/cloud-edge-collaborative-inference-for-llm/testalgorithms/query-routing"
)
SYSTEM_PROMPT_WORDS = 5  # "You are a helpful assistant."
API_USAGE = SimpleNamespace(prompt_tokens=42, completion_tokens=2)


class _StreamingClient:
    """Stands in for the Groq and OpenAI clients; streams the answer "Answer B"."""

    def __init__(self, **_):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @staticmethod
    def _create(**_):
        for text, usage in (("Answer ", None), ("B", API_USAGE)):
            delta = SimpleNamespace(content=text)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=usage)


def _module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


@pytest.fixture(name="usage_of")
def _usage_of(monkeypatch):
    """Ask one question through a provider; return the usage of the response."""
    # A bare package, because models/__init__.py also imports the GPU backends.
    models = _module("models", __path__=[str(QUERY_ROUTING / "models")])
    for module in (
        models,
        _module("openai", OpenAI=_StreamingClient),
        _module("groq", Groq=_StreamingClient),
        _module("retry", retry=lambda **_: lambda func: func),
    ):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    for name in ("models.base_llm", "models.api_llm"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv("TEST_API_KEY", "key")
    monkeypatch.setenv("TEST_BASE_URL", "url")
    api_llm = importlib.import_module("models.api_llm")

    def _ask(provider, question):
        llm = api_llm.APIBasedLLM(
            model="model", api_provider=provider, api_key_env="TEST_API_KEY",
            api_base_url="TEST_BASE_URL", use_cache=False)
        return llm.inference({"query": question})["usage"]

    yield _ask
    for name in ("models.base_llm", "models.api_llm"):
        sys.modules.pop(name, None)


@pytest.mark.parametrize("words", [1, 500])
def test_groq_prompt_tokens_include_the_question(usage_of, words):
    usage = usage_of("groq", "word " * words)

    assert usage["prompt_tokens"] == SYSTEM_PROMPT_WORDS + words
    assert usage["total_tokens"] == SYSTEM_PROMPT_WORDS + words + 2


def test_openai_prompt_tokens_come_from_the_api(usage_of):
    assert usage_of("openai", "word " * 500)["prompt_tokens"] == API_USAGE.prompt_tokens
