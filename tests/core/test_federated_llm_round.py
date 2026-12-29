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

"""Federated LLM training must tell each client which round it is on, as the
standard federated mode does."""

import json
from types import SimpleNamespace

import pytest

from core.common.log import LOGGER
from core.testcasecontroller.algorithm.paradigm.federated_learning.federated_learning import (
    FederatedLearning,
)
from core.testenvmanager.dataset import Dataset

ROUNDS = 3
CLIENTS = 2


class _RecordingClient:
    """Stands in for a federated client; records the round of each train call."""

    def __init__(self):
        self.rounds = []

    def train(self, train_data, valid_data, **kwargs):
        # pylint: disable=unused-argument
        self.rounds.append(kwargs.get("round"))
        return {"num_samples": len(train_data)}

    def get_weights(self):
        return []

    def set_weights(self, weights):
        pass

    def inference(self, data):
        return data


@pytest.fixture(name="paradigm")
def _paradigm(tmp_path, monkeypatch):
    data_file = tmp_path / "data.jsonl"
    data_file.write_text(
        "".join(json.dumps({"question": f"q{i}", "answer": "a"}) + "\n" for i in range(4)),
        encoding="utf-8",
    )
    dataset = Dataset({"train_data": str(data_file), "test_data": str(data_file)})
    dataset.process_dataset()

    aggregator = SimpleNamespace(aggregate=lambda clients: [])
    aggregation = SimpleNamespace(get_module_instance=lambda _: ("FedAvg", aggregator))
    paradigm = FederatedLearning(
        str(tmp_path / "workspace"),
        modules={"aggregation": aggregation},
        dataset=dataset,
        round=ROUNDS,
        client_number=CLIENTS,
        if_mode_llm=True,
        gpu_num=2,
        fl_data_setting={"train_ratio": 1.0, "splitting_method": "default"},
    )
    monkeypatch.setattr(paradigm, "build_paradigm_job", lambda _: _RecordingClient())
    return paradigm


def test_llm_clients_receive_the_current_round(paradigm):
    paradigm.run()

    assert [client.rounds for client in paradigm.clients] == [[0, 1, 2]] * CLIENTS


def test_llm_training_logs_the_current_round(paradigm, caplog):
    LOGGER.addHandler(caplog.handler)
    try:
        paradigm.run()
    finally:
        LOGGER.removeHandler(caplog.handler)

    started = [m for m in caplog.messages if m.startswith("Starting local training")]
    assert len(started) == ROUNDS
    for number, message in enumerate(started, start=1):
        assert f"on round {number} " in message
