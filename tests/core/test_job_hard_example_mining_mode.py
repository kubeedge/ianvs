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

"""hard_example_mining_mode set in benchmarkingjob.yaml reaches the paradigm."""

import types

import pytest

from core.cmd.obj import BenchmarkingJob
from core.simulationcontroller.simulation_controller import SimulationController


@pytest.fixture(name="testenv_file")
def fixture_testenv_file(tmp_path):
    """A minimal test env that sets its own mining mode."""
    index = tmp_path / "index.txt"
    index.write_text(f"{index} {index}\n", encoding="utf-8")
    testenv = tmp_path / "testenv.yaml"
    testenv.write_text(
        "testenv:\n"
        "  hard_example_mining_mode: inference-then-mining\n"
        "  dataset:\n"
        f"    train_index: '{index.as_posix()}'\n"
        f"    test_index: '{index.as_posix()}'\n"
        "  metrics:\n"
        "    - name: samples_transfer_ratio\n",
        encoding="utf-8")
    return testenv.as_posix()


def _job(testenv_file, **extra):
    return BenchmarkingJob({
        "name": "job",
        "testenv": testenv_file,
        "test_object": {"type": "algorithms", "algorithms": [{"name": "a", "url": "a.yaml"}]},
        **extra,
    })


def test_job_value_wins(testenv_file):
    job = _job(testenv_file, hard_example_mining_mode="mining-free")

    assert job.test_env.hard_example_mining_mode == "mining-free"


def test_testenv_value_is_kept_without_a_job_value(testenv_file):
    job = _job(testenv_file)

    assert job.test_env.hard_example_mining_mode == "inference-then-mining"


def test_sandbox_runner_receives_the_value(testenv_file):
    job = _job(testenv_file, hard_example_mining_mode="mining-free")
    controller = SimulationController.__new__(SimulationController)
    controller.testenv_url = testenv_file
    algorithm = types.SimpleNamespace(name="a", config_url="a.yaml", modules_index=0)
    testcase = types.SimpleNamespace(algorithm=algorithm, test_env=job.test_env, id="1")

    command = controller._command(testcase, "workspace", "output")  # pylint: disable=protected-access

    assert command[-2:] == ["--hard-example-mining-mode", "mining-free"]
