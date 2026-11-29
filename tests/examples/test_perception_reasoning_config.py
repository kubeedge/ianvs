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

import os
import yaml
from packaging.requirements import Requirement


EXAMPLE_DIR = os.path.join(
    "examples",
    "Cloud_Robotics",
    "cloud-edge-collaborative-inference_bench",
    "perception-reasoning"
)


def test_requirement_syntax_and_dependencies():
    """Verify requirement.txt parses cleanly without pip syntax errors (#718)."""
    req_path = os.path.join(EXAMPLE_DIR, "requirement.txt")
    assert os.path.isfile(req_path), f"requirement.txt not found at {req_path}"

    with open(req_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]

    parsed_reqs = {}
    for line in lines:
        req = Requirement(line)
        parsed_reqs[req.name] = req

    # Verify dashscope is present and uses '==' specifier
    assert "dashscope" in parsed_reqs, "dashscope must be in requirement.txt"
    dashscope_req = parsed_reqs["dashscope"]
    assert str(dashscope_req.specifier) == "==1.24.5", "dashscope must pin ==1.24.5"

    # Verify torch is used instead of pytorch
    assert "torch" in parsed_reqs, "torch must be used as package name"
    assert "pytorch" not in parsed_reqs, "pytorch is not a valid pip package name; use torch"


def test_benchmarkingjob_config_file_resolution():
    """Verify benchmarkingjob.yaml testenv and algorithm URLs exist on disk (#716)."""
    job_path = os.path.join(EXAMPLE_DIR, "benchmarkingjob.yaml")
    assert os.path.isfile(job_path), f"benchmarkingjob.yaml not found at {job_path}"

    with open(job_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["benchmarkingjob"]

    testenv_url = config["testenv"]
    assert os.path.isfile(testenv_url), f"Referenced testenv file not found: {testenv_url}"

    for algo in config["test_object"]["algorithms"]:
        algo_url = algo["url"]
        assert os.path.isfile(algo_url), f"Referenced algorithm file not found: {algo_url}"


def test_algorithm_module_urls_exist():
    """Verify all module URLs in perception_reasoning.yaml exist on disk (#717)."""
    algo_path = os.path.join(EXAMPLE_DIR, "testalgorithms", "perception_reasoning.yaml")
    assert os.path.isfile(algo_path), f"perception_reasoning.yaml not found at {algo_path}"

    with open(algo_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["algorithm"]

    modules = config["modules"]
    assert len(modules) >= 3, "Expected at least 3 modules in perception_reasoning.yaml"

    for module in modules:
        url = module["url"]
        assert os.path.isfile(url), f"Referenced module url does not exist: {url}"


def test_testenv_metric_urls_exist():
    """Verify metric URLs in testenv.yaml exist on disk."""
    env_path = os.path.join(EXAMPLE_DIR, "testenv", "testenv.yaml")
    assert os.path.isfile(env_path), f"testenv.yaml not found at {env_path}"

    with open(env_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["testenv"]

    for metric in config["metrics"]:
        url = metric["url"]
        assert os.path.isfile(url), f"Referenced metric url does not exist: {url}"
