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

"""Unit tests for core.testcasecontroller.algorithm.paradigm.joint_inference."""

import numpy as np
import pytest
from sedna.datasources import BaseDataSource

from core.testcasecontroller.algorithm.paradigm.joint_inference.joint_inference import (
    JointInference,
)


def _make_joint_inference(tmp_path, mode="mining-then-inference", module_instances=None):
    ji = JointInference.__new__(JointInference)
    ji.workspace = str(tmp_path / "alg" / "run-1")
    ji.hard_example_mining_mode = mode
    ji.system_metric_info = {}
    ji.inference_dataset = None
    ji.module_instances = module_instances or {}
    dataset_source = BaseDataSource(data_type="eval")
    dataset_source.x = ["sample-1"]
    ji.dataset = type(
        "DummyDataset",
        (),
        {"test_url": "dummy.txt", "load_data": lambda *a, **kw: dataset_source},
    )()
    return ji


def test_set_config_oracle_router_creates_param_dict(tmp_path):
    """OracleRouter without hyperparameters should initialize 'param' before injecting models."""
    edge = object()
    cloud = object()
    mining = {"method": "OracleRouter"}
    ji = _make_joint_inference(
        tmp_path,
        module_instances={
            "edgemodel": edge,
            "cloudmodel": cloud,
            "hard_example_mining": mining,
        },
    )

    ji.set_config()

    assert mining["param"]["edgemodel"] is edge
    assert mining["param"]["cloudmodel"] is cloud


def test_set_config_oracle_router_preserves_existing_param(tmp_path):
    """OracleRouter with existing hyperparameters should preserve them."""
    edge = object()
    cloud = object()
    mining = {"method": "OracleRouter", "param": {"threshold": 0.5}}
    ji = _make_joint_inference(
        tmp_path,
        module_instances={
            "edgemodel": edge,
            "cloudmodel": cloud,
            "hard_example_mining": mining,
        },
    )

    ji.set_config()

    assert mining["param"]["threshold"] == 0.5
    assert mining["param"]["edgemodel"] is edge
    assert mining["param"]["cloudmodel"] is cloud


@pytest.mark.parametrize(
    "mode,modules",
    [
        ("mining-free", {"drafter": object()}),
        ("mining-then-inference", {"edgemodel": object(), "cloudmodel": object()}),
    ],
)
def test_set_config_raises_on_missing_required_modules(tmp_path, mode, modules):
    """Missing required modules for the selected mode should raise KeyError."""
    ji = _make_joint_inference(tmp_path, mode=mode, module_instances=modules)

    with pytest.raises(KeyError):
        ji.set_config()


def test_set_config_self_design_and_dataset_processor(tmp_path):
    """self-design mode does not require hard_example_mining and runs dataset_processor."""
    processed = BaseDataSource(data_type="eval")
    processed.x = ["processed-1"]
    ji = _make_joint_inference(
        tmp_path,
        mode="self-design",
        module_instances={
            "edgemodel": object(),
            "cloudmodel": object(),
            "dataset_processor": lambda ds: processed,
        },
    )

    ji.set_config()

    assert ji.inference_dataset is processed


def test_inference_handles_numpy_arrays_and_collaboration_routing(tmp_path):
    """_inference should handle NumPy array outputs and prioritize collaboration routing."""
    ji = _make_joint_inference(tmp_path)
    ds = BaseDataSource(data_type="eval")
    ds.x = ["s1", "s2", "s3", "s4"]
    ji.inference_dataset = ds

    outputs = iter([
        (False, "r1", np.array([1.0, 2.0]), None),
        (True, "r2", np.array([]), np.array([3.0, 4.0])),
        (True, {"simulation": {"routed_to": "collaboration"}}, "draft", "final"),
        {"simulation": {"routed_to": "cloud"}, "text": "ok"},
    ])
    job = type("FakeJob", (), {"inference": lambda self, data, mining_mode=None: next(outputs)})()

    results = ji._inference(job)  # pylint: disable=protected-access

    assert len(results) == 4


def test_cleanup_releases_modules_and_mining_instance(tmp_path):
    """_cleanup should invoke cleanup() on modules and job.hard_example_mining_algorithm."""
    calls = []
    # pylint: disable=too-few-public-methods
    class Cleanable:
        """Dummy cleanable component."""

        def __init__(self, name):
            self.name = name

        def cleanup(self):
            """Record cleanup invocation."""
            calls.append(self.name)

    ji = _make_joint_inference(
        tmp_path,
        module_instances={"edgemodel": Cleanable("edge"), "cloudmodel": object()},
    )
    job = type("FakeJob", (), {"hard_example_mining_algorithm": Cleanable("mining")})()

    ji._cleanup(job)  # pylint: disable=protected-access

    assert calls == ["edge", "mining"]
