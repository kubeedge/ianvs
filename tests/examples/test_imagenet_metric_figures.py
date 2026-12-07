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

"""Figure ownership in the ImageNet multi-edge metric helpers."""

from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace

import matplotlib.pyplot as plt
import pytest


@pytest.fixture(params=["peak_power", "peak_memory", "fps"])
def metric(request, monkeypatch):
    """Load each helper without unrelated Sedna algorithm initialization."""
    for name in ("sedna", "sedna.common", "sedna.common.class_factory"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    registry = sys.modules["sedna.common.class_factory"]
    registry.ClassType = SimpleNamespace(GENERAL="general")
    registry.ClassFactory = SimpleNamespace(
        register=lambda *args, **kwargs: lambda function: function)

    root = Path(__file__).resolve().parents[2]
    source = root / "examples/imagenet/multiedge_inference_bench/testenv"
    module = runpy.run_path(str(source / f"{request.param}.py"))
    function = module["peak_power" if request.param == "peak_memory" else request.param]
    predictions = {
        "power_usage_per_device": {"cpu": [1, 2], "gpu": [3, 4]},
        "mem_usage_per_device": {"cpu": [10, 20], "gpu": [15, 30]},
        "inference_time_per_device": {"cpu": 2, "gpu": 4},
        "pred": [0, 1, 2, 3],
    }
    expected = {"peak_power": 4, "peak_memory": 30, "fps": 1}
    return function, predictions, expected[request.param]


@pytest.fixture
def caller_figure(tmp_path, monkeypatch):
    """Preserve another caller's figure and keep generated files in tmp_path."""
    monkeypatch.chdir(tmp_path)
    previous = plt.figure()
    original = set(plt.get_fignums())
    yield original
    for number in set(plt.get_fignums()) - original:
        plt.close(number)
    plt.close(previous)


def test_metric_closes_figure_after_saving(metric, caller_figure, tmp_path):
    function, predictions, expected = metric
    for _ in range(3):
        assert function(None, predictions) == expected
        assert set(plt.get_fignums()) == caller_figure
    assert list(tmp_path.rglob("*.png"))


@pytest.mark.parametrize("operation", ["savefig", "axhline"])
def test_metric_closes_figure_on_error(metric, caller_figure, monkeypatch, operation):
    function, predictions, _ = metric

    def fail(*args, **kwargs):
        raise OSError("plot failed")

    monkeypatch.setattr(plt, operation, fail)
    with pytest.raises(OSError, match="plot failed"):
        function(None, predictions)
    assert set(plt.get_fignums()) == caller_figure


@pytest.mark.parametrize("metric", ["fps"], indirect=True)
@pytest.mark.parametrize("timings", [None, {}])
def test_fps_without_timings_does_not_create_figure(metric, caller_figure, timings):
    function, predictions, _ = metric
    predictions["inference_time_per_device"] = timings
    assert function(None, predictions) == 0
    assert set(plt.get_fignums()) == caller_figure
