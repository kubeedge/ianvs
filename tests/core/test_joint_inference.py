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

"""Pins Issue #1046: JointInference cleanup in mining-free mode and on error.

Preservation tests pass on unmodified main and after the fix.
Change tests fail on unmodified main for the reported reason and pass after.
"""

from types import SimpleNamespace

import pytest

from core.testcasecontroller.algorithm.paradigm.joint_inference.joint_inference import (
    JointInference,
)

_UNSET = object()


def _make_cleanup_stub():
    """Return a module/mining stub that counts cleanup() invocations."""
    stub = SimpleNamespace(cleaned=0)
    stub.cleanup = lambda: setattr(stub, "cleaned", stub.cleaned + 1)
    return stub


def _make_paradigm(tmp_path, mode, job):
    paradigm = JointInference.__new__(JointInference)
    paradigm.workspace = str(tmp_path / "out")
    paradigm.hard_example_mining_mode = mode
    paradigm.system_metric_info = {}
    paradigm.kwargs = {"hard_example_mining_mode": mode}
    paradigm.dataset = SimpleNamespace(
        test_url="test.jsonl",
        load_data=lambda *args: SimpleNamespace(x=["sample-1"]),
    )
    if mode == "mining-free":
        modules = {"drafter": _make_cleanup_stub(), "verifier": _make_cleanup_stub()}
    else:
        modules = {
            "edgemodel": _make_cleanup_stub(),
            "cloudmodel": _make_cleanup_stub(),
            "hard_example_mining": {"method": "IBT", "param": {}},
        }
    paradigm.module_instances = modules
    paradigm.build_paradigm_job = lambda paradigm_type: job
    return paradigm, modules


def _make_job(mining_attr=_UNSET, infer_error=None):
    def inference(_data, **_kwargs):
        if infer_error is not None:
            raise infer_error
        return [False, "ok", {"simulation": {"routed_to": "edge"}}, None]

    attrs = {"inference": inference}
    if mining_attr is not _UNSET:
        attrs["hard_example_mining_algorithm"] = mining_attr
    return SimpleNamespace(**attrs)


# Preservation tests


def test_mining_mode_cleans_modules_and_mining_algorithm(tmp_path):
    """Mining-then-inference cleanup releases modules and mining algorithm."""
    mining = _make_cleanup_stub()
    paradigm, modules = _make_paradigm(
        tmp_path, "mining-then-inference", _make_job(mining_attr=mining)
    )
    results, _ = paradigm.run()
    assert len(results) == 1
    assert modules["edgemodel"].cleaned == 1
    assert modules["cloudmodel"].cleaned == 1
    assert mining.cleaned == 1


@pytest.mark.parametrize("mining_attr", [None, object()], ids=["none", "no_cleanup"])
def test_mining_free_preserves_none_or_no_cleanup_mining_attr(tmp_path, mining_attr):
    """Mining-free mode preserves handling when mining attr is None or lacks cleanup."""
    paradigm, modules = _make_paradigm(
        tmp_path, "mining-free", _make_job(mining_attr=mining_attr)
    )
    results, _ = paradigm.run()
    assert len(results) == 1
    assert modules["drafter"].cleaned == 1
    assert modules["verifier"].cleaned == 1


# Change tests


def test_mining_free_without_mining_attr_succeeds_and_cleans_up(tmp_path):
    """Mining-free cleanup succeeds when job lacks hard_example_mining_algorithm."""
    paradigm, modules = _make_paradigm(tmp_path, "mining-free", _make_job())
    results, _ = paradigm.run()
    assert len(results) == 1
    assert modules["drafter"].cleaned == 1
    assert modules["verifier"].cleaned == 1


@pytest.mark.parametrize("mode", ["mining-then-inference", "mining-free"])
def test_cleanup_runs_when_inference_raises(tmp_path, mode):
    """Module and mining cleanup run in finally even when inference raises."""
    mining = _make_cleanup_stub() if mode == "mining-then-inference" else _UNSET
    job = _make_job(mining_attr=mining, infer_error=RuntimeError("inference boom"))
    paradigm, modules = _make_paradigm(tmp_path, mode, job)

    with pytest.raises(RuntimeError, match="inference boom"):
        paradigm.run()

    for key, mod in modules.items():
        if key != "hard_example_mining":
            assert mod.cleaned == 1
    if mining is not _UNSET:
        assert mining.cleaned == 1
