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

"""Pins S3: the initial-training flag set by LifelongLearning._train
(core/testcasecontroller/algorithm/paradigm/lifelong_learning/lifelong_learning.py).

Sedna builds the knowledge base when HAS_COMPLETED_INITIAL_TRAINING is
'False' and updates an existing one when it is 'True'. The default mode trains
first in round 1; no-inference and hard-example-mining train first in round 0.

Preservation tests pass on the unmodified code and must still pass after S3.
Change tests fail on the unmodified code and pass after S3.
"""

import os

import joblib
import pytest
from sedna.algorithms.seen_task_learning.artifact import Model, TaskGroup
from sedna.common.class_factory import ClassFactory, ClassType
from sedna.datasources import BaseDataSource

from core.testcasecontroller.algorithm.module import Module
from core.testcasecontroller.algorithm.paradigm.lifelong_learning.lifelong_learning import (
    LifelongLearning,
)
from core.testenvmanager.dataset import Dataset


class _RecordingJob:
    """Stands in for Sedna's LifelongLearning; records the flag at train time."""

    def __init__(self, seen):
        self.seen = seen

    cloud_task_index = "cloud/index.pkl"

    def train(self, train_dataset):
        self.seen.append(os.environ["HAS_COMPLETED_INITIAL_TRAINING"])
        # Sedna 0.6 train() returns the per-task model results, not the index.
        return {"real_model": "checkpoint.pth"}


def _flag_for(tmp_path, monkeypatch, mode, rounds, index_exists=True):
    monkeypatch.delenv("HAS_COMPLETED_INITIAL_TRAINING", raising=False)
    index = tmp_path / "cloud_index.pkl"
    if index_exists:
        index.write_bytes(b"")
    paradigm = LifelongLearning.__new__(LifelongLearning)
    paradigm.workspace = str(tmp_path)
    metric = {"name": "accuracy"}
    if mode is not None:
        metric["mode"] = mode
    paradigm.model_eval_config = {"model_metric": metric}
    seen = []
    paradigm.build_paradigm_job = lambda paradigm_type: _RecordingJob(seen)

    paradigm._train(str(index), object(), rounds)  # pylint: disable=protected-access

    return seen[0]


# Preservation tests


@pytest.mark.parametrize("mode, rounds, expected", [
    (None, 2, "True"),
    (None, 3, "True"),
    ("no-inference", 0, "False"),
    ("no-inference", 1, "True"),
    ("no-inference", 2, "True"),
    ("hard-example-mining", 0, "False"),
    ("hard-example-mining", 1, "True"),
])
def test_flag_unchanged_where_already_correct(tmp_path, monkeypatch, mode, rounds, expected):
    assert _flag_for(tmp_path, monkeypatch, mode, rounds) == expected


# Change tests


def test_default_mode_first_round_is_initial_training(tmp_path, monkeypatch):
    assert _flag_for(tmp_path, monkeypatch, None, 1) == "False"


@pytest.mark.parametrize("mode, rounds", [(None, 2), ("no-inference", 1)])
def test_missing_index_file_is_initial_training(tmp_path, monkeypatch, mode, rounds):
    assert _flag_for(tmp_path, monkeypatch, mode, rounds, index_exists=False) == "False"


class _InferenceJob:
    """Stands in for IanvsLifelongLearning in _inference() and _eval()."""

    cloud_task_index = "cloud/index.pkl"

    def __init__(self):
        self.calls = []

    def detect_unseen_samples(self, data, **kwargs):
        return []

    def inference_lifelong(self, data, **kwargs):
        self.calls.append(kwargs)
        return ["pred"], False, []

    def evaluate(self, data, **kwargs):
        return {"accuracy": 0.5}


class _Dataset:
    def load_data(self, *args, **kwargs):
        data = type("Data", (), {})()
        data.x, data.y = [["a.png"], ["b.png"]], [["a_y.png"], ["b_y.png"]]
        return data


def _paradigm_with(tmp_path, job, mode=None):
    paradigm = LifelongLearning.__new__(LifelongLearning)
    paradigm.workspace = str(tmp_path)
    metric = {"name": "accuracy"}
    if mode is not None:
        metric["mode"] = mode
    paradigm.model_eval_config = {"model_metric": metric, "threshold": 0, "operator": "<"}
    paradigm.dataset = _Dataset()
    paradigm.build_paradigm_job = lambda paradigm_type: job
    return paradigm


def test_inference_uses_inference_lifelong(tmp_path):
    job = _InferenceJob()
    paradigm = _paradigm_with(tmp_path, job)

    results, unseen = paradigm._inference("edge/index.pkl", "index.txt", 2)  # pylint: disable=protected-access

    assert results == [["pred"], ["pred"]]
    assert len(unseen.x) == 0
    assert job.calls == [{"detect_unseen": False}, {"detect_unseen": False}]


def test_eval_returns_the_cloud_task_index(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "core.testcasecontroller.algorithm.paradigm.lifelong_learning."
        "lifelong_learning.get_metric_func", lambda metric: ("accuracy", None))
    paradigm = _paradigm_with(tmp_path, _InferenceJob())

    index = paradigm._eval("cloud/index.pkl", "index.txt", 1)  # pylint: disable=protected-access

    assert index == "cloud/index.pkl"


def test_train_returns_the_cloud_task_index(tmp_path):
    paradigm = LifelongLearning.__new__(LifelongLearning)
    paradigm.workspace = str(tmp_path)
    paradigm.model_eval_config = {"model_metric": {"name": "accuracy"}}
    paradigm.build_paradigm_job = lambda paradigm_type: _RecordingJob([])

    index = paradigm._train("previous/index.pkl", object(), 1)  # pylint: disable=protected-access

    assert index == "cloud/index.pkl"


# _inference() with the real job, dataset and module classes


@ClassFactory.register(ClassType.UTD)
class _ByIndexRecognizer:
    """Marks the samples at `unseen` as unseen, returned last one first."""

    calls = []

    def __init__(self, task_index, unseen=(), **kwargs):
        self.unseen = unseen

    def __call__(self, samples, **kwargs):
        self.calls.append((len(samples.x), kwargs))
        seen, unseen = BaseDataSource(data_type="test"), BaseDataSource(data_type="test")
        seen.x = [list(x) for i, x in enumerate(samples.x) if i not in self.unseen]
        unseen.x = [list(samples.x[i]) for i in sorted(self.unseen, reverse=True)]
        return seen, unseen


@ClassFactory.register(ClassType.UTD)
class _FailingRecognizer:
    def __init__(self, task_index, **kwargs):
        pass

    def __call__(self, samples):
        raise RuntimeError("recognizer failed")


class _Predictor:
    calls = []

    def predict(self, x, **kwargs):
        self.calls.append(len(x))
        return [os.path.basename(sample[0]) for sample in x]


def _run_inference(tmp_path, monkeypatch, samples, recognizer=None, mode=None, **params):
    """Run _inference() on `samples` image/depth pairs."""
    # _inference() sets these for Sedna; let monkeypatch restore them.
    for name in ("INFERENCE_RESULT_DIR", "OUTPUT_URL", "MODEL_URLS", "LOCAL_TEST"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("BACKEND_TYPE", "BASE")
    monkeypatch.setenv("EDGE_OUTPUT_URL", str(tmp_path / "edge"))
    monkeypatch.setattr(_ByIndexRecognizer, "calls", [])
    monkeypatch.setattr(_Predictor, "calls", [])

    lines = []
    for i in range(samples):
        files = [tmp_path / f"{i}.png", tmp_path / f"{i}-depth.png"]
        for file in files:
            file.touch()
        lines.append(f"{files[0]} {files[1]} label-{i}\n")
    data_index = tmp_path / "eval.txt"
    data_index.write_text("".join(lines))

    group = TaskGroup("task", [])
    group.model = Model(0, "task", _Predictor(), {})
    task_index = str(tmp_path / "index.pkl")
    joblib.dump({"seen_task": {"extractor": [1], "task_groups": [group]}}, task_index)

    modules = {}
    if recognizer:
        module = Module({"type": "unseen_sample_recognition", "name": recognizer})
        module.hyperparameters = params
        modules[module.type] = module
    paradigm = LifelongLearning(str(tmp_path / "workspace"), dataset=Dataset, modules=modules,
                                model_eval={"model_metric": {"mode": mode} if mode else {}})

    return paradigm._inference(task_index, str(data_index), 2)  # pylint: disable=protected-access


@pytest.mark.parametrize("samples, unseen", [
    (4, [0, 1, 2, 3]),
    (4, []),
    (4, [0, 2]),
    (1, [0]),
    (1, []),
])
def test_inference_uses_configured_recognizer(tmp_path, monkeypatch, samples, unseen):
    results, unseen_samples = _run_inference(
        tmp_path, monkeypatch, samples, "_ByIndexRecognizer", unseen=unseen)

    assert unseen_samples.y.tolist() == [f"label-{i}" for i in unseen]
    assert [os.path.basename(x[0]) for x in unseen_samples.x] == [f"{i}.png" for i in unseen]
    assert results == [[f"{i}.png"] for i in range(samples)]
    assert _ByIndexRecognizer.calls == [(samples, {})]
    assert _Predictor.calls == [1] * samples


def test_inference_passes_mode_to_recognizer(tmp_path, monkeypatch):
    _run_inference(tmp_path, monkeypatch, 2, "_ByIndexRecognizer", mode="hard-example-mining")

    assert _ByIndexRecognizer.calls == [(2, {"mode": "hard-example-mining"})]


def test_inference_defaults_to_sedna_recognizer(tmp_path, monkeypatch):
    _, unseen_samples = _run_inference(tmp_path, monkeypatch, 4)

    assert unseen_samples.y.tolist() == ["label-2", "label-3"]


def test_inference_raises_when_recognizer_fails(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="recognizer failed"):
        _run_inference(tmp_path, monkeypatch, 4, "_FailingRecognizer")
