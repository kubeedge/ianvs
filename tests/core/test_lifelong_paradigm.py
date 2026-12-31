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

import numpy as np
import pytest
from sedna.algorithms.seen_task_learning.task_definition.task_definition import (
    TaskDefinitionByDataAttr,
)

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


# Image and table data, read by the real Dataset and Sedna's parsers


class _DataJob(_InferenceJob):
    """Also keeps the data it was given."""

    def __init__(self):
        super().__init__()
        self.data = []

    def train(self, train_dataset):
        self.data.append(train_dataset)

    def evaluate(self, data, **kwargs):
        self.data.append(data)
        return super().evaluate(data, **kwargs)

    def inference_lifelong(self, data, **kwargs):
        self.data.append(data)
        return super().inference_lifelong(data, **kwargs)


def _paradigm_with_dataset(tmp_path, job, label=""):
    paradigm = _paradigm_with(tmp_path, job)
    paradigm.dataset = Dataset.__new__(Dataset)
    paradigm.dataset.label = label
    return paradigm


@pytest.fixture(name="image_index")
def fixture_image_index(tmp_path):
    lines = []
    for name in ("a", "b", "c", "d"):
        (tmp_path / f"{name}.png").write_bytes(name.encode())
        lines.append(f"{tmp_path / name}.png {tmp_path / name}_label.png\n")
    index = tmp_path / "index.txt"
    index.write_text("".join(lines), encoding="utf-8")
    return str(index)


@pytest.fixture(name="table")
def fixture_table(tmp_path):
    path = tmp_path / "comfort.csv"
    path.write_text("season,temperature,preference\n"
                    "summer,27.5,0\n"
                    "winter,19.0,2\n"
                    "summer,26.0,1\n"
                    "winter,20.5,2\n", encoding="utf-8")
    return str(path)


def test_unseen_images_are_saved_and_handed_on(tmp_path, image_index):
    job = _DataJob()
    paradigm = _paradigm_with_dataset(tmp_path, job)

    results, unseen = paradigm._inference("edge/index.pkl", image_index, 2)  # pylint: disable=protected-access

    assert results == [["pred"]] * 4
    assert [data.x.tolist() for data in job.data] == [
        [[f"{tmp_path / name}.png"]] for name in ("a", "b", "c", "d")]
    # SampleRegonitionDefault calls the second half of a batch unseen.
    assert isinstance(unseen.x, np.ndarray)
    assert unseen.x.tolist() == [[f"{tmp_path / name}.png"] for name in ("c", "d")]
    assert unseen.y.tolist() == [f"{tmp_path / name}_label.png" for name in ("c", "d")]
    saved = tmp_path / "output/inference/unseen_task_samples/2"
    assert sorted(os.listdir(saved)) == ["c.png", "d.png"]


def test_inference_predicts_every_row_of_a_table(tmp_path, table):
    job = _DataJob()
    paradigm = _paradigm_with_dataset(tmp_path, job, label="preference")

    results, _ = paradigm._inference("edge/index.pkl", table, 2)  # pylint: disable=protected-access

    assert results == [["pred"]] * 4
    assert [data.x.to_dict("records") for data in job.data] == [
        [{"season": "summer", "temperature": 27.5}],
        [{"season": "winter", "temperature": 19.0}],
        [{"season": "summer", "temperature": 26.0}],
        [{"season": "winter", "temperature": 20.5}],
    ]


def test_unseen_rows_stay_a_table_that_sedna_can_split_into_tasks(tmp_path, table):
    paradigm = _paradigm_with_dataset(tmp_path, _DataJob(), label="preference")

    _, unseen = paradigm._inference("edge/index.pkl", table, 2)  # pylint: disable=protected-access

    assert unseen.x.to_dict("records") == [
        {"season": "summer", "temperature": 26.0}, {"season": "winter", "temperature": 20.5}]
    assert unseen.y.tolist() == [1, 2]
    # A row has no files to save.
    assert os.listdir(tmp_path / "output/inference/unseen_task_samples/2") == []
    tasks, _, _ = TaskDefinitionByDataAttr(attribute=["season"])(unseen)
    assert [(task.entry, task.samples.y.tolist()) for task in tasks] == [
        ("summer", [1]), ("winter", [2])]


@pytest.mark.parametrize("step", ["_train", "_eval"])
def test_train_and_eval_read_a_table_with_its_label(tmp_path, monkeypatch, table, step):
    monkeypatch.setattr(
        "core.testcasecontroller.algorithm.paradigm.lifelong_learning."
        "lifelong_learning.get_metric_func", lambda metric: ("accuracy", None))
    job = _DataJob()
    paradigm = _paradigm_with_dataset(tmp_path, job, label="preference")

    getattr(paradigm, step)("cloud/index.pkl", table, 1)

    data, = job.data
    assert list(data.x.columns) == ["season", "temperature"]
    assert data.y.tolist() == [0, 2, 1, 2]


@pytest.mark.parametrize("label, message", [
    ("", "label must be provided"),
    ("prefrence", r"comfort\.csv is missing or has no column for dataset's label\(prefrence\)"),
])
@pytest.mark.parametrize("step", ["_train", "_eval", "_inference"])
def test_a_table_with_a_wrong_label_is_refused(tmp_path, monkeypatch, table, step, label, message):
    monkeypatch.setattr(
        "core.testcasecontroller.algorithm.paradigm.lifelong_learning."
        "lifelong_learning.get_metric_func", lambda metric: ("accuracy", None))
    paradigm = _paradigm_with_dataset(tmp_path, _DataJob(), label=label)

    with pytest.raises(ValueError, match=message):
        getattr(paradigm, step)("cloud/index.pkl", table, 1)


def test_a_missing_table_is_not_blamed_on_the_label_alone(tmp_path):
    paradigm = _paradigm_with_dataset(tmp_path, _DataJob(), label="preference")

    with pytest.raises(ValueError, match=r"gone\.csv is missing or has no column"):
        paradigm._load_data(str(tmp_path / "gone.csv"), "eval")  # pylint: disable=protected-access


def test_a_table_without_rows_is_read(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("season,temperature,preference\n", encoding="utf-8")
    paradigm = _paradigm_with_dataset(tmp_path, _DataJob(), label="preference")

    data = paradigm._load_data(str(path), "eval")  # pylint: disable=protected-access

    assert list(data.x.columns) == ["season", "temperature"]
    assert len(data.x) == len(data.y) == 0
