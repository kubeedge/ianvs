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

"""Regression tests for incremental learning's hard-example training index."""

import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from core.testcasecontroller.algorithm.paradigm.incremental_learning.incremental_learning import (
    IncrementalLearning,
)
from core.testenvmanager.dataset.dataset import Dataset


def test_same_named_hard_examples_keep_their_own_labels(tmp_path, monkeypatch):
    """Read back the files referenced by the next training round."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    index = tmp_path / "index.txt"
    rows = []
    for camera, label in (("left", 0), ("right", 1)):
        image = tmp_path / camera / "0001.jpg"
        image.parent.mkdir()
        image.write_bytes(camera.encode())
        rows.append(f"{image} {label}\n")
    index.write_text("".join(rows), encoding="utf-8")

    job = Mock()
    job.inference.return_value = ({}, None, True)
    with patch.dict(os.environ):
        learning = IncrementalLearning(str(tmp_path), modules={}, dataset=Dataset({}))
        learning.build_paradigm_job = Mock(return_value=job)
        _, hard = learning._inference("model", str(index), 1)
        train_index = learning._get_train_dataset(hard, str(index))

    train = learning.dataset.load_data(train_index, "train")
    assert Path(train.x[0]) == tmp_path / "output/inference/hard_examples/1/0001.jpg"
    assert Path(train.x[1]).name == "0001.jpg"
    assert [(Path(path).read_bytes(), label) for path, label in zip(train.x, train.y)] == [
        (b"left", "0"),
        (b"right", "1"),
    ]
