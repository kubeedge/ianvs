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

"""Unit tests for core.testenvmanager.dataset.utils."""

import numpy as np
import pytest
from sedna.datasources import BaseDataSource

from core.testenvmanager.dataset.utils import read_data_from_file_to_npy


@pytest.mark.parametrize(
    "labels",
    [
        ["0", "1"],
        [0, 1],
        np.array(["0", "1"]),
        np.array([0, 1], dtype=np.int64),
    ],
)
def test_read_data_from_file_to_npy_supports_python_and_numpy_labels(tmp_path, labels):
    """Ensure Python-native and NumPy scalar labels produce concatenated int32 arrays."""
    file_a = tmp_path / "a.npy"
    file_b = tmp_path / "b.npy"
    np.save(file_a, np.ones((2, 3), dtype=np.float32))
    np.save(file_b, np.zeros((4, 3), dtype=np.float32))

    datasource = BaseDataSource(data_type="train")
    datasource.x = [str(file_a), str(file_b)] if isinstance(labels, list) else np.array(
        [str(file_a), str(file_b)]
    )
    datasource.y = labels

    x_train, y_train = read_data_from_file_to_npy(datasource)

    assert x_train.shape == (6, 3)
    assert y_train.shape == (6,)
    assert y_train.dtype == np.int32
    assert np.array_equal(y_train, np.array([0, 0, 1, 1, 1, 1], dtype=np.int32))


@pytest.mark.parametrize(
    "empty_x,empty_y",
    [
        ([], []),
        (np.array([]), np.array([])),
    ],
)
def test_read_data_from_file_to_npy_handles_empty_datasource(empty_x, empty_y):
    """Ensure empty list- or array-backed datasources return empty arrays cleanly."""
    datasource = BaseDataSource(data_type="train")
    datasource.x = empty_x
    datasource.y = empty_y

    x_train, y_train = read_data_from_file_to_npy(datasource)

    assert x_train.size == 0
    assert y_train.size == 0
    assert y_train.dtype == np.int32
    