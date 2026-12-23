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

"""Dataset file formats are matched without regard to extension case."""

import pytest

from core.common import utils
from core.testenvmanager.dataset.dataset import Dataset


@pytest.mark.parametrize("filename, expected", [
    ("index.txt", "txt"),
    ("INDEX.TXT", "txt"),
    ("train.CSV", "csv"),
    ("data.JSON", "json"),
    ("samples.JSONL", "jsonl"),
    ("metadata.json", "jsonforllm"),
    ("METADATA.JSON", "jsonforllm"),
])
def test_get_file_format_ignores_extension_case(filename, expected):
    assert utils.get_file_format(filename) == expected


def test_dataset_accepts_uppercase_index_extension(tmp_path):
    index = tmp_path / "INDEX.TXT"
    index.write_text("sample.png sample.png\n", encoding="utf-8")

    dataset = Dataset({"test_index": str(index)})

    assert dataset.test_index == str(index)
