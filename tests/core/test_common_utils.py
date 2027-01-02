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

"""Tests for core.common.utils."""

from core.common.utils import get_file_format


def test_get_file_format_lowercases_extension():
    assert get_file_format("index.txt") == "txt"
    assert get_file_format("INDEX.TXT") == "txt"
    assert get_file_format("/tmp/data.CSV") == "csv"
    assert get_file_format("/tmp/samples.JsonL") == "jsonl"


def test_get_file_format_recognizes_metadata_case_insensitively():
    assert get_file_format("/tmp/metadata.json") == "jsonforllm"
    assert get_file_format("/tmp/METADATA.JSON") == "jsonforllm"
    assert get_file_format("/tmp/MetaData.Json") == "jsonforllm"
