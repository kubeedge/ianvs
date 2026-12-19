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

"""Unit tests for rename_keys_jsonl in core.testenvmanager.dataset.utils."""

import json

import pytest

from core.testenvmanager.dataset.utils import rename_keys_jsonl


def _read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.mark.parametrize(
    "rows",
    [
        [{"id": 1, "question": "What is 2+2?", "answer": "4"}],
        [{"answer": "4", "question": "What is 2+2?"}],
        [
            {"id": 1, "question": "What is 2+2?", "answer": "4"},
            {"question": "q", "answer": "a", "id": 2},
        ],
        [
            {"question": "q", "answer": "a", "id": 2},
            {"id": 1, "question": "What is 2+2?", "answer": "4"},
        ],
    ],
)
def test_preserves_existing_target_keys_regardless_of_order_or_metadata(tmp_path, rows):
    """Files whose rows already contain question and answer are left untouched."""
    path = tmp_path / "data.jsonl"
    original = "\n".join(json.dumps(row) for row in rows) + "\n"
    path.write_text(original, encoding="utf-8")

    rename_keys_jsonl(str(path))

    assert path.read_text(encoding="utf-8") == original
    assert _read_jsonl(path) == rows


def test_renames_legacy_two_key_and_known_alias_rows(tmp_path):
    """Legacy 2-key rows and prompt/instruction-response rows normalize cleanly."""
    path = tmp_path / "legacy.jsonl"
    rows = [
        {"content": "q1", "summary": "a1"},
        {"id": 7, "prompt": "q2", "response": "a2"},
        {"id": 9, "instruction": "What is edge AI?", "response": "AI near the data source."},
        {"response": "a3", "instruction": "q3"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    rename_keys_jsonl(str(path))

    assert _read_jsonl(path) == [
        {"question": "q1", "answer": "a1"},
        {"id": 7, "question": "q2", "answer": "a2"},
        {"id": 9, "question": "What is edge AI?", "answer": "AI near the data source."},
        {"question": "q3", "answer": "a3"},
    ]


def test_mixed_schema_preserves_valid_row_and_renames_other_row(tmp_path):
    """A valid row with metadata is not clobbered when another row needs renaming."""
    path = tmp_path / "mixed.jsonl"
    rows = [
        {"id": 1, "question": "What is 2+2?", "answer": "4"},
        {"content": "q2", "summary": "a2"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    rename_keys_jsonl(str(path))

    assert _read_jsonl(path) == [
        {"id": 1, "question": "What is 2+2?", "answer": "4"},
        {"question": "q2", "answer": "a2"},
    ]


@pytest.mark.parametrize(
    "bad_row",
    [
        {"question": "only-q", "other": "a"},
        {"answer": "only-a", "other": "q"},
        {"id": 1, "content": "q", "summary": "a"},
        {"prompt": "p", "instruction": "i", "response": "r"},
        {"single_key": "value"},
        ["not", "a", "dict"],
    ],
)
def test_rejects_ambiguous_or_invalid_rows_without_modifying_source(tmp_path, bad_row):
    """Partial targets, >2 unknown keys, <2 keys, or non-dicts fail safely."""
    path = tmp_path / "bad.jsonl"
    original = (
        json.dumps({"content": "q1", "summary": "a1"})
        + "\n"
        + json.dumps(bad_row)
        + "\n"
    )
    path.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError):
        rename_keys_jsonl(str(path))

    assert path.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob("*.jsonl")) == [path]


def test_invalid_json_on_later_line_cleans_up_and_preserves_source(tmp_path):
    """Malformed JSON mid-file leaves the source unchanged and leaks no temp files."""
    path = tmp_path / "broken.jsonl"
    original = '{"content": "q1", "summary": "a1"}\n{not valid json\n'
    path.write_text(original, encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        rename_keys_jsonl(str(path))

    assert path.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob("*.jsonl")) == [path]


def test_empty_or_whitespace_file_raises_runtime_error(tmp_path):
    """Empty or whitespace-only JSONL files raise RuntimeError."""
    path = tmp_path / "empty.jsonl"
    path.write_text("   \n\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="empty"):
        rename_keys_jsonl(str(path))


def test_cleans_up_temp_file_when_write_phase_fails(tmp_path, monkeypatch):
    """Temp files created during Pass 2 are removed if os.replace fails."""
    path = tmp_path / "replace_fail.jsonl"
    original = '{"content": "q1", "summary": "a1"}\n'
    path.write_text(original, encoding="utf-8")

    def _boom(_src, _dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(
        "core.testenvmanager.dataset.utils.os.replace",
        _boom,
    )

    with pytest.raises(OSError, match="simulated replace failure"):
        rename_keys_jsonl(str(path))

    assert path.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob("*.jsonl")) == [path]
