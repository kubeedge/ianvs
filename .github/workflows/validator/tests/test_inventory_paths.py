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

"""Tests for change detection over the paths Git reports for a diff."""

import subprocess

import pytest

from services import inventory_loader


INVENTORY = """examples:
- name: simple_qa_singletask_learning
  example: "llm_simple_qa"
  status: active
  python_version: "3.8"
  path: "examples/llm_simple_qa"
  readme_file: "examples/llm_simple_qa/README.md"
  benchmark_file: "examples/llm_simple_qa/benchmarkingjob.yaml"
  requirements_file: null
"""


def _git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=str(repo), check=True, capture_output=True, text=True
    ).stdout.strip()


def _repository(repo):
    _git(repo, "init", "-q", ".")
    _git(repo, "config", "user.email", "validator@example.com")
    _git(repo, "config", "user.name", "validator")
    # Pin the two settings the assertions depend on, so a developer's own Git
    # configuration cannot decide whether this regression test can fail.
    _git(repo, "config", "core.quotePath", "true")
    _git(repo, "config", "diff.renames", "true")
    inventory = repo / inventory_loader.DEFAULT_INVENTORY_PATH
    inventory.parent.mkdir(parents=True)
    inventory.write_text(INVENTORY, encoding="utf-8")
    example = repo / "examples" / "llm_simple_qa"
    example.mkdir(parents=True)
    (example / "benchmarkingjob.yaml").write_text(
        "benchmarkingjob:\n  name: job\n", encoding="utf-8"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    return inventory


@pytest.mark.parametrize(
    "file_name",
    [
        "variant.yaml",
        "\u914d\u7f6e.yaml",
        "back\\slash.yaml",
        "tab\there.yaml",
        "new\nline.yaml",
        "quote\"mark.yaml",
    ],
)
def test_change_detection_keeps_the_real_path(tmp_path, monkeypatch, file_name):
    """A changed example file is selected whatever Git would quote in its output."""
    inventory = _repository(tmp_path)
    base = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "examples" / "llm_simple_qa" / file_name).write_text(
        "a: b\n", encoding="utf-8"
    )
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "change")
    head = _git(tmp_path, "rev-parse", "HEAD")

    monkeypatch.chdir(tmp_path)
    report = inventory_loader.detect_changes(
        base, head, inventory_loader.MODE_STATIC, inventory
    )

    assert "examples/llm_simple_qa/" + file_name in report["changed_files"]
    assert report["examples_changed"] is True
    assert report["head_validation_matrix"] == [
        {
            "selector": "examples/llm_simple_qa/benchmarkingjob.yaml",
            "python_version": "3.8",
        }
    ]


def test_change_detection_still_ignores_unrelated_files(tmp_path, monkeypatch):
    """A path outside the registered example keeps the selection empty."""
    inventory = _repository(tmp_path)
    base = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "notes.md").write_text("text\n", encoding="utf-8")
    (tmp_path / "examples" / "other").mkdir()
    (tmp_path / "examples" / "other" / "\u914d\u7f6e.yaml").write_text(
        "a: b\n", encoding="utf-8"
    )
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "unrelated")
    head = _git(tmp_path, "rev-parse", "HEAD")

    monkeypatch.chdir(tmp_path)
    report = inventory_loader.detect_changes(
        base, head, inventory_loader.MODE_STATIC, inventory
    )

    assert report["changed_files"] == ["examples/other/\u914d\u7f6e.yaml"]
    assert report["examples_changed"] is False


def test_change_detection_keeps_a_renamed_example_path(tmp_path, monkeypatch):
    """A rename is reported as its new name, quoted or not, and still selects."""
    inventory = _repository(tmp_path)
    example = tmp_path / "examples" / "llm_simple_qa"
    (example / "variant.yaml").write_text("a: b\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "add variant")
    base = _git(tmp_path, "rev-parse", "HEAD")
    (example / "variant.yaml").rename(example / "\u914d\u7f6e.yaml")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "rename")
    head = _git(tmp_path, "rev-parse", "HEAD")

    monkeypatch.chdir(tmp_path)
    report = inventory_loader.detect_changes(
        base, head, inventory_loader.MODE_STATIC, inventory
    )

    assert report["changed_files"] == ["examples/llm_simple_qa/\u914d\u7f6e.yaml"]
    assert report["examples_changed"] is True
