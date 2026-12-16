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

"""Unit tests for the ianvs CLI entrypoint (core/cmd/benchmarking.py)."""

import sys

import pytest

from core.cmd import benchmarking


def test_no_args_prints_help_and_exits(monkeypatch, capsys):
    """Running ianvs with no arguments prints usage and exits with code 1."""
    monkeypatch.setattr(sys, "argv", ["ianvs"])

    with pytest.raises(SystemExit) as exc_info:
        benchmarking.main()

    assert exc_info.value.code == 1
    assert "usage: ianvs" in capsys.readouterr().err


def test_missing_file_argument_after_flag_exits_with_usage_error(monkeypatch, capsys):
    """Running ianvs -f without a path fails cleanly in argparse."""
    monkeypatch.setattr(sys, "argv", ["ianvs", "-f"])

    with pytest.raises(SystemExit) as exc_info:
        benchmarking.main()

    assert exc_info.value.code == 2
    assert "expected one argument" in capsys.readouterr().err


@pytest.mark.parametrize("bad_path", ["", "nonexistent_benchmarkingjob.yaml"])
def test_empty_or_missing_config_path_exits_cleanly(monkeypatch, tmp_path, bad_path):
    """Empty or missing config paths exit with a local-file-not-found message."""
    target = str(tmp_path / bad_path) if bad_path else bad_path
    monkeypatch.setattr(sys, "argv", ["ianvs", "-f", target])

    with pytest.raises(SystemExit) as exc_info:
        benchmarking.main()

    assert "not found benchmarking config" in str(exc_info.value)


@pytest.mark.parametrize(
    "yaml_content",
    [
        "",
        "# comment only\n",
        "- item1\n- item2\n",
        "other_key:\n  name: test\n",
    ],
)
def test_empty_or_invalid_root_yaml_raises_clear_error(monkeypatch, tmp_path, yaml_content):
    """Empty, non-mapping, or key-missing YAML fails with a clear mapping error."""
    cfg = tmp_path / "invalid.yaml"
    cfg.write_text(yaml_content, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["ianvs", "-f", str(cfg)])

    with pytest.raises(RuntimeError, match="must be a YAML mapping containing 'benchmarkingjob'"):
        benchmarking.main()


@pytest.mark.parametrize(
    "yaml_content",
    [
        "benchmarkingjob:\n",
        "benchmarkingjob:\n  - not_a_dict\n",
    ],
)
def test_non_mapping_benchmarkingjob_section_raises_clear_error(
    monkeypatch, tmp_path, yaml_content
):
    """A null or non-dict benchmarkingjob section fails with a section mapping error."""
    cfg = tmp_path / "bad_section.yaml"
    cfg.write_text(yaml_content, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["ianvs", "-f", str(cfg)])

    with pytest.raises(RuntimeError, match="'benchmarkingjob' section must be a mapping"):
        benchmarking.main()


def test_valid_config_runs_benchmarking_job(monkeypatch, tmp_path):
    """A valid YAML config instantiates BenchmarkingJob with its section and runs it."""
    cfg = tmp_path / "valid.yaml"
    cfg.write_text("benchmarkingjob:\n  name: demo\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["ianvs", "-f", str(cfg)])

    captured = {}

    # pylint: disable=too-few-public-methods
    class BenchmarkingJob:
        """Minimal test double capturing job config and execution."""

        def __init__(self, config):
            captured["config"] = config

        def run(self):
            """Record that run() was invoked."""
            captured["ran"] = True

    monkeypatch.setattr(benchmarking, "BenchmarkingJob", BenchmarkingJob)

    benchmarking.main()

    assert captured == {"config": {"name": "demo"}, "ran": True}


def test_sandbox_config_overlay_runs_benchmarking_job(monkeypatch, tmp_path):
    """Running ianvs -f job.yaml -s sandbox.yaml merges sandbox blocks after validation."""
    job_cfg = tmp_path / "job.yaml"
    job_cfg.write_text(
        "benchmarkingjob:\n"
        "  name: demo\n"
        "  sandbox_profile:\n"
        "    enabled: false\n",
        encoding="utf-8",
    )
    sandbox_cfg = tmp_path / "sandbox.yaml"
    sandbox_cfg.write_text(
        "sandbox_profile:\n"
        "  enabled: true\n"
        "simulation:\n"
        "  enabled: true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["ianvs", "-f", str(job_cfg), "-s", str(sandbox_cfg)])

    captured = {}

    # pylint: disable=too-few-public-methods
    class BenchmarkingJob:
        """Minimal test double capturing merged job config and execution."""

        def __init__(self, config):
            captured["config"] = config

        def run(self):
            """Record that run() was invoked."""
            captured["ran"] = True

    monkeypatch.setattr(benchmarking, "BenchmarkingJob", BenchmarkingJob)

    benchmarking.main()

    assert captured == {
        "config": {
            "name": "demo",
            "sandbox_profile": {"enabled": True},
            "simulation": {"enabled": True},
        },
        "ran": True,
    }
