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

"""Unit tests for the `ianvs --dry-run` CLI flag and BenchmarkingJob.dry_run()."""

import logging
import sys
from unittest.mock import MagicMock, patch

import pytest
import yaml

from core.cmd import benchmarking
from core.cmd.obj import BenchmarkingJob
from core.common.log import LOGGER
from core.testcasecontroller.algorithm import Algorithm


@pytest.fixture(name="ianvs_logs")
def fixture_ianvs_logs(caplog):
    """The ianvs logger does not propagate; let caplog see it for one test."""
    LOGGER.propagate = True
    caplog.set_level(logging.INFO, logger=LOGGER.name)
    yield caplog
    LOGGER.propagate = False


def _write_yaml(path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _create_job_files(
    tmp_path,
    *,
    include_sandbox=False,
    sandbox_enabled=True,
    include_testenv=True,
    include_rank=True,
    third_party_packages=None,
    paradigm="singletasklearning",
    extra_algo=None,
):
    train_file = tmp_path / "train.jsonl"
    test_file = tmp_path / "test.jsonl"
    train_file.write_text('{"question": "q", "answer": "a"}\n', encoding="utf-8")
    test_file.write_text('{"question": "q", "answer": "a"}\n', encoding="utf-8")

    testenv_path = _write_yaml(
        tmp_path / "testenv.yaml",
        {
            "testenv": {
                "dataset": {
                    "train_data": str(train_file),
                    "test_data": str(test_file),
                },
                "metrics": [{"name": "accuracy", "url": str(tmp_path / "acc.py")}],
            }
        },
    )

    algo_cfg = {
        "algorithm": {
            "paradigm_type": paradigm,
            "modules": [
                {
                    "type": "basemodel",
                    "name": "DummyModel",
                    "url": str(tmp_path / "does_not_get_imported.py"),
                    "hyperparameters": [
                        {"lr": {"values": [0.1, 0.01]}},
                        {"epochs": {"values": [1, 2]}},
                    ],
                }
            ],
        }
    }
    if third_party_packages is not None:
        algo_cfg["algorithm"]["third_party_packages"] = third_party_packages
    algo_path = _write_yaml(tmp_path / "algorithm.yaml", algo_cfg)

    algorithms = [{"name": "demo_algo", "url": str(algo_path)}]
    if extra_algo is not None:
        algorithms.append(extra_algo)

    job_body = {
        "name": "demo_job",
        "workspace": str(tmp_path / "workspace"),
        "test_object": {"type": "algorithms", "algorithms": algorithms},
    }
    if include_testenv:
        job_body["testenv"] = str(testenv_path)
    if include_rank:
        job_body["rank"] = {
            "sort_by": [{"accuracy": "descend"}],
            "visualization": {"mode": "selected_only", "method": "print_table"},
            "selected_dataitem": {
                "paradigms": ["all"],
                "modules": ["all"],
                "hyperparameters": ["all"],
                "metrics": ["all"],
            },
            "save_mode": "selected_and_all",
        }
    if include_sandbox:
        job_body["simulation"] = {"cloud_number": 1, "edge_number": 1}
        job_body["sandbox_profile"] = {"enabled": sandbox_enabled}
        job_body["device_simulation"] = {
            "max_memory_mb": 2048,
            "max_cpu_cores": 2,
            "network_bandwidth_mbps": 50,
            "network_latency_ms": 20,
        }

    job_path = _write_yaml(tmp_path / "benchmarkingjob.yaml", {"benchmarkingjob": job_body})
    return job_path, job_body, train_file, test_file


def test_parser_supports_dry_run_flag(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ianvs", "-f", "job.yaml"])
    args = benchmarking._generate_parser().parse_args()  # pylint: disable=protected-access
    assert args.dry_run is False

    monkeypatch.setattr(sys, "argv", ["ianvs", "-f", "job.yaml", "--dry-run"])
    args = benchmarking._generate_parser().parse_args()  # pylint: disable=protected-access
    assert args.dry_run is True

    monkeypatch.setattr(sys, "argv", ["ianvs", "-f", "job.yaml", "-s", "sandbox.yaml", "--dry-run"])
    args = benchmarking._generate_parser().parse_args()  # pylint: disable=protected-access
    assert args.dry_run is True
    assert args.sandbox_config_file == "sandbox.yaml"


def test_cli_dry_run_calls_dry_run_not_run(tmp_path, monkeypatch):
    job_path, _, _, _ = _create_job_files(tmp_path)
    fake_job = MagicMock()
    mock_cls = MagicMock(return_value=fake_job)
    mock_cls.__name__ = "BenchmarkingJob"
    monkeypatch.setattr(sys, "argv", ["ianvs", "-f", str(job_path), "--dry-run"])

    with patch.object(benchmarking, "BenchmarkingJob", mock_cls):
        benchmarking.main()

    fake_job.dry_run.assert_called_once_with()
    fake_job.run.assert_not_called()


def test_cli_without_dry_run_calls_run_not_dry_run(tmp_path, monkeypatch):
    job_path, _, _, _ = _create_job_files(tmp_path)
    fake_job = MagicMock()
    mock_cls = MagicMock(return_value=fake_job)
    mock_cls.__name__ = "BenchmarkingJob"
    monkeypatch.setattr(sys, "argv", ["ianvs", "-f", str(job_path)])

    with patch.object(benchmarking, "BenchmarkingJob", mock_cls):
        benchmarking.main()

    fake_job.run.assert_called_once_with()
    fake_job.dry_run.assert_not_called()


def test_cli_dry_run_merges_sandbox_config_file(tmp_path, monkeypatch):
    job_path, _, _, _ = _create_job_files(tmp_path)
    sandbox_path = _write_yaml(
        tmp_path / "sandbox.yaml",
        {
            "simulation": {"cloud_number": 1, "edge_number": 2},
            "sandbox_profile": {"enabled": True},
            "device_simulation": {"max_memory_mb": 4096, "max_cpu_cores": 2},
        },
    )
    monkeypatch.setattr(
        sys, "argv", ["ianvs", "-f", str(job_path), "-s", str(sandbox_path), "--dry-run"]
    )
    captured = {}

    class _FakeJob:
        __name__ = "BenchmarkingJob"

        def __init__(self, cfg):
            captured["cfg"] = cfg

        def dry_run(self):
            captured["dry_run"] = True

        def run(self):
            raise AssertionError("run() must not be called in --dry-run mode")

    _FakeJob.__name__ = "BenchmarkingJob"

    with patch.object(benchmarking, "BenchmarkingJob", _FakeJob):
        benchmarking.main()

    assert captured["dry_run"] is True
    assert captured["cfg"]["simulation"] == {"cloud_number": 1, "edge_number": 2}
    assert captured["cfg"]["sandbox_profile"] == {"enabled": True}


def test_cli_dry_run_without_config_file_exits_nonzero(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ianvs", "--dry-run"])
    with pytest.raises(SystemExit):
        benchmarking.main()


def test_cli_dry_run_with_missing_file_exits_nonzero(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ianvs", "-f", str(tmp_path / "missing.yaml"), "--dry-run"])
    with pytest.raises(SystemExit):
        benchmarking.main()


def test_benchmarkingjob_dry_run_expands_grid_and_skips_side_effects(tmp_path, ianvs_logs):
    _, job_body, train_file, test_file = _create_job_files(
        tmp_path,
        third_party_packages=[{"name": "fake_pkg", "url": str(tmp_path / "not_loaded.py")}],
    )
    job = BenchmarkingJob(job_body)
    original_workspace = job.workspace

    with patch.object(job.test_env, "prepare") as mock_prepare, \
            patch.object(job.rank, "save") as mock_save, \
            patch.object(job.rank, "plot") as mock_plot, \
            patch("core.cmd.obj.benchmarkingjob.build_simulation_environment") as mock_build_sim, \
            patch(
                "core.cmd.obj.benchmarkingjob.destroy_simulation_environment"
            ) as mock_destroy_sim, \
            patch("core.common.utils.load_module") as mock_load_module:
        summary = job.dry_run()
        # Verify idempotency (self.workspace is not mutated)
        job.dry_run()

    assert job.workspace == original_workspace
    assert summary["job"] == "demo_job"
    assert summary["workspace"] == str(tmp_path / "workspace" / "demo_job")
    assert summary["dataset"] == {"train": str(train_file), "test": str(test_file)}
    assert summary["sandbox"] == "disabled"
    assert len(summary["test_cases"]) == 4
    assert summary["test_cases"][0]["hyperparameters"] == {
        "basemodel-lr": 0.1,
        "basemodel-epochs": 1,
    }
    mock_prepare.assert_not_called()
    mock_save.assert_not_called()
    mock_plot.assert_not_called()
    mock_build_sim.assert_not_called()
    mock_destroy_sim.assert_not_called()
    mock_load_module.assert_not_called()
    assert any("Dry run summary:" in rec.getMessage() for rec in ianvs_logs.records)


def test_benchmarkingjob_dry_run_reports_enabled_sandbox(tmp_path):
    _, job_body, _, _ = _create_job_files(tmp_path, include_sandbox=True, sandbox_enabled=True)
    job = BenchmarkingJob(job_body)
    summary = job.dry_run()

    assert summary["sandbox"] == (
        "enabled (cloud=1, edge=1, memory=2048MB, cpu=2, network=50mbps-20ms)"
    )


def test_benchmarkingjob_dry_run_reports_disabled_sandbox_when_enabled_false(tmp_path):
    _, job_body, _, _ = _create_job_files(tmp_path, include_sandbox=True, sandbox_enabled=False)
    job = BenchmarkingJob(job_body)
    summary = job.dry_run()

    assert summary["sandbox"] == "disabled"


def test_benchmarkingjob_dry_run_reports_multiple_paradigms_in_sandbox(tmp_path):
    second_algo_path = _write_yaml(
        tmp_path / "algorithm2.yaml",
        {
            "algorithm": {
                "paradigm_type": "jointinference",
                "modules": [{"type": "basemodel", "name": "M2", "url": str(tmp_path / "m2.py")}],
            }
        },
    )
    _, job_body, _, _ = _create_job_files(
        tmp_path,
        include_sandbox=True,
        sandbox_enabled=True,
        extra_algo={"name": "second_algo", "url": str(second_algo_path)},
    )
    job_body["device_simulation"] = {"network_bandwidth_mbps": 50, "network_latency_ms": 20}
    job = BenchmarkingJob(job_body)
    summary = job.dry_run()

    assert "jointinference: memory=4096MB/cpu=2" in summary["sandbox"]
    assert "singletasklearning: memory=1024MB/cpu=1" in summary["sandbox"]


def test_benchmarkingjob_dry_run_requires_testenv_and_rank(tmp_path):
    _, no_env_body, _, _ = _create_job_files(tmp_path, include_testenv=False)
    with pytest.raises(ValueError, match="testenv"):
        BenchmarkingJob(no_env_body).dry_run()

    _, no_rank_body, _, _ = _create_job_files(tmp_path, include_rank=False)
    with pytest.raises(ValueError, match="rank"):
        BenchmarkingJob(no_rank_body).dry_run()


def test_algorithm_load_packages_flag_controls_import(tmp_path):
    cfg = {
        "algorithm": {
            "paradigm_type": "singletasklearning",
            "third_party_packages": [{"name": "pkg", "url": str(tmp_path / "pkg.py")}],
            "modules": [{"type": "basemodel", "name": "M", "url": str(tmp_path / "m.py")}],
        }
    }
    with patch("core.testcasecontroller.algorithm.algorithm.load_module") as mock_load:
        Algorithm("a1", cfg, load_packages=False)
        mock_load.assert_not_called()

        Algorithm("a2", cfg)
        mock_load.assert_called_once_with(str(tmp_path / "pkg.py"))
