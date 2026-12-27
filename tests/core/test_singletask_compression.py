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

"""Unit tests for SingleTaskLearning._compress() guards and error handling."""

import logging
import subprocess
from unittest.mock import patch

import pytest

from core.common.log import LOGGER
from core.testcasecontroller.algorithm.paradigm.singletask_learning.singletask_learning import (
    SingleTaskLearning,
)


@pytest.fixture(name="ianvs_logs")
def fixture_ianvs_logs(caplog):
    """The ianvs logger does not propagate; let caplog see it for one test."""
    LOGGER.propagate = True
    caplog.set_level(logging.ERROR, logger=LOGGER.name)
    yield caplog
    LOGGER.propagate = False


def _make_paradigm(quantize_path=None, quantization_type="q8_0"):
    paradigm = SingleTaskLearning.__new__(SingleTaskLearning)
    paradigm.llama_quantize_path = quantize_path
    paradigm.quantization_type = quantization_type
    paradigm.mode = "with_compression"
    paradigm.initial_model = None
    paradigm.system_metric_info = {}
    return paradigm


def _create_files(tmp_path, model_rel="model.gguf"):
    model_path = tmp_path / model_rel
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(b"gguf")
    quantize_bin = tmp_path / "llama-quantize"
    quantize_bin.write_bytes(b"bin")
    return model_path, quantize_bin


def test_compress_valid_gguf_runs_expected_command(tmp_path):
    model_path, quantize_bin = _create_files(tmp_path)
    paradigm = _make_paradigm(str(quantize_bin), "q8_0")
    expected_out = str(tmp_path / "model_q8_0.gguf")

    with patch.object(subprocess, "run") as mock_run:
        result = paradigm._compress(str(model_path))  # pylint: disable=protected-access

    assert result == expected_out
    mock_run.assert_called_once_with(
        [str(quantize_bin), str(model_path), expected_out, "q8_0"],
        check=True,
    )


def test_compress_accepts_pathlike_and_strips_quantization_type(tmp_path):
    model_path, quantize_bin = _create_files(tmp_path)
    paradigm = _make_paradigm(quantize_bin, "  q4_0  ")
    expected_out = str(tmp_path / "model_q4_0.gguf")

    with patch.object(subprocess, "run") as mock_run:
        result = paradigm._compress(model_path)  # pylint: disable=protected-access

    assert result == expected_out
    mock_run.assert_called_once_with(
        [str(quantize_bin), str(model_path), expected_out, "q4_0"],
        check=True,
    )


def test_compress_preserves_parent_dir_containing_gguf(tmp_path):
    model_path, quantize_bin = _create_files(tmp_path, "dir.gguf/model.gguf")
    paradigm = _make_paradigm(str(quantize_bin), "q8_0")
    expected_out = str(tmp_path / "dir.gguf" / "model_q8_0.gguf")

    with patch.object(subprocess, "run") as mock_run:
        result = paradigm._compress(str(model_path))  # pylint: disable=protected-access

    assert result == expected_out
    assert mock_run.call_args[0][0][2] == expected_out


def test_compress_preserves_uppercase_gguf_extension(tmp_path):
    model_path, quantize_bin = _create_files(tmp_path, "model.GGUF")
    paradigm = _make_paradigm(str(quantize_bin), "q8_0")
    expected_out = str(tmp_path / "model_q8_0.GGUF")

    with patch.object(subprocess, "run"):
        result = paradigm._compress(str(model_path))  # pylint: disable=protected-access

    assert result == expected_out


@pytest.mark.parametrize("bad_model", [None, "", "   ", 123])
def test_compress_invalid_model_path_raises_value_error(tmp_path, bad_model, ianvs_logs):
    _, quantize_bin = _create_files(tmp_path)
    paradigm = _make_paradigm(str(quantize_bin), "q8_0")

    with pytest.raises(ValueError):
        paradigm._compress(bad_model)  # pylint: disable=protected-access

    assert ianvs_logs.records


def test_compress_missing_model_file_raises_file_not_found(tmp_path, ianvs_logs):
    _, quantize_bin = _create_files(tmp_path)
    paradigm = _make_paradigm(str(quantize_bin), "q8_0")

    with pytest.raises(FileNotFoundError):
        paradigm._compress(str(tmp_path / "does_not_exist.gguf"))  # pylint: disable=protected-access

    assert ianvs_logs.records


def test_compress_directory_model_path_raises_value_error(tmp_path, ianvs_logs):
    _, quantize_bin = _create_files(tmp_path)
    model_dir = tmp_path / "model_dir.gguf"
    model_dir.mkdir()
    paradigm = _make_paradigm(str(quantize_bin), "q8_0")

    with pytest.raises(ValueError):
        paradigm._compress(str(model_dir))  # pylint: disable=protected-access

    assert ianvs_logs.records


@pytest.mark.parametrize("bad_bin", [None, "", "   ", 123])
def test_compress_invalid_quantize_binary_raises_value_error(tmp_path, bad_bin, ianvs_logs):
    model_path, _ = _create_files(tmp_path)
    paradigm = _make_paradigm(bad_bin, "q8_0")

    with pytest.raises(ValueError):
        paradigm._compress(str(model_path))  # pylint: disable=protected-access

    assert ianvs_logs.records


def test_compress_missing_quantize_binary_raises_file_not_found(tmp_path, ianvs_logs):
    model_path, _ = _create_files(tmp_path)
    paradigm = _make_paradigm(str(tmp_path / "missing-llama-quantize"), "q8_0")

    with pytest.raises(FileNotFoundError):
        paradigm._compress(str(model_path))  # pylint: disable=protected-access

    assert ianvs_logs.records


def test_compress_directory_quantize_binary_raises_value_error(tmp_path, ianvs_logs):
    model_path, _ = _create_files(tmp_path)
    quantize_dir = tmp_path / "quantize_dir"
    quantize_dir.mkdir()
    paradigm = _make_paradigm(str(quantize_dir), "q8_0")

    with pytest.raises(ValueError):
        paradigm._compress(str(model_path))  # pylint: disable=protected-access

    assert ianvs_logs.records


@pytest.mark.parametrize("bad_qtype", [None, "", "   ", 8])
def test_compress_invalid_quantization_type_raises_value_error(tmp_path, bad_qtype, ianvs_logs):
    model_path, quantize_bin = _create_files(tmp_path)
    paradigm = _make_paradigm(str(quantize_bin), bad_qtype)

    with pytest.raises(ValueError):
        paradigm._compress(str(model_path))  # pylint: disable=protected-access

    assert ianvs_logs.records


@pytest.mark.parametrize("bad_name", ["model.bin", "model"])
def test_compress_non_gguf_model_raises_value_error(tmp_path, bad_name, ianvs_logs):
    model_path, quantize_bin = _create_files(tmp_path, bad_name)
    paradigm = _make_paradigm(str(quantize_bin), "q8_0")

    with pytest.raises(ValueError):
        paradigm._compress(str(model_path))  # pylint: disable=protected-access

    assert ianvs_logs.records


def test_compress_logs_and_reraises_called_process_error(tmp_path, ianvs_logs):
    model_path, quantize_bin = _create_files(tmp_path)
    paradigm = _make_paradigm(str(quantize_bin), "q8_0")

    with patch.object(
        subprocess,
        "run",
        side_effect=subprocess.CalledProcessError(returncode=2, cmd=["llama-quantize"]),
    ):
        with pytest.raises(subprocess.CalledProcessError):
            paradigm._compress(str(model_path))  # pylint: disable=protected-access

    assert any("exit code 2" in rec.getMessage() for rec in ianvs_logs.records)


def test_compress_logs_and_reraises_os_error(tmp_path, ianvs_logs):
    model_path, quantize_bin = _create_files(tmp_path)
    paradigm = _make_paradigm(str(quantize_bin), "q8_0")

    with patch.object(subprocess, "run", side_effect=PermissionError("not executable")):
        with pytest.raises(OSError):
            paradigm._compress(str(model_path))  # pylint: disable=protected-access

    assert ianvs_logs.records


def test_run_with_compression_passes_compressed_model_to_inference(tmp_path):
    model_path, quantize_bin = _create_files(tmp_path)
    paradigm = _make_paradigm(str(quantize_bin), "q8_0")
    paradigm.build_paradigm_job = lambda _ptype: object()
    paradigm._preprocess = lambda _job: None  # pylint: disable=protected-access
    paradigm._train = lambda _job, _init: str(model_path)  # pylint: disable=protected-access
    seen_models = []
    paradigm._inference = lambda _job, model: seen_models.append(model) or "ok"  # pylint: disable=protected-access

    with patch.object(subprocess, "run"):
        result, metrics = paradigm.run()

    assert result == "ok"
    assert metrics == {}
    assert seen_models == [str(tmp_path / "model_q8_0.gguf")]


def test_run_with_compression_fails_fast_instead_of_passing_none_to_inference(tmp_path):
    _, quantize_bin = _create_files(tmp_path)
    paradigm = _make_paradigm(str(quantize_bin), "q8_0")
    paradigm.build_paradigm_job = lambda _ptype: object()
    paradigm._preprocess = lambda _job: None  # pylint: disable=protected-access
    paradigm._train = lambda _job, _init: None  # pylint: disable=protected-access
    inference_called = []
    paradigm._inference = lambda _job, model: inference_called.append(model)  # pylint: disable=protected-access

    with pytest.raises(ValueError):
        paradigm.run()

    assert not inference_called
