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

"""Offline regression tests; synthetic files do not claim real model execution."""
# Test names describe each assertion; these regressions exercise validator internals.
# pylint: disable=missing-function-docstring,protected-access

import contextlib
import csv
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import yaml

VALIDATOR = Path(__file__).resolve().parents[1]
ROOT = VALIDATOR.parents[2]
EXAMPLE = ROOT / "examples/llm-edge-benchmark-suite/single_task_bench_with_compression"
sys.path.insert(0, str(VALIDATOR))

import dependency_validator as dependencies  # pylint: disable=wrong-import-position
import smoke_test_validator as smoke  # pylint: disable=wrong-import-position
from services.inventory_loader import (  # pylint: disable=wrong-import-position
    inventory_selection_report, load_inventory_examples,
)
from services.script_hooks import script_hook_command  # pylint: disable=wrong-import-position
from static_validator import ExampleReport  # pylint: disable=wrong-import-position


def load_script(name):
    """Load an example helper without running its command-line entry point."""
    spec = importlib.util.spec_from_file_location(name, EXAMPLE / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


benchmark = load_script("validate_benchmark")
assets = load_script("prepare_assets")
installer = load_script("install_dependencies")


@contextlib.contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class HookDispatchTests(unittest.TestCase):
    """Other examples keep their commands; opted-in scripts use the same interpreter."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.script = self.root / "hook.py"
        self.script.write_text("print('hook executed')\n", encoding="utf-8")

    def test_no_hook_keeps_default(self):
        self.assertIsNone(script_hook_command(self.root, {}, "smoke_test_script"))
        self.assertEqual(smoke._default_smoke_command("job.yaml"),
                         [sys.executable, "benchmarking.py", "-f", "job.yaml"])

    def test_valid_hook(self):
        command = script_hook_command(self.root, {"hook": "hook.py"}, "hook")
        self.assertEqual(command, [sys.executable, str(self.script)])

    def test_rejects_invalid_hooks(self):
        for value in ("", 1, [], "missing.py", "../outside.py", str(self.script)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                script_hook_command(self.root, {"hook": value}, "hook")

    def test_symlink_cannot_escape_checkout(self):
        with tempfile.TemporaryDirectory() as outside:
            target = Path(outside) / "outside.py"
            target.write_text("pass\n", encoding="utf-8")
            self.script.unlink()
            self.script.symlink_to(target)
            with self.assertRaises(ValueError):
                script_hook_command(self.root, {"hook": "hook.py"}, "hook")

    def run_smoke(self, example, command=(), timeout=10):
        report = ExampleReport("fixture", "fixture")
        smoke._run_smoke_command(report, self.root, example, "job.yaml", None,
                                 command, timeout)
        return report.checks[-1]

    def test_hook_runs_as_real_subprocess(self):
        self.script.write_text(
            "import argparse\np = argparse.ArgumentParser()\n"
            "p.add_argument('--benchmark-file', required=True)\n"
            "p.add_argument('--timeout', required=True)\na = p.parse_args()\n"
            "assert a.benchmark_file == 'job.yaml'\nprint('checked ' + a.timeout)\n",
            encoding="utf-8",
        )
        check = self.run_smoke({"smoke_test_script": "hook.py"})
        self.assertEqual(check.status, "PASS")
        self.assertIn("checked 10", check.details)

    def test_nonzero_hook_fails(self):
        self.script.write_text("raise SystemExit(7)\n", encoding="utf-8")
        self.assertEqual(self.run_smoke({"smoke_test_script": "hook.py"}).status, "FAIL")

    def test_timeout_fails(self):
        with patch.object(smoke.subprocess, "run", side_effect=subprocess.TimeoutExpired("x", 1)):
            check = self.run_smoke({"smoke_test_script": "hook.py"}, timeout=1)
        self.assertEqual(check.status, "FAIL")
        self.assertIn("timed out", check.message)

    def test_explicit_command_still_overrides_hook(self):
        check = self.run_smoke({"smoke_test_script": "hook.py"},
                               [sys.executable, "-c", "print('override')"])
        self.assertEqual(check.status, "PASS")
        self.assertIn("override", check.details)

    def test_dependency_installer_receives_mode(self):
        for mode in ("install", "dry-run"):
            with self.subTest(mode=mode):
                report = ExampleReport("fixture", "fixture")
                with patch.object(dependencies, "_ensure_pip_available", return_value=None), \
                        patch.object(dependencies.subprocess, "run", return_value=
                                     subprocess.CompletedProcess([], 0, "installed")) as run:
                    dependencies._check_pip_install(
                        report, self.root, {"requirements_file": "requirements.txt",
                                            "dependency_install_script": "hook.py"}, mode, 10,
                    )
                self.assertEqual(run.call_args.args[0],
                                 [sys.executable, str(self.script), "--install-mode", mode])
                self.assertEqual(report.checks[-1].status, "PASS")

    def test_no_hook_keeps_generic_pip_install(self):
        report = ExampleReport("fixture", "fixture")
        with patch.object(dependencies, "_ensure_pip_available", return_value=None), \
                patch.object(dependencies.subprocess, "run", return_value=
                             subprocess.CompletedProcess([], 0, "installed")) as run:
            dependencies._check_pip_install(
                report, self.root, {"requirements_file": "requirements.txt"}, "install", 10,
            )
        self.assertEqual(run.call_args.args[0], [sys.executable, "-m", "pip", "install",
                         "--disable-pip-version-check", "-r", "requirements.txt"])


class OutputEvidenceTests(unittest.TestCase):
    """Exit zero or stale files alone must not pass compression validation."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.model = self.root / "model_q8_0.gguf"
        self.model.write_bytes(b"GGUFsynthetic weights")
        self.rank = self.root / "rank"
        self.rank.mkdir()
        self.log = f"INFO:root:Loading compressed GGUF: {self.model}\n"
        self.row = {"algorithm": "llama-cpp", "latency": "100", "throughput": "10",
                    "mem_usage": "1024", "prefill_latency": "25"}
        self.write_tables()

    def write_tables(self, rows=None, fields=None):
        if rows is None:
            rows = [self.row]
        fields = fields or ["algorithm"] + list(benchmark.METRICS)
        for name in ("selected_rank.csv", "all_rank.csv"):
            with (self.rank / name).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)

    def verify(self):
        return benchmark.verify_outputs(self.model, self.log, self.rank)

    def test_matching_fresh_artifacts(self):
        self.assertEqual(self.verify(), [self.row])

    def test_original_model_loading_is_rejected(self):
        self.log = f"INFO:root:Loading compressed GGUF: {self.root / 'model.gguf'}\n"
        with self.assertRaises(ValueError):
            self.verify()

    def test_no_loading_log_is_rejected(self):
        self.log = "A command echo mentions Loading compressed GGUF: fake.gguf\n"
        with self.assertRaises(ValueError):
            self.verify()

    def test_missing_model_is_rejected(self):
        self.model.unlink()
        with self.assertRaises(OSError):
            self.verify()

    def test_invalid_model_is_rejected(self):
        for payload in (b"", b"GGUF", b"HTML error page"):
            with self.subTest(payload=payload):
                self.model.write_bytes(payload)
                with self.assertRaises(ValueError):
                    self.verify()

    def test_both_tables_are_required(self):
        (self.rank / "all_rank.csv").unlink()
        with self.assertRaises(OSError):
            self.verify()

    def test_empty_tables_are_rejected(self):
        self.write_tables(rows=[])
        with self.assertRaises(ValueError):
            self.verify()

    def test_missing_metrics_are_rejected(self):
        self.write_tables(fields=["algorithm", "latency"])
        with self.assertRaises(ValueError):
            self.verify()

    def test_invalid_metrics_are_rejected(self):
        for value in ("0", "-1", "nan", "inf", "not-a-number"):
            with self.subTest(value=value):
                self.row["throughput"] = value
                self.write_tables()
                with self.assertRaises(ValueError):
                    self.verify()

    def test_first_text_cannot_follow_completed_response(self):
        self.row["prefill_latency"] = "101"
        self.write_tables()
        with self.assertRaises(ValueError):
            self.verify()

    def test_tables_must_agree(self):
        (self.rank / "all_rank.csv").write_text(
            (self.rank / "all_rank.csv").read_text().replace("1024", "2048"), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.verify()

    def make_job(self):
        algorithm = {"algorithm": {"mode": "with_compression", "quantization_type": "q8_0",
                                    "initial_model_url": "model.gguf"}}
        (self.root / "algorithm.yaml").write_text(yaml.safe_dump(algorithm), encoding="utf-8")
        job = {"benchmarkingjob": {"name": "fixture", "workspace": "old-workspace",
                                   "test_object": {"algorithms": [{"url": "algorithm.yaml"}]}}}
        config = self.root / "job.yaml"
        config.write_text(yaml.safe_dump(job), encoding="utf-8")
        return config

    def test_zero_exit_without_fresh_output_cannot_reuse_stale_model(self):
        config = self.make_job()
        with working_directory(self.root), patch.dict(os.environ, {}, clear=True), \
                patch.object(sys, "argv", ["validate", "--benchmark-file", str(config)]), \
                patch.object(benchmark.subprocess, "run", return_value=
                             subprocess.CompletedProcess([], 0)), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(OSError):
            benchmark.main()
        self.assertFalse(self.model.exists())

    def test_real_inference_guard(self):
        with patch.dict(os.environ, {"IANVS_LLM_MOCK": "1"}), \
                patch.object(sys, "argv", ["validate", "--benchmark-file", "unused"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            benchmark.main()

    def test_wrapper_checks_child_outputs_in_isolated_workspace(self):
        config = self.make_job()
        seen_workspaces = []

        def synthetic_child(command, **kwargs):
            self.assertEqual(command[:4], [sys.executable, "-m", "core.cmd.benchmarking", "-f"])
            job = yaml.safe_load(Path(command[-1]).read_text(encoding="utf-8"))["benchmarkingjob"]
            seen_workspaces.append(job["workspace"])
            self.rank = Path(job["workspace"]) / job["name"] / "rank"
            self.rank.mkdir(parents=True)
            self.model.write_bytes(b"GGUFnew synthetic weights")
            self.write_tables()
            kwargs["stdout"].write(self.log)
            return subprocess.CompletedProcess(command, 0)

        output = io.StringIO()
        with working_directory(self.root), patch.dict(os.environ, {}, clear=True), \
                patch.object(sys, "argv", ["validate", "--benchmark-file", str(config)]), \
                patch.object(benchmark.subprocess, "run", side_effect=synthetic_child), \
                contextlib.redirect_stdout(output):
            benchmark.main()
        self.assertIn("PASS: fresh compression output loaded", output.getvalue())
        self.assertNotEqual(seen_workspaces, ["old-workspace"])


class PreparationAndInventoryTests(unittest.TestCase):
    """Preparation uses CPU packages and does not publish broken downloads."""

    def test_inventory_activates_python311_with_existing_hooks(self):
        entries = load_inventory_examples(VALIDATOR / "data/example_inventory.yaml")
        entry = next(item for item in entries
                     if item["name"] == "llama_cpp_single_task_with_compression")
        self.assertEqual(entry["status"], "active")
        matrix = inventory_selection_report("dynamic", [entry], False)["validation_matrix"]
        self.assertEqual(matrix[0]["python_version"], "3.11")
        for key in ("dependency_install_script", "smoke_test_script"):
            self.assertIsNotNone(script_hook_command(ROOT, entry, key))
        self.assertEqual(dependencies.IMPORT_PACKAGE_ALIASES["llama_cpp"], "llama-cpp-python")

    def test_installer_uses_cpu_torch_and_cpu_build(self):
        for mode in ("install", "dry-run"):
            with self.subTest(mode=mode), \
                    patch.object(sys, "argv", ["install", "--install-mode", mode]), \
                    patch.object(installer.subprocess, "run") as run:
                installer.main()
                first, second = run.call_args_list
                self.assertIn("https://download.pytorch.org/whl/cpu", first.args[0])
                self.assertEqual("--dry-run" in first.args[0], mode == "dry-run")
                self.assertEqual("--dry-run" in second.args[0], mode == "dry-run")
                self.assertIn("-DGGML_CUDA=OFF", second.kwargs["env"]["CMAKE_ARGS"])
                self.assertTrue(second.kwargs["check"])

    def test_download_checks_length_and_gguf_before_replacing_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "model.gguf"
            for payload, expected, valid in ((b"GGUFdata", "8", True),
                                             (b"GGUFdata", "100", False),
                                             (b"HTML", "4", False), (b"", "0", False)):
                with self.subTest(payload=payload, expected=expected):
                    destination.write_bytes(b"old download")
                    response = io.BytesIO(payload)
                    response.headers = {"Content-Length": expected}
                    with patch.object(assets, "urlopen", return_value=response):
                        if valid:
                            assets.download("unused", destination, gguf=True)
                            self.assertEqual(destination.read_bytes(), payload)
                        else:
                            with self.assertRaises(RuntimeError):
                                assets.download("unused", destination, gguf=True)
                            self.assertEqual(destination.read_bytes(), b"old download")


class ResumableModelTests(unittest.TestCase):
    """Saved bytes are reused only when ranges and the final checksum match."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(self.temporary.cleanup)
        self.model = Path(self.temporary.name) / "model.gguf"
        self.partial = self.model.with_name("model.gguf.part")
        self.payload = b"GGUFsynthetic weights"
        constants = patch.multiple(
            assets, MODEL_SIZE=len(self.payload),
            MODEL_SHA256=hashlib.sha256(self.payload).hexdigest(),
        )
        constants.start()
        self.addCleanup(constants.stop)
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def response(self, payload, offset=None):
        response = io.BytesIO(payload)
        response.status = 206 if offset else 200
        response.headers = {} if offset is None else {
            "Content-Range": f"bytes {offset}-{len(self.payload)-1}/{len(self.payload)}",
        }
        return response

    def test_verified_cached_input_does_not_download(self):
        self.model.write_bytes(self.payload)
        with patch.object(assets, "urlopen") as download:
            assets.download_model(self.model)
            download.assert_not_called()

    def test_completed_partial_is_verified_then_published(self):
        self.partial.write_bytes(self.payload)
        with patch.object(assets, "urlopen") as download:
            assets.download_model(self.model)
            download.assert_not_called()
        self.assertEqual(self.model.read_bytes(), self.payload)
        self.assertFalse(self.partial.exists())

    def test_resumes_correct_range(self):
        self.partial.write_bytes(self.payload[:8])
        with patch.object(assets, "urlopen", return_value=
                          self.response(self.payload[8:], 8)) as download:
            assets.download_model(self.model)
        self.assertEqual(download.call_args.args[0].get_header("Range"), "bytes=8-")
        self.assertEqual(self.model.read_bytes(), self.payload)

    def test_resume_over_real_local_http(self):
        payload = self.payload
        seen = []

        class RangeHandler(BaseHTTPRequestHandler):
            """Serve a local fixture, never an external model download."""

            def do_GET(self):  # pylint: disable=invalid-name
                seen.append(self.headers.get("Range"))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes 8-{len(payload)-1}/{len(payload)}")
                self.send_header("Content-Length", str(len(payload) - 8))
                self.end_headers()
                self.wfile.write(payload[8:])

            def log_message(self, *_args):
                pass

        self.partial.write_bytes(payload[:8])
        with HTTPServer(("127.0.0.1", 0), RangeHandler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/model.gguf"
                with patch.object(assets, "MODEL_URL", url):
                    assets.download_model(self.model)
            finally:
                server.shutdown()
                worker.join(timeout=2)
        self.assertEqual(seen, ["bytes=8-"])
        self.assertEqual(self.model.read_bytes(), payload)

    def test_ignored_or_wrong_range_never_appends(self):
        for status, header in ((200, ""), (206, "bytes 0-20/21"),
                               (206, "bytes 8-20/999"), (206, "malformed")):
            with self.subTest(status=status, header=header):
                saved = self.payload[:8]
                self.partial.write_bytes(saved)
                response = self.response(self.payload[8:], 8)
                response.status = status
                response.headers["Content-Range"] = header
                with patch.object(assets, "urlopen", return_value=response), \
                        self.assertRaises(RuntimeError):
                    assets.download_model(self.model)
                self.assertEqual(self.partial.read_bytes(), saved)
                self.assertFalse(self.model.exists())

    def test_short_response_retains_bytes_for_retry(self):
        with patch.object(assets, "urlopen", return_value=self.response(self.payload[:8])), \
                self.assertRaises(RuntimeError):
            assets.download_model(self.model)
        self.assertEqual(self.partial.read_bytes(), self.payload[:8])
        with patch.object(assets, "urlopen", return_value=self.response(self.payload[8:], 8)):
            assets.download_model(self.model)
        self.assertEqual(self.model.read_bytes(), self.payload)

    def test_network_failure_retains_existing_partial(self):
        self.partial.write_bytes(self.payload[:8])
        with patch.object(assets, "urlopen", side_effect=TimeoutError("network timeout")), \
                self.assertRaises(TimeoutError):
            assets.download_model(self.model)
        self.assertEqual(self.partial.read_bytes(), self.payload[:8])

    def test_wrong_checksum_never_publishes_model(self):
        corrupt = b"GGUF" + b"x" * (len(self.payload) - 4)
        with patch.object(assets, "urlopen", return_value=self.response(corrupt)), \
                self.assertRaises(RuntimeError):
            assets.download_model(self.model)
        self.assertFalse(self.model.exists())
        self.assertEqual(self.partial.read_bytes(), corrupt)

    def test_corrupt_complete_partial_is_not_reused(self):
        corrupt = b"x" * len(self.payload)
        self.partial.write_bytes(corrupt)
        with patch.object(assets, "urlopen") as download, self.assertRaises(RuntimeError):
            assets.download_model(self.model)
        download.assert_not_called()
        self.assertEqual(self.partial.read_bytes(), corrupt)

    def test_oversized_partial_is_rejected(self):
        self.partial.write_bytes(self.payload + b"extra")
        with patch.object(assets, "urlopen") as download, self.assertRaises(RuntimeError):
            assets.download_model(self.model)
        download.assert_not_called()

    def test_corrupt_cached_input_is_not_trusted(self):
        self.model.write_bytes(b"wrong input")
        with patch.object(assets, "urlopen", return_value=self.response(self.payload)):
            assets.download_model(self.model)
        self.assertEqual(self.model.read_bytes(), self.payload)


if __name__ == "__main__":
    unittest.main()
