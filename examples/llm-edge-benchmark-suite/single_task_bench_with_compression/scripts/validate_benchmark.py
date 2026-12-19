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

"""Run the real compression benchmark and require fresh GGUF and ranking outputs."""

import argparse
import csv
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import yaml


METRICS = ("latency", "throughput", "mem_usage", "prefill_latency")


def read_yaml(path):
    """Read a benchmark or algorithm mapping."""
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def compressed_model_path(benchmark, repo_root):
    """Resolve the output expected from the benchmark's one compression algorithm."""
    algorithms = benchmark["benchmarkingjob"]["test_object"]["algorithms"]
    if len(algorithms) != 1:
        raise ValueError("The compression smoke test expects one algorithm.")
    algorithm = read_yaml(repo_root / algorithms[0]["url"])["algorithm"]
    if algorithm.get("mode") != "with_compression":
        raise ValueError("The smoke test must execute the compression stage.")
    if str(algorithm.get("quantization_type", "")).lower() != "q8_0":
        raise ValueError("This smoke test expects Q8_0 output.")
    source = Path(algorithm["initial_model_url"])
    if source.suffix != ".gguf":
        raise ValueError("The compression input must be a GGUF model.")
    output = (repo_root / source.with_name(source.stem + "_q8_0.gguf")).resolve()
    if repo_root.resolve() not in output.parents:
        raise ValueError("The compressed output must remain inside the checkout.")
    return output


def verify_outputs(model, log, rank_directory):
    """Reject missing models, wrong model loading, empty CSVs and invalid metrics."""
    with model.open("rb") as handle:
        if handle.read(4) != b"GGUF" or model.stat().st_size <= 4:
            raise ValueError("Compression did not produce a non-empty GGUF model.")
    loaded = re.findall(r"^INFO:root:Loading compressed GGUF: (.+)$", log, re.MULTILINE)
    if not loaded or any(Path(path.strip()).resolve() != model.resolve() for path in loaded):
        raise ValueError("The run did not confirm loading the expected compressed GGUF.")

    tables = []
    for name in ("selected_rank.csv", "all_rank.csv"):
        with (rank_directory / name).open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not set(METRICS).issubset(reader.fieldnames or []):
                raise ValueError(f"{name} is missing benchmark metrics.")
            rows = list(reader)
        if not rows:
            raise ValueError(f"{name} contains no result rows.")
        for row in rows:
            values = {metric: float(row[metric]) for metric in METRICS}
            if any(not math.isfinite(value) or value <= 0 for value in values.values()):
                raise ValueError(f"{name} contains non-positive or non-finite metrics.")
            if values["prefill_latency"] > values["latency"]:
                raise ValueError("First-text latency exceeds full request latency.")
        tables.append(rows)
    if len(tables[0]) != len(tables[1]) or any(
        left.get("algorithm") != right.get("algorithm")
        or any(left[metric] != right[metric] for metric in METRICS)
        for left, right in zip(*tables)
    ):
        raise ValueError("Selected and all ranking files disagree.")
    return tables[0]


def run_benchmark(config, log_path, timeout):
    """Capture native model output without filling the validator's report."""
    with log_path.open("w", encoding="utf-8") as log_file:
        completed = subprocess.run(
            [sys.executable, "-m", "core.cmd.benchmarking", "-f", str(config)],
            stdout=log_file, stderr=subprocess.STDOUT, check=False,
            timeout=max(1, timeout - 5),
        )
    log = log_path.read_text(encoding="utf-8", errors="replace")
    if completed.returncode:
        print(log[-16000:])
        raise RuntimeError(f"Ianvs failed with exit code {completed.returncode}.")
    return log


def main():
    """Use an isolated workspace and remove old quantized output before execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-file", required=True)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if os.environ.get("IANVS_LLM_MOCK"):
        parser.error("Compression validation requires real inference, not mocked responses.")
    repo_root = Path.cwd().resolve()
    benchmark = read_yaml(args.benchmark_file)
    model = compressed_model_path(benchmark, repo_root)
    if model.exists():
        model.unlink()
    with tempfile.TemporaryDirectory(prefix="ianvs-compression-check-") as directory:
        temporary = Path(directory)
        job = benchmark["benchmarkingjob"]
        job["workspace"] = str(temporary / "workspace")
        config = temporary / "benchmarkingjob.yaml"
        config.write_text(yaml.safe_dump(benchmark, sort_keys=False), encoding="utf-8")
        log = run_benchmark(config, temporary / "benchmark.log", args.timeout)
        rank = temporary / "workspace" / str(job["name"]) / "rank"
        try:
            rows = verify_outputs(model, log, rank)
        except (OSError, ValueError):
            print(log[-16000:])
            raise
        print(f"PASS: fresh compression output loaded: {model.relative_to(repo_root)}")
        print("PASS: selected_rank.csv and all_rank.csv contain matching finite metrics.")
        for row in rows:
            print("Measured: " + ", ".join(f"{metric}={row[metric]}" for metric in METRICS))
        print("Units: latency/first-text ms; throughput requests/s; process RSS bytes.")
        print("This verifies execution, not answer accuracy or a compression speedup.")


if __name__ == "__main__":
    main()
