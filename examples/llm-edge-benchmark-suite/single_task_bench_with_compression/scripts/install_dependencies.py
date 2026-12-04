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

"""Install the example dependencies with CPU Torch and CPU llama.cpp bindings."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    """Use the validator interpreter and keep build options local to pip."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-mode", choices=("install", "dry-run"), required=True)
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        parser.error("This CPU validation setup requires Python 3.11 or later.")
    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    if args.install_mode == "dry-run":
        pip.append("--dry-run")
    subprocess.run(
        pip + ["torch", "--index-url", "https://download.pytorch.org/whl/cpu"],
        check=True,
    )
    env = dict(os.environ)
    env["CMAKE_ARGS"] = "-DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DGGML_CUDA=OFF"
    env["CMAKE_BUILD_PARALLEL_LEVEL"] = "4"
    requirements = Path(__file__).resolve().parents[1] / "requirements.txt"
    subprocess.run(
        pip + ["--no-binary=llama-cpp-python", "-r", str(requirements)],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
