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

"""Download the README's FP16 Qwen input and Linux x86-64 quantizer for CI."""

import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
from urllib.request import Request, urlopen


MODEL_NAME = "qwen2.5-0.5b-instruct-fp16.gguf"
# Qwen's published LFS size and SHA-256 at this immutable model revision:
# https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF?blobs=true
MODEL_REVISION = "9217f5db79a29953eb74d5343926648285ec7e67"
MODEL_SIZE = 1266425696
MODEL_SHA256 = "8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc"
MODEL_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/"
    + MODEL_REVISION + "/" + MODEL_NAME
)
QUANTIZER_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b12110/"
    "llama-b12110-bin-ubuntu-x64.tar.gz"
)


def verified_model(path):
    """Require the published full length and checksum before reusing input weights."""
    if not path.is_file() or path.stat().st_size != MODEL_SIZE:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == MODEL_SHA256


def download_model(destination):
    """Resume persistent partial input, publishing it only after checksum validation."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if verified_model(destination):
        print(f"Reusing SHA-256 verified FP16 input: {destination}", flush=True)
        return
    partial = destination.with_name(destination.name + ".part")
    if partial.exists() and partial.stat().st_size > MODEL_SIZE:
        raise RuntimeError(f"Oversized partial model; remove {partial} before retrying.")
    if not verified_model(partial):
        if partial.exists() and partial.stat().st_size == MODEL_SIZE:
            raise RuntimeError(f"Model checksum mismatch; remove {partial} before retrying.")
        print(f"Downloading FP16 input to {partial}; interrupted bytes are retained.", flush=True)
        resume_model_download(partial)
    if not verified_model(partial):
        raise RuntimeError(f"Model length or SHA-256 mismatch; partial retained at {partial}.")
    os.replace(str(partial), str(destination))
    print("FP16 input length and SHA-256 verified.", flush=True)


def resume_model_download(partial):
    """Accept a resumed response only when its range matches the saved offset."""
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = Request(MODEL_URL, headers=headers)
    with urlopen(request, timeout=120) as response:
        if offset:
            byte_range = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if (response.status != 206 or not byte_range
                    or int(byte_range[1]) != offset or int(byte_range[3]) != MODEL_SIZE):
                raise RuntimeError(
                    "Server did not return the requested model range; partial retained."
                )
        with partial.open("ab" if offset else "wb") as output:
            received = offset
            last_report = offset
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                received += len(chunk)
                if received - last_report >= 4 * 1024 * 1024:
                    print(f"FP16 download: {received}/{MODEL_SIZE} bytes", flush=True)
                    last_report = received


def download(url, destination, gguf=False):
    """Publish a download only after checking its length and optional GGUF header."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(destination.parent)) as directory:
        partial = Path(directory) / "download"
        with urlopen(url, timeout=120) as response, partial.open("wb") as output:
            expected = response.headers.get("Content-Length")
            shutil.copyfileobj(response, output, length=1024 * 1024)
        size = partial.stat().st_size
        if not size or (expected is not None and size != int(expected)):
            raise RuntimeError(f"Incomplete download: {url}")
        if gguf:
            with partial.open("rb") as model:
                if model.read(4) != b"GGUF":
                    raise RuntimeError("The model download is not a GGUF file.")
        os.replace(str(partial), str(destination))


def main():
    """Prepare real input weights; quantization itself happens during the smoke run."""
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError("This asset setup supports Linux x86-64, as used by CI.")
    repo_root = Path(__file__).resolve().parents[4]
    model = repo_root / "models" / "qwen" / MODEL_NAME
    download_model(model)
    quantizer_dir = repo_root / "llama.cpp"
    quantizer_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ianvs-quantizer-") as directory:
        archive = Path(directory) / "llama.tar.gz"
        download(QUANTIZER_URL, archive)
        subprocess.run(
            ["tar", "--extract", "--gzip", "--file", str(archive),
             "--no-same-owner", "--strip-components=1", "--directory", str(quantizer_dir)],
            check=True,
        )
    executable = quantizer_dir / "llama-quantize"
    if not executable.is_file() or not os.access(str(executable), os.X_OK):
        raise RuntimeError("The downloaded release does not provide llama-quantize.")
    print(f"Prepared FP16 input: {model.name} ({model.stat().st_size} bytes)")
    print("Prepared llama.cpp b12110 CPU quantizer.")


if __name__ == "__main__":
    main()
