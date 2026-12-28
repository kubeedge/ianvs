# LLM edge benchmark with compression

This example quantizes a Qwen model on CPU and runs inference on three bundled
test prompts. Run all commands from the Ianvs repository root.

## Install the Python dependencies

The commands below use Python 3.11 on Ubuntu x86-64. Install a C/C++
compiler and CMake to build the llama.cpp Python bindings for CPU inference.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt resources/third_party/sedna-0.6.0.1-py3-none-any.whl
python -m pip install -e .
CMAKE_ARGS="-DGGML_NATIVE=OFF -DLLAMA_CURL=OFF" CMAKE_BUILD_PARALLEL_LEVEL=4 \
  python -m pip install \
  --no-binary=llama-cpp-python \
  -r examples/llm-edge-benchmark-suite/single_task_bench_with_compression/requirements.txt
```

## Download the FP16 model and quantizer

Use the FP16 GGUF as the input to Q8_0 quantization. The download is about
1.27 GB, and quantization writes a separate GGUF alongside it.

```bash
mkdir -p models/qwen llama.cpp
curl --fail --location \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-fp16.gguf \
  --output models/qwen/qwen2.5-0.5b-instruct-fp16.gguf
curl --fail --location \
  https://github.com/ggml-org/llama.cpp/releases/download/b12110/llama-b12110-bin-ubuntu-x64.tar.gz \
  --output /tmp/ianvs-llama-cpp.tar.gz
tar --extract --gzip --file /tmp/ianvs-llama-cpp.tar.gz \
  --no-same-owner --strip-components=1 --directory llama.cpp
```

On other platforms, install a compatible build of
[llama.cpp](https://github.com/ggml-org/llama.cpp/releases) and set
`llama_quantize_path` in `testalgorithms/algorithm.yaml` to the executable path.

## Run the benchmark

The train and test JSONL files are included under `dataset/`. The training
step uses the pretrained weights as-is.

```bash
ianvs -f examples/llm-edge-benchmark-suite/single_task_bench_with_compression/benchmarkingjob.yaml
```

The log shows the generated Q8_0 GGUF path loaded for inference. Ianvs prints
a ranking table and writes results under `workspace/benchmarkingjob/`.
The table reports request latency in milliseconds, throughput in requests per
second, and process memory usage in bytes. The `prefill_latency` column reports
the time in milliseconds from the start of a request to the first streamed chunk
containing generated text. It includes prompt processing and the wait for that text.

The bundled prompts are for checking that the pipeline runs.

## Run in the simulation sandbox

To see how the example runs on a small edge device, here one with 2 CPU cores and
2 GB of memory, run the same job with its sandbox config. The model and quantizer
must be downloaded first, as above.

```bash
ianvs -f examples/llm-edge-benchmark-suite/single_task_bench_with_compression/benchmarkingjob.yaml \
      -s tests/simulation/llm_edge_compression/sandbox.yaml
```

Compression and inference both run on the simulated device. The system metrics, such
as run time, peak memory and CPU utilization, are in `all_rank.csv`.

The sandbox needs a Linux host with Docker and kind. A run uses about 20 GB of disk
where Docker keeps its data; leave some more free, or Kubernetes evicts the test case.
See the [simulation guide](../../../docs/guides/how-to-build-simulation-env.md) for the
setup and the meaning of each metric.

## Automated validation

The repository's example inventory enables this example for dynamic
validation on Ubuntu 24.04 x86-64 with Python 3.11 and no GPU. This uses the
same validation runner as other examples; a separate benchmark workflow is
not required.

To run that validation locally, start from a clean Python 3.11 virtual
environment on Ubuntu. Install the compiler and CMake as described above,
then install Ianvs and the validator dependencies from the repository root:

```bash
python -m pip install -r requirements.txt resources/third_party/sedna-0.6.0.1-py3-none-any.whl
python -m pip install -e . --no-deps
python -m pip install -r .github/workflows/validator/requirements.txt
python .github/workflows/validator/validation_runner.py \
  --dependency --pip-install --prepare-env --smoke \
  --example llama_cpp_single_task_with_compression \
  --timeout 900 --format json --report compression-validation.json
```

The inventory's dependency hook installs CPU Torch and builds the
`llama-cpp-python` bindings with CPU options. The preparation step downloads
the approximately 1.27 GB FP16 model and the pinned llama.cpp b12110 Linux
release. The FP16 input is pinned to a model revision and verified against its
published size and SHA-256. A matching input is reused; interrupted downloads
remain in a `.gguf.part` file and resume on the next attempt using HTTP ranges. The
quantizer archive is downloaded on each preparation run. These steps
need internet access and take more time and disk space than static checks.
Run them in a disposable environment; `--pip-install` changes its packages.
Asset preparation has its own 900-second timeout; the command above allows
900 seconds each for dependency installation and smoke execution.

On a slow connection, the model download may exceed the preparation timeout.
To download it with visible progress beforehand, run the same preparation
script directly, then rerun the full validator command above:

```bash
python -u examples/llm-edge-benchmark-suite/single_task_bench_with_compression/scripts/prepare_assets.py
```

The validator will verify and reuse that FP16 input. It still removes the old
Q8_0 output and performs fresh compression and inference on every smoke run.

The smoke hook deletes the previous `_q8_0.gguf`, runs the real benchmark in
a temporary results workspace, and requires:

- a newly generated GGUF file;
- a loading-log line naming that exact compressed file;
- non-empty `selected_rank.csv` and `all_rank.csv` with matching, positive,
  finite latency, first-text latency, throughput, and process memory values;
- first-text latency no greater than full request latency.

The JSON report records a short summary of those checks and the measured
values. Temporary ranking files are removed after checking. Mocked LLM
responses are rejected for this target. The three bundled prompts check
whether the pipeline runs; this does not test answer accuracy or compare
compressed and uncompressed model performance.
