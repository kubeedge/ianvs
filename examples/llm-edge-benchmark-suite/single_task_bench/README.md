# LLM Edge Benchmark Suite — `single_task_bench`

End-to-end guide for running the Large Language Model (LLM) edge benchmark on the
[KubeEdge-Ianvs](https://github.com/kubeedge/ianvs) framework.

This example runs the **Single Task Learning** paradigm and measures LLM inference
performance — latency, throughput, time-to-first-token (`prefill_latency`), and
memory usage — using [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python)
with a quantized GGUF model (Qwen 1.5 0.5B by default).

> A parallel example with compression metrics lives under
> [`single_task_bench_with_compression/`](../single_task_bench_with_compression/).
> The setup is identical; only the benchmark job and metrics differ.

## 1. Prerequisites

| Requirement | Minimum version | Notes |
|---|---|---|
| OS | Linux x86_64 (tested on Ubuntu 22.04 / 26.04) | macOS works; Windows requires WSL2 |
| Python | 3.8 – 3.10 | Match the version Ianvs supports |
| C/C++ toolchain | gcc/g++ 9+ or clang 12+ | Only needed if `llama-cpp-python` builds from source |
| RAM | 4 GB free | Larger for bigger models |
| Disk | ~1 GB | Model weights + virtualenv |

Install build tools on Debian/Ubuntu (if needed):

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git wget python3-venv
```

## 2. Clone the repository

```bash
git clone https://github.com/kubeedge/ianvs.git
cd ianvs
export REPO_ROOT="$(pwd)"
```

## 3. Create a virtual environment and install Ianvs

```bash
python3 -m venv ianvs_env
source ianvs_env/bin/activate

# Install Ianvs core and dependencies
pip install -e .
pip install -r requirements.txt

# Install the Sedna client that Ianvs depends on
pip install ./resources/third_party/sedna-0.6.0.2-py3-none-any.whl
```

Verify the install:

```bash
ianvs -v
```

## 4. Install example-specific dependencies

```bash
pip install -r examples/llm-edge-benchmark-suite/single_task_bench/requirements.txt
```

If `llama-cpp-python` fails to build from source on CPU-only Linux, install the prebuilt CPU wheel first:

```bash
pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu "llama-cpp-python>=0.2.20"
```

## 5. Prepare the dataset

The benchmark consumes a JSONL file where each line is a `{"question": ..., "answer": ...}`
record at `./dataset/data.jsonl`. Generate a sample dataset with:

```bash
python examples/llm-edge-benchmark-suite/single_task_bench/scripts/prepare_dataset.py --overwrite
```

Each line looks like:

```json
{"question": "Which of the following numbers is the smallest prime number?\nA. 0\nB. 1\nC. 2\nD. 4", "answer": "C"}
```

To use your own dataset, drop a JSONL file at `./dataset/data.jsonl` or update the
paths in `testenv/testenv.yaml`.

## 6. Download the model weights

The default model is **Qwen 1.5 0.5B Chat (Q4_K_M GGUF)**, ~389 MB.

```bash
mkdir -p "$REPO_ROOT/models/qwen"
wget -c \
  -O "$REPO_ROOT/models/qwen/qwen_1_5_0_5b.gguf" \
  "https://huggingface.co/Qwen/Qwen1.5-0.5B-Chat-GGUF/resolve/main/qwen1_5-0_5b-chat-q4_k_m.gguf"
```

Verify the file size — corrupted downloads silently break inference:

```bash
ls -lh "$REPO_ROOT/models/qwen/qwen_1_5_0_5b.gguf"
# expect ~389M
```

The `*.gguf` extension is gitignored, so the file stays local and never gets committed.

## 7. Configuration notes

By default, running `ianvs` from `$REPO_ROOT` resolves the relative paths in:
- `examples/llm-edge-benchmark-suite/single_task_bench/testenv/testenv.yaml` (`./dataset/data.jsonl`, `use_gpu: false`)
- `examples/llm-edge-benchmark-suite/single_task_bench/testalgorithms/algorithm.yaml` (`./models/qwen/qwen_1_5_0_5b.gguf`)

You can optionally set `max_samples` under `hyperparameters` in `algorithm.yaml` to cap how many prompts are evaluated (by default all samples in `data.jsonl` are evaluated).

## 8. Algorithm contract (FYI)

`testalgorithms/basemodel.py` implements `LlamaCppModel`. The Ianvs `SingleTaskLearning` paradigm interacts with these methods:

| Method | Required by framework? | Purpose |
|---|---|---|
| `preprocess(data=None, **kwargs)` | Optional (`SingleTaskLearning` checks `hasattr`) | No-op pass-through |
| `predict(data, **kwargs)` | Yes | Run inference and collect latency, prefill, and RSS metrics |
| `train(train_data, valid_data=None, **kwargs)` | Yes — called unconditionally | No-op for pre-trained GGUF inference; returns `None` so `SingleTaskLearning` falls back to `initial_model_url` |
| `save(model_path)` / `load(model_url)` | Yes | No-ops for GGUF (weights live on disk already) |
| `evaluate(data, **kwargs)` | Yes | Runs `predict` then applies the metric callable from `kwargs["metric"]` |

## 9. Run the benchmark

From `$REPO_ROOT`:

```bash
ianvs -f examples/llm-edge-benchmark-suite/single_task_bench/benchmarkingjob.yaml
```

Ianvs loads the configs, instantiates `LlamaCppModel`, runs inference over
the test set, and writes results to `./workspace/`.

### Expected output

```text
+------+-----------+-------------------+--------------------+-------------------+--------------------+--------------------+---------------+----------------------------------+-----------------+---------------------+----------------------------------------------------------------------------+
| rank | algorithm |      latency      |     throughput     |  prefill_latency  |     mem_usage      |      paradigm      |   basemodel   |       basemodel-model_path       | basemodel-n_ctx |         time        |                                    url                                     |
+------+-----------+-------------------+--------------------+-------------------+--------------------+--------------------+---------------+----------------------------------+-----------------+---------------------+----------------------------------------------------------------------------+
|  1   | llama-cpp | 594.1214561462402 | 1.6831575255444986 | 589.7733333333334 | 987085482.6666666  | singletasklearning | LlamaCppModel | ./models/qwen/qwen_1_5_0_5b.gguf |       2048      | 2026-12-17 10:21:53 | ./workspace/benchmarkingjob/llama-cpp/...                                  |
+------+-----------+-------------------+--------------------+-------------------+--------------------+--------------------+---------------+----------------------------------+-----------------+---------------------+----------------------------------------------------------------------------+
```

Numbers will vary by hardware. The full leaderboard CSV is saved at
`./workspace/benchmarkingjob/rank/all_rank.csv`.

## 10. Metrics

| Metric | Unit | Definition |
|---|---|---|
| `latency` | ms | Mean end-to-end time per prompt |
| `throughput` | req/s | Request throughput (`num_requests * 1000 / total_latency_ms`) |
| `prefill_latency` | ms | Mean prompt-evaluation (prefill) time parsed from `llama.cpp` timings |
| `mem_usage` | bytes | Mean resident set size (`RSS`) of the inference process |

Metric implementations live in `testenv/*.py`.

## 11. Next steps

- Swap in another GGUF model by changing `initial_model_url` and the
  `model_path` hyperparameter in `algorithm.yaml`.
- Enable GPU offload by setting `n_gpu_layers` in `algorithm.yaml` and `use_gpu: true` in `testenv.yaml` (requires a CUDA-enabled `llama-cpp-python` build).
- Try the compression variant under
  [`single_task_bench_with_compression/`](../single_task_bench_with_compression/)
  to compare quantization strategies.
