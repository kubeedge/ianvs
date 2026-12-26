Large Language Model Edge Benchmark Suite: Implementation on KubeEdge-lanvs


## dataset

### Prepare Data

The data of llm-edge-benchmark-suite example structure is:

```
.
├── test_data
│   └── data.jsonl
└── train_data
    └── data.jsonl
```

`train_data/data.jsonl` is empty, and the `test_data/data.jsonl` is as follows:

```
{"question": "Which of the following numbers is the smallest prime number?\nA. 0\nB. 1\nC. 2\nD. 4", "answer": "C"}
```
### prepare env

```shell
python setup.py install
pip install ./resources/third_party/sedna-0.6.0.2-py3-none-any.whl
pip install -r examples/llm-edge-benchmark-suite/single_task_bench/requirements.txt psutil
```

### Run Ianvs



`single_task_bench` reads its model and data from the repository root:

```shell
mkdir -p models/qwen dataset
curl -L -o models/qwen/qwen_1_5_0_5b.gguf https://huggingface.co/Qwen/Qwen1.5-0.5B-Chat-GGUF/resolve/main/qwen1_5-0_5b-chat-q4_k_m.gguf
cp examples/llm-edge-benchmark-suite/single_task_bench_with_compression/dataset/test_data/data.jsonl dataset/data.jsonl
ianvs -f examples/llm-edge-benchmark-suite/single_task_bench/benchmarkingjob.yaml
```


```shell
ianvs -f examples/llm-edge-benchmark-suite/single_task_bench_with_compression/benchmarkingjob.yaml
```

