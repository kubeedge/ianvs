# README

## Simple QA

### Prepare Data

From the repository root, run:

`python examples/llm_simple_qa/scripts/02_prepare_dataset.py`

For a smoke test, generate a single test row:

`python examples/llm_simple_qa/scripts/02_prepare_dataset.py --smoke`

The script creates the following structure by default:

```
.
├── test_data
│   └── data.jsonl
└── train_data
    └── data.jsonl
```

`train_data/data.jsonl` is empty.

`test_data/data.jsonl` contains generated JSONL rows, one JSON object per line. By default it writes 10 rows; `--smoke` writes 1 row.

Example output for the default run:

```json
{"question":"If Xiao Ming has 5 apples, and he gives 3 to Xiao Hua, how many apples does Xiao Ming have left?\nA. 2\nB. 3\nC. 4\nD. 5","answer":"A"}
{"question":"Which of the following numbers is the smallest prime number?\nA. 0\nB. 1\nC. 2\nD. 4","answer":"C"}
{"question":"A rectangle has a length of 10 centimeters and a width of 5 centimeters, what is its perimeter in centimeters?\nA. 20 centimeters\nB. 30 centimeters\nC. 40 centimeters\nD. 50 centimeters","answer":"B"}
```

### Prepare Environment

Install the example dependencies first:

`cd examples/llm_simple_qa && scripts/01_install_requirements.sh requirements.txt`

Install Sedna from the bundled wheel:

`pip install resources/third_party/sedna-0.6.0.1-py3-none-any.whl`


### Run Ianvs

There are two ways to run this example. Both use the same job, dataset and model.

#### On the host

Use this to check the accuracy and the speed of the model on your own machine:

```shell
ianvs -f examples/llm_simple_qa/benchmarkingjob.yaml
```

The leaderboard shows `acc` and `tokens_per_second`. The system metrics are `N/A`, because only the sandbox measures them.

#### In the simulation sandbox

Use this to see how the example runs on a small edge device, here one with 2 CPU cores and 4 GB of memory:

```shell
ianvs -f examples/llm_simple_qa/benchmarkingjob.yaml \
      -s tests/simulation/llm_simple_qa/sandbox.yaml
```

The leaderboard also shows the run time, peak memory, CPU utilization and network use. `all_rank.csv` in the workspace has all the system metrics.

The sandbox needs a Linux host with Docker and kind. A run uses about 13 GB of disk where Docker keeps its data, plus 15% of that disk's size free, or Kubernetes evicts the test case. See the [simulation guide](../../docs/guides/how-to-build-simulation-env.md) for the setup and the meaning of each metric.

## OpenCompass Evaluation

### Prepare Environment

Install OpenCompass from pip:

`pip install -U opencompass`

### Run Evaluation

`python run_op.py examples/llm_simple_qa/testalgorithms/gen/op_eval.py`
