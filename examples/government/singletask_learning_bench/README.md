# Government Benchmark

## Introduction

Domain-specific large model benchmark for the government sector (CGAUE:
Chinese Government Affairs Understanding Evaluation), using the GovAff
dataset: 1600 multiple-choice questions (objective) and 1045 open-ended
questions (subjective) on Chinese government affairs.

This benchmark consists of two parts: subjective evaluation data and
objective evaluation data.

## Design

### Metadata Format

| Name | Field Name | Option | Description |
| --- | --- | --- | --- |
| Data Name | dataset |  Required | Name of the dataset |
| Data Description | description | Optional | Dataset description, such as usage scope, sample size, etc. |
| First-level Dimension | level_1_dim | Required | Should fill in "Single Modal" or "Multi-Modal" |
| Second-level Dimension | level_2_dim | Required | For "Single Modal", fill in "Text", "Image", or "Audio". For "Multi-Modal", fill in "Text-Image", "Text-Audio", "Image-Audio", or "Text-Image-Audio" |
| Third-level Dimension | level_3_dim | Optional | Should be filled if all samples in the dataset have the same third-level dimension. If filled, content should be based on the standards shown in the normative reference document |
| Fourth-level Dimension | level_4_dim | Optional | Should be filled if all samples in the dataset have the same third-level dimension. If filled, content should be based on the standards shown in the normative reference document |

metadata example:

```json
{
    "dataset": "Medical BenchMark",
    "description": "xxx",
    "level_1_dim": "single-modal",
    "level_2_dim": "text",
    "level_3_dim": "Q&A",
    "level_4_dim": "medical"
}
```

### Data format:

|name|Option|information|
|---|---|---|
|prompt|Optional|the background of the LLM testing|
|query|Required|the testing question|
|response|Required|the answer of the question|
|explanation|Optional|the explanation of the answer|
|judge_prompt|Optional|the prompt of the judge model|
|level_1_dim|Optional|single-modal or multi-modal|
|level_2_dim|Optional|single-modal: text, image, video; multi-modal: text-image, text-video, text-image-video|
|level_3_dim|Required|details|
|level_4_dim|Required|details|

data example:

```json
{
    "prompt": "Please think step by step and answer the question.",
    "query": "Which one is the correct answer of xxx? A. xxx B. xxx C. xxx D. xxx",
    "response": "C",
    "explanation": "xxx",
    "level_1_dim": "single-modal",
    "level_2_dim": "text",
    "level_3_dim": "knowledge Q&A",
    "level_4_dim": "medical knowledge"
}
```

## Prepare Environment

Install the example dependencies (torch, transformers, accelerate,
kagglehub, openai):

```
pip install -r examples/government/singletask_learning_bench/requirements.txt
```

The default model `Qwen/Qwen2-0.5B-Instruct` runs on CPU; no GPU is
required. It is downloaded from the Hugging Face hub on first use.

## Prepare Datasets

The [GovAff dataset](https://www.kaggle.com/datasets/kubeedgeianvs/the-government-affairs-dataset-govaff)
is downloaded and normalized by one script. The download is anonymous —
no Kaggle account is needed:

```
python examples/government/singletask_learning_bench/scripts/prepare_dataset.py
```

The raw objective split (`question`, `options`, `answer`) does not match
the schema the benchmark engine consumes (`query`, `response`,
`level_3_dim`, `level_4_dim`), so the script rewrites it; the subjective
split already matches and is copied through. The script creates:

```
dataset/government
├── objective
│   ├── test_data
│   │   ├── data.jsonl
│   │   └── metadata.json
│   └── train_data
│       └── data.jsonl     (empty: this benchmark does not train)
└── subjective
    ├── test_data
    │   ├── data.jsonl
    │   └── metadata.json
    └── train_data
        └── data.jsonl     (empty)
```

For a quick smoke run with only a few questions per split:

```
python examples/government/singletask_learning_bench/scripts/prepare_dataset.py --smoke 5
```

Note: a full objective run evaluates 1600 questions with generation on
the local model. On CPU this takes a long time; use a GPU or the smoke
subset when trying the benchmark out.

## Run Ianvs

Run from the repository root.

### Objective

`ianvs -f examples/government/singletask_learning_bench/objective/benchmarkingjob.yaml`

Each multiple-choice question is answered with 3-shot prompting; the
shots are sampled with a fixed seed (hyperparameter `seed`, default 42)
so repeated runs are reproducible. The `acc` metric extracts the answer
letter (A-D) from the generation and compares it with the reference.

### Subjective

`ianvs -f examples/government/singletask_learning_bench/subjective/benchmarkingjob.yaml`

Answers are scored by an LLM judge. The judge defaults to DeepSeek; set
the API key in your environment:

```
export DEEPSEEK_API_KEY=...
```

Any OpenAI-compatible API can be used instead through the
`judge_base_url` and `judge_model` hyperparameters and the
`JUDGE_API_KEY` environment variable. The `llm_judgement` metric
extracts the judge's "Overall Points" score and averages it over the
test set.

## Hyperparameters

The generation model is configurable in
`testalgorithms/gen/gen_algorithm.yaml`:

| hyperparameter | default | meaning |
| --- | --- | --- |
| model | `Qwen/Qwen2-0.5B-Instruct` | Hugging Face model id or local path |
| seed | 42 | seed for the few-shot sampling (objective) |
| shots | 3 | number of few-shot examples (objective) |
| max_new_tokens | 512 | generation length limit |
| judge_base_url | `https://api.deepseek.com` | OpenAI-compatible judge endpoint (subjective) |
| judge_model | `deepseek-v4-flash` | judge model name (subjective) |
