# Quick Start about Class Incremental Semantic Segmentation

Welcome to Ianvs! Ianvs aims to test the performance of distributed synergy AI solutions following recognized standards,
in order to facilitate more efficient and effective development. This semantic segmentation scenario quick start guides you how to test your class incremental algorithm on Ianvs.

Before using Ianvs, you might want to have the device ready:
- One machine is all you need (laptop, VM, or Google Colab with GPU for faster runs; CPU auto-detection is enabled)
- 2 CPUs or more
- 4GB+ free memory, depends on algorithm and simulation setting
- 10GB+ free disk space (more if downloading full datasets)
- Internet connection for GitHub and pip, etc
- Python 3.8+ recommended

## Step 1. Ianvs Preparation

Clone Ianvs:

```shell
git clone https://github.com/kubeedge/ianvs.git
cd ianvs
```

Install dependencies. **Important:** install `sedna-0.6.0.2-py3-none-any.whl` explicitly (do not run `pip install ./resources/third_party/*`, as that directory contains both `0.6.0.1` and `0.6.0.2`):

```shell
# On Linux / Colab:
# sudo apt-get update && sudo apt-get install -y libgl1

python -m pip install --upgrade pip
python -m pip install ./resources/third_party/sedna-0.6.0.2-py3-none-any.whl
python -m pip install -r requirements.txt
python -m pip install -r examples/robot-cityscapes-synthia/lifelong_learning_bench/semantic-segmentation/requirements.txt
python -m pip install -e .
```

## Step 2. Dataset Preparation

The `robot-cityscapes-synthia` benchmark combines three source datasets (you can use a subset for quick evaluation):

1. **Cloud-Robotics:** https://www.kaggle.com/datasets/kubeedgeianvs/cloud-robotics
2. **Cityscapes:** https://www.cityscapes-dataset.com/
3. **Synthia:** https://synthia-dataset.net/

Arrange your combined dataset (or subset) so each file path contains its domain name (`Cityscapes`, `Synthia`, or `Cloud-Robotics`), which `TaskDefinitionByDomain` and `TaskAllocationByDomain` match against:

```text
dataset/mdil-ss/
├── train/
│   ├── Cityscapes/{rgb,label}/
│   ├── Synthia/{rgb,label}/
│   └── Cloud-Robotics/{rgb,label}/
├── test/
│   ├── Cityscapes/{rgb,label}/
│   ├── Synthia/{rgb,label}/
│   └── Cloud-Robotics/{rgb,label}/
├── train-index.txt
└── test-index.txt
```

Each line in `train-index.txt` / `test-index.txt` has the format:

```text
<path_to_rgb_image> <path_to_label_image>
```

Point `train_index` and `test_index` in `testenv/testenv.yaml` to your index files.

### Dataset Compatibility Notes

When combining the three datasets, keep these differences in mind:
- **Resolutions differ:** Cityscapes images are `2048×1024`; Synthia and Cloud-Robotics are `1280×760`.
  - `CropBlackArea` skips the fixed Cityscapes crop `(140, 30, 2030, 900)` on smaller images to avoid zero-padding labels with class `0` (road).
  - `ValArgs.eval_size = (1280, 760)` resizes evaluation images (`BILINEAR`) and masks (`NEAREST`) to a common stride-8-compatible size so Sedna's `DefaultInferenceIntegrate` can stack predictions across domains without NumPy inhomogeneous-shape errors.
- **Label bit depth differs:** Cityscapes and Synthia masks are 8-bit (`L` / `uint8`); Cloud-Robotics masks are 16-bit (`I;16` / `uint16`). Both load cleanly through PIL/NumPy into float tensors.
- **Label ID ranges differ:** With `num_class = [13, 30, 30]`, `train.py` clamps any label ID greater than `num_class[domain] - 1` to `255` (ignore index).

## Step 3. Model Preparation (WACV 2022 `erfnet_RA_parallel.py`)

`ERFNet/train.py` and `ERFNet/eval.py` import `from models.erfnet_RA_parallel import Net as Net_RAP`. Because the upstream WACV 2022 repository (`prachigarg23/MDIL-SS`) has no license file, that source file is **not** vendored in Ianvs.

Before running the benchmark, download it locally (do **not** commit it to the repository):

```shell
curl -L \
  https://raw.githubusercontent.com/prachigarg23/MDIL-SS/main/models/erfnet_RA_parallel.py \
  -o examples/robot-cityscapes-synthia/lifelong_learning_bench/semantic-segmentation/testalgorithms/erfnet/ERFNet/models/erfnet_RA_parallel.py
```

`basemodel.py` adds `ERFNet/` to `sys.path` automatically, so no manual `export PYTHONPATH=...` is needed.

## Step 4. Ianvs Execution and Presentation

If your index files contain **absolute** paths, set `DATA_PATH_PREFIX=/` (otherwise Sedna prepends `/home/data` to the knowledge-base index path from round 1 onward):

```shell
export DATA_PATH_PREFIX=/
ianvs -f examples/robot-cityscapes-synthia/lifelong_learning_bench/semantic-segmentation/benchmarkingjob.yaml
```

CUDA is auto-detected in `ERFNet/utils/args.py`, so the same command runs on GPU (e.g. Google Colab) or CPU (e.g. macOS).

Results are printed to the console and saved under the `workspace` directory configured in `benchmarkingjob.yaml`.

The final output might look like this:

| rank |        algorithm         |          Task_Avg_Acc     |         BWT          |         FWT          |     paradigm     | basemodel |    task_definition     |    task_allocation     | basemodel-learning_rate | basemodel-epochs |           task_definition-origins           |           task_allocation-origins           |         time        |                                                                url                                                               |
|:----:|:------------------------:|:--------------------:|:--------------------:|:--------------------:|:----------------:|:---------:|:----------------------:|:----------------------:|:-----------------------:|:----------------:|:-----------------------------------------:|:-----------------------------------------:|:-------------------:|:-------------------------------------------------------------------------------------------------------------------------------:|
|  1   | erfnet_lifelong_learning |  0.027414088670437726 | 0.010395591126145793 | 0.002835451693721201 | lifelonglearning | BaseModel | TaskDefinitionByDomain | TaskAllocationByDomain |         0.0001          |        1         | ['Cityscapes', 'Synthia', 'Cloud-Robotics'] | ['Cityscapes', 'Synthia', 'Cloud-Robotics'] | 2023-09-26 20:13:21 | ./ianvs-workspace/mdil-ss/lifelong_learning_bench/benchmarkingjob/erfnet_lifelong_learning/3a8c73ba-5c64-11ee-8ebd-b07b25dd6922 |

# What is next

If any problems happen, refer to [the issue page on GitHub](https://github.com/kubeedge/ianvs/issues) for help and feel free to raise a new issue.

Enjoy your journey on Ianvs!
