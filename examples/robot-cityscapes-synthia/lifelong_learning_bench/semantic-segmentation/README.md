# Quick Start about Class Incremental Semantic Segmentation

Welcome to Ianvs! Ianvs aims to test the performance of distributed synergy AI solutions following recognized standards,
in order to facilitate more efficient and effective development. This semantic segmentation scenario quick start guides you how to test your class incremental algorithm on Ianvs.

Before using Ianvs, you might want to have the device ready:
- One machine (laptop, VM, or Google Colab with GPU; CPU is auto-detected)
- 2 CPUs or more
- 4GB+ free memory
- 10GB+ free disk space (more for full datasets)
- Internet connection
- Python 3.8+

## Step 1. Ianvs Preparation

Clone Ianvs and install dependencies. Install `sedna-0.6.0.2-py3-none-any.whl` explicitly rather than `./resources/third_party/*`, since that directory also contains `0.6.0.1`.

```shell
git clone https://github.com/kubeedge/ianvs.git
cd ianvs

python -m pip install --upgrade pip
python -m pip install ./resources/third_party/sedna-0.6.0.2-py3-none-any.whl
python -m pip install -r requirements.txt
python -m pip install -r examples/robot-cityscapes-synthia/lifelong_learning_bench/semantic-segmentation/requirements.txt
python -m pip install -e .
```

On Linux/Colab, install `libgl1` first if OpenCV fails to load (`apt-get update && apt-get install -y libgl1`).

## Step 2. Dataset Preparation

This benchmark combines three datasets (a subset can be used for evaluation):
- Cloud-Robotics: https://www.kaggle.com/datasets/kubeedgeianvs/cloud-robotics
- Cityscapes: https://www.cityscapes-dataset.com/
- Synthia: https://synthia-dataset.net/

Keep each domain name (`Cityscapes`, `Synthia`, `Cloud-Robotics`) in its image paths so `TaskDefinitionByDomain` and `TaskAllocationByDomain` can group samples:

```text
dataset/mdil-ss/
  train/{Cityscapes,Synthia,Cloud-Robotics}/{rgb,label}/
  test/{Cityscapes,Synthia,Cloud-Robotics}/{rgb,label}/
  train-index.txt
  test-index.txt
```

Each index line is `<rgb_path> <label_path>`. Update `train_index` and `test_index` in `testenv/testenv.yaml` to match your index files.

Notes on combining the three datasets:
- Cityscapes is `2048x1024`, while Synthia and Cloud-Robotics are `1280x760`. `CropBlackArea` skips the Cityscapes crop box on smaller images, and `ValArgs.eval_size` resizes evaluation inputs to `(1280, 760)` so cross-domain predictions stack cleanly.
- Cityscapes/Synthia labels are 8-bit (`L`) and Cloud-Robotics labels are 16-bit (`I;16`).
- `train.py` clamps label IDs above `num_class[domain] - 1` (`[13, 30, 30]`) to `255`.

## Step 3. Model Preparation

`ERFNet/train.py` and `ERFNet/eval.py` import `models.erfnet_RA_parallel.Net`, which comes from `prachigarg23/MDIL-SS` (WACV 2022). Because that repository has no license, the file is not included in Ianvs. Download it locally before running (it is listed in `.gitignore`):

```shell
curl -L \
  https://raw.githubusercontent.com/prachigarg23/MDIL-SS/main/models/erfnet_RA_parallel.py \
  -o examples/robot-cityscapes-synthia/lifelong_learning_bench/semantic-segmentation/testalgorithms/erfnet/ERFNet/models/erfnet_RA_parallel.py
```

`basemodel.py` adds `ERFNet/` to `sys.path` automatically, so no `export PYTHONPATH` is required.

## Step 4. Ianvs Execution and Presentation

If your index files use absolute paths, set `DATA_PATH_PREFIX=/`:

```shell
export DATA_PATH_PREFIX=/
ianvs -f examples/robot-cityscapes-synthia/lifelong_learning_bench/semantic-segmentation/benchmarkingjob.yaml
```

Results are printed to the console and saved under the `workspace` directory configured in `benchmarkingjob.yaml`.

The final output might look like this:

| rank |        algorithm         |          Task_Avg_Acc     |         BWT          |         FWT          |     paradigm     | basemodel |    task_definition     |    task_allocation     | basemodel-learning_rate | basemodel-epochs |           task_definition-origins           |           task_allocation-origins           |         time        |                                                                url                                                               |
|:----:|:------------------------:|:--------------------:|:--------------------:|:--------------------:|:----------------:|:---------:|:----------------------:|:----------------------:|:-----------------------:|:----------------:|:-----------------------------------------:|:-----------------------------------------:|:-------------------:|:-------------------------------------------------------------------------------------------------------------------------------:|
|  1   | erfnet_lifelong_learning |  0.027414088670437726 | 0.010395591126145793 | 0.002835451693721201 | lifelonglearning | BaseModel | TaskDefinitionByDomain | TaskAllocationByDomain |         0.0001          |        1         | ['Cityscapes', 'Synthia', 'Cloud-Robotics'] | ['Cityscapes', 'Synthia', 'Cloud-Robotics'] | 2023-09-26 20:13:21 | ./ianvs-workspace/mdil-ss/lifelong_learning_bench/benchmarkingjob/erfnet_lifelong_learning/3a8c73ba-5c64-11ee-8ebd-b07b25dd6922 |

# What is next

If any problems happen, refer to [the issue page on GitHub](https://github.com/kubeedge/ianvs/issues) for help and are also welcome to raise any new issue.

Enjoy your journey on Ianvs!
