## Introduction

To solve the problem of flexible model prediction (FMP) in DeepAOA work, an online vehicular AoA estimation scheme based on a deep learning method, TForest was used to divide the scenarios.

The proposed algorithm has wide applicability and can operate effectively in a variety of different scenarios. It mainly processes the collected car wireless signal data, and uses the TForest algorithm to intelligently divide the scene tasks according to the distribution characteristics of the data. In this way, the algorithm can not only distinguish different data scenarios, but also allocate the most suitable prediction model according to the specific requirements of each scenario.

In terms of task allocation, the algorithm will identify the key features in each scene and select the optimal model to process according to these features. This processing method ensures the applicability of the model and the accuracy of prediction, especially when predicting the Angle between vehicles, it can predict and analyze the relative Angle direction between vehicles more accurately.

Other attempts are in the `other_attempts` folder, but due to the conflict between the data characteristics and the task of this project, and the data is not authorized to be disclosed, looking forward to the subsequent update.

## Status: quarantined

This example cannot be reproduced from this repository. It is kept for reference only.

| Missing item | Effect |
|---|---|
| `benchmarkingjob.yaml`, `testenv.yaml`, `algorithm.yaml` | The example cannot be started with `ianvs -f`. |
| `single_tree.joblib` | `python task_main.py` stops with `FileNotFoundError`. |
| `data/processed/` | `single_tree.joblib` cannot be regenerated, because the dataset is not authorized to be disclosed. |

The `.joblib` files in `models/` and `selectors/`, and `selector.joblib`, were saved with scikit-learn 1.2.0. Use `scikit-learn==1.2.0` to load them.

See [#846](https://github.com/kubeedge/ianvs/issues/846) for the full analysis.
