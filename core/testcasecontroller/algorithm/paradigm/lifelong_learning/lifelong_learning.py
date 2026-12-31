# Copyright 2022 The KubeEdge Authors.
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

"""Lifelong Learning Paradigm"""
# pylint: disable=C0412,C0415,W0718
import os
import shutil
import numpy as np
import pandas as pd
from sedna.datasources import BaseDataSource
from core.common.log import LOGGER
from core.common.constant import DatasetFormat, ParadigmType, SystemMetricType
from core.testcasecontroller.algorithm.paradigm.base import ParadigmBase
from core.testcasecontroller.metrics import get_metric_func
from core.common.utils import get_file_format, is_local_dir



class LifelongLearning(ParadigmBase):
    # pylint: disable=too-many-locals
    """
    LifelongLearning
    provide the flow of lifelong learning paradigm.
    Notes:
          1. Ianvs serves as testing tools for test objects, e.g., algorithms.
          2. Ianvs does NOT include code directly on test object.
          3. Algorithms serve as typical test objects in Ianvs
          and detailed algorithms are thus NOT included in this Ianvs python file.
          4. As for the details of example test objects, e.g., algorithms,
          please refer to third party packages in Ianvs example.
          For example, AI workflow and interface pls refer to sedna
          (sedna docs: https://sedna.readthedocs.io/en/latest/api/lib/index.html),
          and module implementation pls refer to `examples' test algorithms`,
          e.g., basemodel.py, hard_example_mining.py.

    Parameters
    ---------
    workspace: string
        the output required for lifelong learning paradigm.
    kwargs: dict
        config required for the test process of lifelong learning paradigm,
        e.g.: algorithm modules, dataset, initial model, incremental rounds,
              model eval config, etc.

    """

    def __init__(self, workspace, **kwargs):
        ParadigmBase.__init__(self, workspace, **kwargs)

        self.incremental_learning_data_setting = kwargs.get("lifelong_learning_data_setting")
        self.initial_model = kwargs.get("initial_model_url")
        self.incremental_rounds = kwargs.get("incremental_rounds", 1)
        self.model_eval_config = kwargs.get("model_eval")
        self.cloud_task_index = '/tmp/cloud_task/index.pkl'
        self.edge_task_index = '/tmp/edge_task/index.pkl'
        self.system_metric_info = {SystemMetricType.SAMPLES_TRANSFER_RATIO.value: [],
                                   SystemMetricType.MATRIX.value : {},
                                   SystemMetricType.TASK_AVG_ACC.value: {}}

    def run(self):
        # pylint:disable=duplicate-code
        # pylint: disable=R0912
        # pylint: disable=R0915
        # pylint: disable=W0012
        # pylint: disable=E0606
        """
        run the test flow of incremental learning paradigm.

        Returns
        ------
        test result: numpy.ndarray
        system metric info: dict
            information needed to compute system metrics.

        """

        rounds = self.incremental_rounds
        samples_transfer_ratio_info = self.system_metric_info.get(
            SystemMetricType.SAMPLES_TRANSFER_RATIO.value)
        mode = self.model_eval_config.get("model_metric").get("mode")

        # in this mode, the inference period is skipped to accelerate training speed
        if mode == 'no-inference':
            dataset_files = self._split_dataset(splitting_dataset_times=rounds + 1)
            # pylint: disable=C0103
            # pylint: disable=C0206
            # pylint: disable=C0201
            # pylint: disable=W1203
            my_dict = {}
            for r in range(rounds + 1):
                train_dataset_file, eval_dataset_file = dataset_files[r]
                self.cloud_task_index = self._train(self.cloud_task_index,
                                                    train_dataset_file,
                                                    r)
                tmp_dict = {}
                for j in range(1, rounds+1):
                    _, eval_dataset_file = dataset_files[j]
                    self.edge_task_index, tasks_detail, res = self.my_eval(
                                                    self.cloud_task_index,
                                                    eval_dataset_file,
                                                    r)
                    LOGGER.info(f"train from round {r}")
                    LOGGER.info(f"test round {j}")
                    LOGGER.info(f"all scores: {res}")
                    score_list = tmp_dict.get("all", ['' for i in range(rounds)])
                    score_list[j-1] = res
                    tmp_dict["all"] = score_list
                    task_avg_score = {'accuracy':0.0}
                    i = 0
                    for detail in tasks_detail:
                        i += 1
                        scores = detail.scores
                        entry = detail.entry
                        LOGGER.info(f"{entry} scores: {scores}")
                        task_avg_score['accuracy'] += scores['accuracy']
                        score_list = tmp_dict.get(entry, ['' for i in range(rounds)])
                        score_list[j-1] = scores
                        tmp_dict[entry] = score_list
                    task_avg_score['accuracy'] = task_avg_score['accuracy']/i
                    score_list = tmp_dict.get("task_avg", [{'accuracy':0.0} for i in range(rounds)])
                    score_list[j-1] = task_avg_score
                    tmp_dict["task_avg"] = score_list

                for key in tmp_dict.keys():
                    scores_list = my_dict.get(key, [])
                    scores_list.append(tmp_dict[key])
                    my_dict[key] = scores_list
                    LOGGER.info(f"{key} scores: {scores_list}")

            self.edge_task_index, tasks_detail, res = self.my_eval(self.cloud_task_index,
                                                      self.dataset.test_url,
                                                      r)
            task_avg_score = {'accuracy':0.0}
            i = 0
            for detail in tasks_detail:
                i += 1
                scores = detail.scores
                entry = detail.entry
                LOGGER.info(f"{entry} scores: {scores}")
                task_avg_score['accuracy'] += scores['accuracy']
            task_avg_score['accuracy'] = task_avg_score['accuracy']/i
            self.system_metric_info[SystemMetricType.TASK_AVG_ACC.value] = task_avg_score
            LOGGER.info(task_avg_score)
            job = self.build_paradigm_job(ParadigmType.LIFELONG_LEARNING.value)
            inference_dataset = self._load_data(self.dataset.test_url, "eval")
            kwargs = {}
            test_res, _, _ = job.inference_lifelong(inference_dataset,
                                                    detect_unseen=False, **kwargs)
            del job
            for key in my_dict.keys():
                LOGGER.info(f"{key} scores: {my_dict[key]}")
            for key in my_dict.keys():
                matrix = my_dict[key]
                #BWT, FWT = self.compute(key, matrix)
                self.system_metric_info[SystemMetricType.MATRIX.value][key] = matrix

        elif mode == 'hard-example-mining':
            dataset_files = self._split_dataset(splitting_dataset_times=rounds + 1)
            # pylint: disable=C0103
            # pylint: disable=C0206
            # pylint: disable=C0201
            # pylint: disable=W1203
            my_dict = {}
            for r in range(rounds + 1):
                train_dataset_file, eval_dataset_file = dataset_files[r]
                if r == 0:
                    self.cloud_task_index = self._train(self.cloud_task_index,
                                                    train_dataset_file,
                                                    r)

                    self.edge_task_index, tasks_detail, res = self.my_eval(
                                                    self.cloud_task_index,
                                                    eval_dataset_file,
                                                    r)

                else:
                    infer_dataset_file, eval_dataset_file = dataset_files[r]
                    inference_results, unseen_task_train_samples = self._inference(
                                                    self.cloud_task_index,
                                                    infer_dataset_file,
                                                    r)
                    samples_transfer_ratio_info.append((inference_results,
                                                unseen_task_train_samples.x))

                    # If no unseen task samples in the this round, starting the next round
                    if len(unseen_task_train_samples.x) <= 0:
                        continue

                    self.cloud_task_index = self._train(self.cloud_task_index,
                                                        unseen_task_train_samples,
                                                        r)

                tmp_dict = {}
                for j in range(1, rounds+1):
                    _, eval_dataset_file = dataset_files[j]
                    self.edge_task_index, tasks_detail, res = self.my_eval(
                                                    self.cloud_task_index,
                                                    eval_dataset_file,
                                                    r)
                    LOGGER.info(f"train from round {r}")
                    LOGGER.info(f"test round {j}")
                    LOGGER.info(f"all scores: {res}")
                    score_list = tmp_dict.get("all", ['' for i in range(rounds)])
                    score_list[j-1] = res
                    tmp_dict["all"] = score_list
                    task_avg_score = {'accuracy':0.0}
                    i = 0
                    for detail in tasks_detail:
                        i += 1
                        scores = detail.scores
                        entry = detail.entry
                        LOGGER.info(f"{entry} scores: {scores}")
                        task_avg_score['accuracy'] += scores['accuracy']
                        score_list = tmp_dict.get(entry, ['' for i in range(rounds)])
                        score_list[j-1] = scores
                        tmp_dict[entry] = score_list
                    task_avg_score['accuracy'] = task_avg_score['accuracy']/i
                    score_list = tmp_dict.get("task_avg", [{'accuracy':0.0} for i in range(rounds)])
                    score_list[j-1] = task_avg_score
                    tmp_dict["task_avg"] = score_list

                for key in tmp_dict.keys():
                    scores_list = my_dict.get(key, [])
                    scores_list.append(tmp_dict[key])
                    my_dict[key] = scores_list
                    LOGGER.info(f"{key} scores: {scores_list}")


            self.edge_task_index, tasks_detail, res = self.my_eval(self.cloud_task_index,
                                                      self.dataset.test_url,
                                                      rounds + 1)
            task_avg_score = {'accuracy':0.0}
            i = 0
            for detail in tasks_detail:
                i += 1
                scores = detail.scores
                entry = detail.entry
                LOGGER.info(f"{entry} scores: {scores}")
                task_avg_score['accuracy'] += scores['accuracy']
            task_avg_score['accuracy'] = task_avg_score['accuracy']/i
            self.system_metric_info[SystemMetricType.TASK_AVG_ACC.value] = task_avg_score
            LOGGER.info(task_avg_score)
            test_res, unseen_task_train_samples = self._inference(self.edge_task_index,
                                                              self.dataset.test_url,
                                                              "test")
            for key in my_dict.keys():
                LOGGER.info(f"{key} scores: {my_dict[key]}")
            for key in my_dict.keys():
                matrix = my_dict[key]
                #BWT, FWT = self.compute(key, matrix)
                self.system_metric_info[SystemMetricType.MATRIX.value][key] = matrix

        elif mode != 'multi-inference':
            dataset_files = self._split_dataset(splitting_dataset_times=rounds)
            # pylint: disable=C0103
            for r in range(1, rounds + 1):
                if r == 1:
                    train_dataset_file, eval_dataset_file = dataset_files[r - 1]
                    self.cloud_task_index = self._train(self.cloud_task_index,
                                                        train_dataset_file,
                                                        r)
                    self.edge_task_index = self._eval(self.cloud_task_index,
                                                      eval_dataset_file,
                                                      r)
                else:
                    infer_dataset_file, eval_dataset_file = dataset_files[r - 1]

                    inference_results, unseen_task_train_samples = self._inference(
                                                    self.edge_task_index,
                                                    infer_dataset_file,
                                                    r)
                    samples_transfer_ratio_info.append((inference_results,
                                                unseen_task_train_samples.x))

                    # If no unseen task samples in the this round, starting the next round
                    if len(unseen_task_train_samples.x) <= 0:
                        continue

                    self.cloud_task_index = self._train(self.cloud_task_index,
                                                        unseen_task_train_samples,
                                                        r)
                    self.edge_task_index = self._eval(self.cloud_task_index,
                                                      eval_dataset_file,
                                                      r)
            test_res, unseen_task_train_samples = self._inference(self.edge_task_index,
                                                              self.dataset.test_url,
                                                              "test")

        return test_res, self.system_metric_info

    def _inference(self, edge_task_index, data_index_file, rounds):
        # pylint:disable=duplicate-code
        #print("start inference")
        output_dir = os.path.join(self.workspace,
                                  f"output/inference/results/{rounds}")
        if not is_local_dir(output_dir):
            os.makedirs(output_dir)

        unseen_task_saved_dir = os.path.join(self.workspace,
                                        f"output/inference/unseen_task_samples/{rounds}")
        if not is_local_dir(unseen_task_saved_dir):
            os.makedirs(unseen_task_saved_dir)

        os.environ["INFERENCE_RESULT_DIR"] = output_dir
        os.environ["OUTPUT_URL"] = output_dir
        os.environ["MODEL_URLS"] = f"{edge_task_index}"

        inference_dataset = self._load_data(data_index_file, "eval")

        job = self.build_paradigm_job(ParadigmType.LIFELONG_LEARNING.value)

        inference_results = []
        unseen_rows = []
        is_table = isinstance(inference_dataset.x, pd.DataFrame)
        mode = self.model_eval_config.get("model_metric").get("mode")
        if mode is None:
            kwargs = {}
            # fix the bug of "TypeError: call() got an unexpected keyword argument 'mode'"
        else:
            kwargs = {"mode": mode}
        # Determine unseen samples in batch (deterministic 50/50 split via SampleRegonitionDefault)
        # then run per-sample inference for actual predictions.
        try:
            from sedna.algorithms.unseen_task_detection.unseen_sample_recognition.\
                unseen_sample_recognition import SampleRegonitionDefault
            recognizer = SampleRegonitionDefault(edge_task_index)
            _, batch_unseen = recognizer(inference_dataset)
            unseen_keys = set(_sample_keys(batch_unseen.x))
        except Exception:
            unseen_keys = set()

        for i, key in enumerate(_sample_keys(inference_dataset.x)):
            data = BaseDataSource(data_type="test")
            data.x = inference_dataset.x[i:(i + 1)]
            # Unseen samples were found above for the whole batch, so skip
            # per-sample detection here.
            res, _, _ = job.inference_lifelong(data, detect_unseen=False, **kwargs)
            inference_results.append(res)
            if key in unseen_keys:
                unseen_rows.append(i)
                # The values of a table row are numbers and names, not files.
                if not is_table:
                    for infer_data in inference_dataset.x[i]:
                        shutil.copy(infer_data, unseen_task_saved_dir)

        del job

        unseen_task_train_samples = BaseDataSource(data_type="train")
        unseen_task_train_samples.x = _take(inference_dataset.x, unseen_rows)
        unseen_task_train_samples.y = _take(inference_dataset.y, unseen_rows)

        return inference_results, unseen_task_train_samples

    def _train(self, cloud_task_index, train_dataset, rounds):
        train_output_dir = os.path.join(self.workspace, f"output/train/{rounds}")
        if not is_local_dir(train_output_dir):
            os.makedirs(train_output_dir)

        os.environ["CLOUD_KB_INDEX"] = cloud_task_index
        os.environ["OUTPUT_URL"] = train_output_dir
        # Sedna builds the knowledge base on the initial training call and
        # updates it afterwards. The default mode trains first in round 1;
        # no-inference and hard-example-mining train first in round 0. Without
        # an index file there is nothing to update, so train initially.
        mode = (self.model_eval_config or {}).get("model_metric", {}).get("mode")
        if mode in ("no-inference", "hard-example-mining"):
            is_initial_training = rounds < 1
        else:
            is_initial_training = rounds <= 1
        if is_initial_training or not os.path.isfile(cloud_task_index):
            os.environ["HAS_COMPLETED_INITIAL_TRAINING"] = 'False'
        else:
            os.environ["HAS_COMPLETED_INITIAL_TRAINING"] = 'True'

        if isinstance(train_dataset, str):
            train_dataset = self._load_data(train_dataset, "train")

        job = self.build_paradigm_job(ParadigmType.LIFELONG_LEARNING.value)
        # Sedna 0.6 train() returns the per-task model results; the index it
        # saved is the cloud task index.
        job.train(train_dataset)
        cloud_task_index = job.cloud_task_index
        del job

        return cloud_task_index

    def _eval(self, cloud_task_index, data_index_file, rounds):
        eval_output_dir = os.path.join(self.workspace, f"output/eval/{rounds}")
        if not is_local_dir(eval_output_dir):
            os.makedirs(eval_output_dir)

        model_eval_info = self.model_eval_config
        model_metric = model_eval_info.get("model_metric")

        os.environ["OUTPUT_URL"] = eval_output_dir
        os.environ["model_threshold"] = str(model_eval_info.get("threshold"))
        os.environ["operator"] = model_eval_info.get("operator")
        os.environ["MODEL_URLS"] = f"{cloud_task_index}"

        eval_dataset = self._load_data(data_index_file, "eval")

        job = self.build_paradigm_job(ParadigmType.LIFELONG_LEARNING.value)
        _, metric_func = get_metric_func(model_metric)
        job.evaluate(eval_dataset, metrics=metric_func)

        del job

        return cloud_task_index

    def my_eval(self, cloud_task_index, data_index_file, rounds):
        """
        evaluate models
        """
        eval_output_dir = os.path.join(self.workspace, f"output/eval/{rounds}")
        if not is_local_dir(eval_output_dir):
            os.makedirs(eval_output_dir)

        model_eval_info = self.model_eval_config
        model_metric = model_eval_info.get("model_metric")

        os.environ["OUTPUT_URL"] = eval_output_dir
        os.environ["model_threshold"] = str(model_eval_info.get("threshold"))
        os.environ["operator"] = model_eval_info.get("operator")
        os.environ["MODEL_URLS"] = f"{cloud_task_index}"

        eval_dataset = self._load_data(data_index_file, "eval")

        job = self.build_paradigm_job(ParadigmType.LIFELONG_LEARNING.value)
        _, metric_func = get_metric_func(model_metric)
        edge_task_index, tasks_detail, res = job.my_evaluate(eval_dataset, metrics=metric_func)

        del job

        return edge_task_index, tasks_detail, res

    def _load_data(self, data_file, data_type):
        """
        load a data file in the way its format needs
        """
        if get_file_format(data_file) == DatasetFormat.CSV.value:
            # Sedna parses a table as a whole and splits off the label column;
            # _data_feature_process only understands one line of an index file.
            label = self.dataset.label
            if not label:
                raise ValueError(f"dataset's label must be provided to read the table {data_file}.")
            data = self.dataset.load_data(data_file, data_type, label=label)
            if data.x is None:
                # Sedna skips a file that is missing or has no label column.
                raise ValueError(f"{data_file} is missing or has no column for "
                                 f"dataset's label({label}).")
            return data

        return self.dataset.load_data(data_file, data_type,
                                      feature_process=_data_feature_process)

    def _split_dataset(self, splitting_dataset_times=1):
        # pylint:disable=duplicate-code
        train_dataset_ratio = self.incremental_learning_data_setting.get("train_ratio")
        splitting_dataset_method = self.incremental_learning_data_setting.get("splitting_method")

        return self.dataset.split_dataset(self.dataset.train_url,
                                          get_file_format(self.dataset.train_url),
                                          train_dataset_ratio,
                                          method=splitting_dataset_method,
                                          dataset_types=("model_train", "model_eval"),
                                          output_dir=self.dataset_output_dir(),
                                          times=splitting_dataset_times)


def _data_feature_process(line: str):
    res = line.strip().split()
    return res[:-1], res[-1]


def _sample_keys(samples):
    """One key per sample, the same for a sample in the batch and in a part of it."""
    if isinstance(samples, pd.DataFrame):
        # Iterating over a table gives its column names. Its rows keep their
        # index labels when the table is split.
        return list(samples.index)
    return [str(sample) for sample in samples]


def _take(samples, rows):
    """The samples at these positions; a table stays a table."""
    if isinstance(samples, (pd.DataFrame, pd.Series)):
        return samples.iloc[rows].reset_index(drop=True)
    return np.array([samples[row] for row in rows])
