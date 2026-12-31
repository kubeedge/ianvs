# pylint: disable=R0801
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

"""BenchmarkingJob"""

import os

from core.common import utils
from core.common.constant import TestObjectType
from core.common.log import LOGGER
from core.testenvmanager.testenv import TestEnv
from core.storymanager.rank import Rank
from core.testcasecontroller.simulation import Simulation
from core.testcasecontroller.simulation_system_admin import (
    build_simulation_environment, destroy_simulation_environment)
from core.testcasecontroller.testcasecontroller import TestCaseController
from core.simulationcontroller import SandboxProfile, SimulationController


# pylint: disable=too-few-public-methods,too-many-instance-attributes
class BenchmarkingJob:
    """
    BenchmarkingJob:
        providing a end-to-end benchmarking job.

    Parameters
    ----------
    config: dict
        config of a end-to-end benchmarking job,
        includes: test env, algorithms, rank setting, etc.

    """

    def __init__(self, config):
        self.name: str = ""
        self.workspace: str = "./workspace"
        self.test_object: dict = {}
        self.rank = None
        self.test_env = None
        self.simulation = None
        self.sandbox_profile = None
        self.device_simulation = None
        self.testenv_url = ""
        self.testcase_controller = TestCaseController()
        self._parse_config(config)

    def _check_fields(self):
        if not self.name or not isinstance(self.name, str):
            raise ValueError(f"benchmarkingjob's name({self.name}) must be provided"
                             f" and be string type.")

        if not isinstance(self.workspace, str):
            raise ValueError(f"benchmarkingjob's workspace({self.workspace}) must be string type.")

        if not self.test_object and not isinstance(self.test_object, dict):
            raise ValueError(f"benchmarkingjob's test_object({self.test_object})"
                             f" must be dict type.")

        test_object_types = [e.value for e in TestObjectType.__members__.values()]
        test_object_type = self.test_object.get("type")
        if test_object_type not in test_object_types:
            raise ValueError(
                f"benchmarkingjob' test_object doesn't support the type({test_object_type}), "
                f"the following test object types can be selected: {test_object_types}.")

        if not self.test_object.get(test_object_type):
            raise ValueError(f"benchmarkingjob' test_object doesn't find"
                             f" the field({test_object_type}).")

    def run(self):
        """
        run a end-to-end benchmarking job,
        includes prepare test env,
                 run all test cases,
                 save results of all test cases,
                 plot the results according to the visualization config of rank.
        """
        self.workspace = os.path.join(self.workspace, self.name)

        if self.simulation is not None:
            build_simulation_environment(self.simulation)

        try:
            self.test_env.prepare()

            self.testcase_controller.build_testcases(test_env=self.test_env,
                                                     test_object=self.test_object)

            simulation_controller = None
            if self.sandbox_profile is not None and self.sandbox_profile.enabled:
                simulation_controller = SimulationController(
                    self.simulation, self.sandbox_profile, self.testenv_url)
                simulation_controller.prepare()

            succeed_testcases, test_results = self.testcase_controller.run_testcases(
                self.workspace, simulation_controller)

            if test_results:
                self.rank.save(succeed_testcases, test_results, output_dir=self.workspace)
                self.rank.plot()
        finally:
            if self.simulation is not None:
                destroy_simulation_environment(self.simulation)

    def dry_run(self):
        """
        Validate all referenced configs and log the resolved execution plan
        without preparing datasets, building a cluster, or running test cases.
        """
        if self.test_env is None:
            raise ValueError("benchmarkingjob's testenv must be provided.")
        if self.rank is None:
            raise ValueError("benchmarkingjob's rank must be provided.")

        resolved_workspace = os.path.join(self.workspace, self.name)
        controller = TestCaseController()
        controller.build_testcases(
            test_env=self.test_env,
            test_object=self.test_object,
            load_packages=False,
        )

        dataset = self.test_env.dataset
        train_path = self._dataset_input(
            dataset, ("train_index", "train_data", "train_data_info", "train_url"))
        test_path = self._dataset_input(
            dataset, ("test_index", "test_data", "test_data_info", "test_url"))

        sandbox_summary = self._sandbox_summary(controller.test_cases)
        case_lines = []
        case_summaries = []
        for idx, testcase in enumerate(controller.test_cases, start=1):
            algo = testcase.algorithm
            hps = self._collect_hyperparameters(algo.modules)
            case_summaries.append({
                "algorithm": algo.name,
                "paradigm": algo.paradigm_type,
                "hyperparameters": hps,
            })
            case_lines.append(f"  [{idx}] {algo.name} ({algo.paradigm_type}) {hps}")

        lines = [
            "Dry run summary:",
            f"  job: {self.name}",
            f"  workspace: {resolved_workspace}",
            f"  dataset: train={train_path}, test={test_path}",
            f"  sandbox: {sandbox_summary}",
            f"  test cases: {len(case_summaries)}",
            *case_lines,
        ]
        LOGGER.info("\n".join(lines))
        return {
            "job": self.name,
            "workspace": resolved_workspace,
            "dataset": {"train": train_path, "test": test_path},
            "sandbox": sandbox_summary,
            "test_cases": case_summaries,
        }

    @staticmethod
    def _dataset_input(dataset, keys):
        if dataset is None:
            return "<unset>"
        for key in keys:
            value = getattr(dataset, key, "")
            if value:
                return value
        return "<unset>"

    @staticmethod
    def _collect_hyperparameters(modules):
        hps = {}
        for module_type, module in modules.items():
            for name, value in module.hyperparameters.items():
                hps[f"{module_type}-{name}"] = value
        return hps

    def _sandbox_summary(self, test_cases):
        if self.sandbox_profile is None or not self.sandbox_profile.enabled:
            return "disabled"
        cloud = self.simulation.cloud_number if self.simulation is not None else 0
        edge = self.simulation.edge_number if self.simulation is not None else 0
        bw, latency = self.sandbox_profile.network()
        paradigms = sorted({tc.algorithm.paradigm_type for tc in test_cases})
        if len(paradigms) == 1:
            mem, cpu = self.sandbox_profile.resources(paradigms[0])
            res_text = f"memory={mem}MB, cpu={cpu}"
        elif paradigms:
            res_text = ", ".join(
                f"{p}: memory={self.sandbox_profile.resources(p)[0]}MB"
                f"/cpu={self.sandbox_profile.resources(p)[1]}"
                for p in paradigms
            )
        else:
            res_text = "memory=default, cpu=default"
        return f"enabled (cloud={cloud}, edge={edge}, {res_text}, network={bw}mbps-{latency}ms)"

    def _parse_config(self, config: dict):
        # pylint: disable=C0103
        for k, v in config.items():
            if k == str.lower(TestEnv.__name__):
                self._parse_testenv_config(v)
            elif k == str.lower(Rank.__name__):
                self._parse_rank_config(v)
            elif k == str.lower(Simulation.__name__):
                self._parse_simulation_config(v)
            else:
                if k in self.__dict__:
                    self.__dict__[k] = v

        self._check_fields()
        self._parse_sandbox_config()

    def _parse_testenv_config(self, config_file):
        if not utils.is_local_file(config_file):
            raise RuntimeError(f"not found testenv config file({config_file}) in local")

        try:
            config = utils.yaml2dict(config_file)
            self.test_env = TestEnv(config)
            self.testenv_url = config_file
        except Exception as err:
            raise RuntimeError(f"testenv config file({config_file}) is not supported, "
                            f"error: {err}") from err

    def _parse_rank_config(self, config):
        self.rank = Rank(config)

    def _parse_simulation_config(self, simulation_config):
        self.simulation = Simulation(simulation_config)

    def _parse_sandbox_config(self):
        """sandbox_profile (opt-in) runs the test cases in the simulation cluster."""
        if self.sandbox_profile is None:
            if self.device_simulation is not None:
                raise ValueError("benchmarkingjob's device_simulation needs a sandbox_profile.")
            return
        self.sandbox_profile = SandboxProfile(self.sandbox_profile, self.device_simulation)
        if self.sandbox_profile.enabled and self.simulation is None:
            raise ValueError("benchmarkingjob's sandbox_profile runs the test cases in the "
                             "simulation cluster; add a simulation block to build it.")
