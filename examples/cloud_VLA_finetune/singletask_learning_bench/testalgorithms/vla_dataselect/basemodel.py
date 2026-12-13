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

"""OpenVLA fine-tuning (LoRA) and LIBERO evaluation as an Ianvs basemodel."""

from __future__ import absolute_import, division, print_function

import gc
import inspect
import os
import sys

from sedna.common.class_factory import ClassType, ClassFactory

COMPONENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vla_component")
if not os.path.isdir(COMPONENT_DIR):
    raise ImportError(
        f"vla_component not found at {COMPONENT_DIR}. Clone it first, see the "
        "README of this example (Step 3: VLA Clone)."
    )
# vla_component imports its own `prismatic` and `experiments` packages by top-level name
if COMPONENT_DIR not in sys.path:
    sys.path.insert(0, COMPONENT_DIR)

# pylint: disable=wrong-import-position
from finetuning import run_finetune, build_cfg
from generation import run_inference, build_generation_cfg

__all__ = ["OpenVLA_Finetune"]

os.environ["BACKEND_TYPE"] = "TORCH"

# paths in the algorithm yaml may be relative to the directory ianvs is started from
_PATH_KEYS = ("vla_path", "data_root_dir", "run_root_dir", "adapter_tmp_dir",
              "pretrained_checkpoint", "local_log_dir")


def _resolve(key, value):
    if key in _PATH_KEYS and isinstance(value, str) and value.startswith((".", "/")):
        return os.path.abspath(value)
    return value


def _params_of(func):
    return set(inspect.signature(func).parameters)


@ClassFactory.register(ClassType.GENERAL, alias="OpenVLA_Finetune")
class OpenVLA_Finetune:  # pylint: disable=invalid-name
    """
    Fine-tunes OpenVLA on a LIBERO RLDS dataset, then evaluates it in the
    LIBERO simulator. Every hyperparameter in vla_algorithm.yaml is passed to
    the fine-tuning config, the evaluation config, or both, by name.

    Set `skip_train: true` to only evaluate `initial_model_url`, e.g. one of the
    released OpenVLA LIBERO checkpoints.
    """

    def __init__(self, **kwargs):
        self.skip_train = bool(kwargs.pop("skip_train", False))

        self.config_args = {
            "batch_size": 1,
            "max_steps": 50,
            "save_steps": 50,
            "learning_rate": 5e-4,
            "grad_accumulation_steps": 1,
            "image_aug": True,
            "shuffle_buffer_size": 100000,
            "save_latest_checkpoint_only": True,
            "use_lora": True,
            "lora_rank": 32,
            "lora_dropout": 0.0,
            "use_quantization": False,
            "wandb_project": None,
            "wandb_entity": None,
            "run_id_note": None,
        }
        self.test_config_args = {
            "model_family": "openvla",
            "center_crop": True,
            "seed": 7,
            "load_in_8bit": False,
            "load_in_4bit": False,
            "num_steps_wait": 10,
            "num_trials_per_task": 2,
            "run_id_note": None,
            "use_wandb": False,
        }

        train_keys = _params_of(build_cfg)
        test_keys = _params_of(build_generation_cfg)
        unknown = set(kwargs) - train_keys - test_keys
        if unknown:
            raise ValueError(f"unknown hyperparameters for OpenVLA_Finetune: {sorted(unknown)}")
        for key, value in kwargs.items():
            value = _resolve(key, value)
            if key in train_keys:
                self.config_args[key] = value
            if key in test_keys:
                self.test_config_args[key] = value

        self.checkpoint_path = None

    def train(self, train_data, **kwargs):  # pylint: disable=unused-argument
        """Fine-tune the base model (BASE_MODEL_URL, i.e. `initial_model_url`)."""
        if self.skip_train:
            return None

        self.config_args.setdefault("vla_path", os.environ.get("BASE_MODEL_URL"))
        for key in ("vla_path", "data_root_dir", "dataset_name", "run_root_dir"):
            if not self.config_args.get(key):
                raise ValueError(f"OpenVLA_Finetune needs `{key}` to fine-tune.")
        self.config_args.setdefault("adapter_tmp_dir", self.config_args["run_root_dir"])

        cfg = build_cfg(**self.config_args)
        print(f"FinetuneConfig parameters: {cfg}")
        self.checkpoint_path = run_finetune(nproc_per_node=1, cfg=cfg)

        # free the training model before the evaluation loads another one
        gc.collect()
        try:
            import torch  # pylint: disable=import-outside-toplevel
            torch.cuda.empty_cache()
        except ImportError:
            pass
        return self.checkpoint_path

    def save(self, model_path=None):  # pylint: disable=unused-argument
        """The fine-tuned checkpoint is already written by training; return where it is."""
        return self.checkpoint_path

    def load(self, model_url=None):
        """Evaluate `model_url`: the trained checkpoint, or `initial_model_url` without training."""
        if model_url:
            self.test_config_args["pretrained_checkpoint"] = _resolve(
                "pretrained_checkpoint", model_url)

    def predict(self, data, **kwargs):  # pylint: disable=unused-argument
        """Run LIBERO rollouts; returns the path of a jsonl file with one line per episode."""
        if not self.test_config_args.get("pretrained_checkpoint"):
            raise ValueError("no checkpoint to evaluate, set `initial_model_url` or train first.")
        gen_cfg = build_generation_cfg(**self.test_config_args)
        print(f"GenerateConfig parameters: {gen_cfg}")
        return run_inference(gen_cfg)
