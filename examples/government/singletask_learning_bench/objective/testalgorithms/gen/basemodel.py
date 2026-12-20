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

"""Generative base model for the objective government benchmark.

Answers each multiple-choice question with 3-shot prompting: three other
questions from the test set, with their reference answers, are prepended
to the conversation. The shots are sampled with a fixed seed so repeated
benchmark runs are reproducible.

The model is configurable through the algorithm hyperparameters, e.g.:

    hyperparameters:
      - model:
          values:
            - "Qwen/Qwen2-0.5B-Instruct"
      - seed:
          values:
            - 42
      - max_new_tokens:
          values:
            - 512
"""

import logging
import os
import random

import torch
from tqdm import tqdm

from sedna.common.class_factory import ClassType, ClassFactory
from core.common.log import LOGGER

from transformers import AutoModelForCausalLM, AutoTokenizer

logging.disable(logging.WARNING)

__all__ = ["BaseModel"]

os.environ['BACKEND_TYPE'] = 'TORCH'

DEFAULT_MODEL = "Qwen/Qwen2-0.5B-Instruct"


def _load_model(model_name, device_map):
    """Load the model; transformers >= 4.56 renamed torch_dtype to dtype."""
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_name, dtype="auto", device_map=device_map)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map=device_map)


@ClassFactory.register(ClassType.GENERAL, alias="gen")
class BaseModel:

    def __init__(self, **kwargs):
        self.model_name = kwargs.get("model", DEFAULT_MODEL)
        self.seed = int(kwargs.get("seed", 42))
        self.max_new_tokens = int(kwargs.get("max_new_tokens", 512))
        self.shots = int(kwargs.get("shots", 3))

        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        LOGGER.info("gen basemodel: loading %s on %s", self.model_name, self.device)

        self.model = _load_model(self.model_name, "auto")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

    def train(self, train_data, valid_data=None, **kwargs):
        LOGGER.info("BaseModel doesn't need to train")

    def save(self, model_path):
        LOGGER.info("BaseModel doesn't need to save")

    def predict(self, data, input_shape=None, **kwargs):
        LOGGER.info("BaseModel predict")
        LOGGER.info("Dataset: %s", data.dataset_name)
        LOGGER.info("Description: %s", data.description)
        LOGGER.info("Data Level 1 Dim: %s", data.level_1_dim)
        LOGGER.info("Data Level 2 Dim: %s", data.level_2_dim)

        rng = random.Random(self.seed)
        answer_list = []
        for line in tqdm(data.x, desc="Processing", unit="question"):
            history = []
            if self.shots > 0 and len(data.x) > self.shots + 1:
                indices = rng.sample([i for i, other in enumerate(data.x) if other != line],
                                     self.shots)
                for idx in indices:
                    history.append({"role": "user", "content": data.x[idx]})
                    history.append({"role": "assistant", "content": data.y[idx]})
            history.append({"role": "user", "content": line})
            answer_list.append(self._infer(history))
        return answer_list

    def load(self, model_url=None):
        LOGGER.info("BaseModel doesn't need to load")

    def evaluate(self, data, model_path, **kwargs):
        LOGGER.info("BaseModel doesn't need to evaluate")

    def _infer(self, messages):
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        generated_ids = self.model.generate(
            model_inputs.input_ids,
            max_new_tokens=self.max_new_tokens,
            temperature=0.1,
            top_p=0.9
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response
