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

"""Generative base model for the subjective government benchmark.

Answers each open-ended question with the local model, then asks an
LLM judge to score the answer. The judge defaults to DeepSeek
(DEEPSEEK_API_KEY) and can be repointed to any OpenAI-compatible API
with the judge_base_url / judge_model hyperparameters and the
JUDGE_API_KEY environment variable.

The model is configurable through the algorithm hyperparameters, e.g.:

    hyperparameters:
      - model:
          values:
            - "Qwen/Qwen2-0.5B-Instruct"
"""

import logging
import os

import torch
from tqdm import tqdm

from sedna.common.class_factory import ClassType, ClassFactory
from core.common.log import LOGGER

from transformers import AutoModelForCausalLM, AutoTokenizer
from openai import OpenAI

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
        self.max_new_tokens = int(kwargs.get("max_new_tokens", 512))
        self.judge_base_url = kwargs.get("judge_base_url", "https://api.deepseek.com")
        self.judge_model = kwargs.get("judge_model", "deepseek-v4-flash")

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

        answer_list = []
        for line in tqdm(data.x, desc="Processing", unit="question"):
            history = [{"role": "user", "content": line}]
            response = self._infer(history)
            answer_list.append(response)

        judgement_list = []

        # evaluate by llm
        for index in tqdm(range(len(answer_list)), desc="Evaluating", ascii=False, ncols=75):
            prompt = data.judge_prompts[index] + answer_list[index]
            judgement = self._judge_generate(prompt)
            judgement_list.append(judgement)

        return judgement_list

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

    def _judge_generate(self, user_question, system=None):
        key = os.getenv("JUDGE_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        # the validator's mock runtime (IANVS_LLM_MOCK=1) intercepts the OpenAI
        # client before any network call, so the key is only required for real runs
        if not key and not os.environ.get("IANVS_LLM_MOCK"):
            raise ValueError(
                "Set JUDGE_API_KEY (or DEEPSEEK_API_KEY) in your environment for the LLM judge. "
                "The judge defaults to DeepSeek; repoint it with the judge_base_url and "
                "judge_model hyperparameters."
            )
        client = OpenAI(api_key=key, base_url=self.judge_base_url)

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_question})

        response = client.chat.completions.create(
            model=self.judge_model,
            messages=messages,
            stream=False
        )
        return response.choices[0].message.content
