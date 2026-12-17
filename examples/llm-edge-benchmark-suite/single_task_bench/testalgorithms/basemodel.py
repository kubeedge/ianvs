# Copyright 2023 The KubeEdge Authors.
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

"""Llama.cpp base model wrapper for LLM edge single-task benchmarking."""

from contextlib import redirect_stderr
import io
import logging
import os
import re
import time

from llama_cpp import Llama
import psutil
from sedna.common.class_factory import ClassFactory, ClassType

logging.getLogger().setLevel(logging.INFO)


@ClassFactory.register(ClassType.GENERAL, alias="LlamaCppModel")
class LlamaCppModel:
    """Single-task learning wrapper around ``llama_cpp.Llama``."""

    def __init__(self, **kwargs):
        """Initialize the GGUF model via ``llama_cpp.Llama``."""
        model_path = kwargs.get("model_path")
        if not model_path:
            raise ValueError("Model path is required.")
        self.model_path = model_path
        self.max_samples = kwargs.get("max_samples")
        quantization_type = kwargs.get("quantization_type", None)
        if quantization_type:
            logging.info("Using quantization type: %s", quantization_type)

        self.model = Llama(
            model_path=model_path,
            n_ctx=kwargs.get("n_ctx", 512),
            n_gpu_layers=kwargs.get("n_gpu_layers", 0),
            seed=kwargs.get("seed", -1),
            f16_kv=kwargs.get("f16_kv", True),
            logits_all=kwargs.get("logits_all", False),
            vocab_only=kwargs.get("vocab_only", False),
            use_mlock=kwargs.get("use_mlock", False),
            embedding=kwargs.get("embedding", False),
        )

    def preprocess(self, data=None, **kwargs):  # pylint: disable=unused-argument
        """No-op preprocessing hook called by SingleTaskLearning."""
        return data

    def _predict_one(self, prompt, process, **kwargs):
        """Run inference on a single prompt and collect timing and memory metrics."""
        prompt_start_time = time.time()
        stderr_buf = io.StringIO()
        with redirect_stderr(stderr_buf):
            output = self.model(
                prompt=prompt,
                max_tokens=kwargs.get("max_tokens", 32),
                stop=kwargs.get("stop", ["Q:", "\n"]),
                echo=kwargs.get("echo", True),
                temperature=kwargs.get("temperature", 0.8),
                top_p=kwargs.get("top_p", 0.95),
                top_k=kwargs.get("top_k", 40),
                repeat_penalty=kwargs.get("repeat_penalty", 1.1),
            )

        timings = self._parse_timings(stderr_buf.getvalue())
        choices = output.get("choices", []) if isinstance(output, dict) else []
        return {
            "generated_text": choices[0].get("text", "") if choices else "",
            "total_time": (time.time() - prompt_start_time) * 1000.0,
            "prefill_latency": timings.get("prompt_eval_time", 0.0),
            "mem_usage": process.memory_info().rss,
        }

    def predict(self, data, input_shape=None, **kwargs):  # pylint: disable=unused-argument
        """Run inference over prompts and collect latency, prefill, and RSS metrics."""
        max_samples = kwargs.get("max_samples", self.max_samples)
        if max_samples is not None:
            if isinstance(max_samples, bool) or int(max_samples) < 0:
                raise ValueError(
                    f"max_samples must be a non-negative integer, got {max_samples!r}."
                )
            data = data[:int(max_samples)]

        process = psutil.Process(os.getpid())
        results = [self._predict_one(prompt, process, **kwargs) for prompt in data]
        return {"results": results}

    @staticmethod
    def _parse_timings(stderr_output):
        """Extract timing values from llama.cpp stderr output."""
        timings = {}
        pattern = re.compile(
            r"llama_(?:print_timings|perf_context_print):\s*(.+?)\s*=\s*([0-9\.]+)\s*ms"
        )
        for line in stderr_output.splitlines():
            match = pattern.match(line)
            if match:
                key = match.group(1).strip().lower().replace(" ", "_")
                timings[key] = float(match.group(2))
        return timings

    def evaluate(self, data, model_path=None, **kwargs):
        """Evaluate predictions with the configured metric callable."""
        if data is None or data.x is None:
            raise ValueError("Evaluation data is None.")

        if model_path:
            self.load(model_path)

        predict_dict = self.predict(data.x, **kwargs)

        metric = kwargs.get("metric")
        if metric is None:
            raise ValueError("No metric provided in kwargs.")

        metric_name, metric_func = metric
        if callable(metric_func):
            metric_value = metric_func(None, predict_dict)
            return {metric_name: metric_value}
        raise ValueError(
            f"Metric function {metric_name} is not callable or not provided."
        )

    def save(self, model_path):  # pylint: disable=unused-argument
        """No-op save hook; pre-trained GGUF weights stay on disk."""
        return self.model_path

    def load(self, model_url):
        """No-op load hook; GGUF model is loaded on initialization."""

    def train(self, train_data, valid_data=None, **kwargs):  # pylint: disable=unused-argument
        """No-op train hook for pre-trained GGUF inference."""
        return None
