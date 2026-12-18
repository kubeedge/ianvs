# Copyright 2026 The KubeEdge Authors.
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

"""Prefill latency metric (ms) for LLM edge single-task benchmark."""

from sedna.common.class_factory import ClassType, ClassFactory

__all__ = ["prefill_latency"]


@ClassFactory.register(ClassType.GENERAL, alias="prefill_latency")
def prefill_latency(y_true, y_pred):  # pylint: disable=unused-argument
    """Compute mean prompt-evaluation (prefill) latency in milliseconds."""
    results_list = y_pred.get("results", []) if isinstance(y_pred, dict) else []
    num_requests = len(results_list)
    if num_requests == 0:
        return 0.0
    total_prefill_latency = sum(
        result.get("prefill_latency", 0.0) for result in results_list
    )
    return total_prefill_latency / num_requests
