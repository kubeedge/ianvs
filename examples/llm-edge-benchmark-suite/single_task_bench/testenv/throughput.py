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

"""Throughput metric (requests per second) for LLM edge single-task benchmark."""

from sedna.common.class_factory import ClassType, ClassFactory

__all__ = ["throughput"]


@ClassFactory.register(ClassType.GENERAL, alias="throughput")
def throughput(y_true, y_pred):  # pylint: disable=unused-argument
    """Compute average request throughput in requests per second."""
    results_list = y_pred.get("results", []) if isinstance(y_pred, dict) else []
    num_requests = len(results_list)
    if num_requests == 0:
        return 0.0
    total_latency_ms = sum(result.get("total_time", 0.0) for result in results_list)
    if total_latency_ms <= 0:
        return 0.0
    return (num_requests * 1000.0) / total_latency_ms
