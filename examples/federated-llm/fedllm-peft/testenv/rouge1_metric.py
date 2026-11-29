# Copyright 2025 The KubeEdge Authors.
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

"""Metric callback that computes ROUGE-1 only."""
from evaluate import load as load_metric
from sedna.common.class_factory import ClassFactory, ClassType

__all__ = ["rouge1_metric"]

@ClassFactory.register(ClassType.GENERAL, alias="rouge1_metric")
def rouge1_metric(y_true, y_pred, **kwargs):
    if isinstance(y_true, dict) and isinstance(y_pred, dict):
        keys = [k for k in y_true if k in y_pred]
        refs = [y_true[k] for k in keys]
        preds = [y_pred[k] for k in keys]
    elif isinstance(y_true, dict):
        refs = list(y_true.values())
        preds = list(y_pred)
    elif isinstance(y_pred, dict):
        refs = list(y_true)
        preds = list(y_pred.values())
    else:
        refs = list(y_true)
        preds = list(y_pred)

    if not refs or not preds:
        return 0.0

    rouge = load_metric("rouge")
    score = rouge.compute(predictions=preds, references=refs, use_stemmer=True)["rouge1"]
    return round(float(score), 4)
