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

from sedna.common.class_factory import ClassType, ClassFactory

__all__ = ["tokens_per_second"]


@ClassFactory.register(ClassType.GENERAL, alias="tokens_per_second")
def tokens_per_second(_, y_pred):
    """
    the generation speed of the model: all generated tokens divided by the time spent
    generating them, without the time to download and load the model.
    """
    tokens = sum(pred["tokens"] for pred in y_pred)
    seconds = sum(pred["seconds"] for pred in y_pred)
    return round(tokens / seconds, 2) if seconds else 0.0
