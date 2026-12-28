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

import numpy as np
from sedna.common.class_factory import ClassType, ClassFactory

__all__ = ["orientation_error"]


@ClassFactory.register(ClassType.GENERAL, alias="orientation_error")
def orientation_error(y_true, y_pred, **kwargs):
    """
    Calculate orientation error metric for pose estimation.

    Args:
        y_true: Sequence names from the index file, not used
        y_pred: One (ground truth poses, estimated poses) pair per sequence, each [N, 4, 4]
        **kwargs: Additional arguments

    Returns:
        float: Average angle between estimated and true orientation in degrees
    """
    errors = []
    for true, pred in y_pred:
        # trace of (true rotation transposed @ estimated rotation)
        trace = np.sum(true[:, :3, :3] * pred[:, :3, :3], axis=(1, 2))
        errors.append(np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1))))
    return float(np.mean(np.concatenate(errors)))
