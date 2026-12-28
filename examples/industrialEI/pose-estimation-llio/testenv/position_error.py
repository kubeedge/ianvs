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

__all__ = ["position_error"]


@ClassFactory.register(ClassType.GENERAL, alias="position_error")
def position_error(y_true, y_pred, **kwargs):
    """
    Calculate position error metric for pose estimation.

    Args:
        y_true: Sequence names from the index file, not used
        y_pred: One (ground truth poses, estimated poses) pair per sequence, each [N, 4, 4]
        **kwargs: Additional arguments

    Returns:
        float: Average distance between estimated and true position in meters
    """
    errors = [np.linalg.norm(true[:, :3, 3] - pred[:, :3, 3], axis=1) for true, pred in y_pred]
    return float(np.mean(np.concatenate(errors)))
