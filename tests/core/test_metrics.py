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

"""Pins the samples transfer ratio reported by samples_transfer_ratio_func
(core/testcasecontroller/metrics/metrics.py).

Transferred samples are a subset of the inference samples, so a round where
every inference sample was transferred reports 1.0. The old `+ 1` denominator
biased every non-zero value (1/1 gave 0.5, 4/4 gave 0.8, 10/5 gave 0.4545).
"""

import pytest

from core.common.constant import SystemMetricType
from core.testcasecontroller.metrics.metrics import samples_transfer_ratio_func

_KEY = SystemMetricType.SAMPLES_TRANSFER_RATIO.value


@pytest.mark.parametrize(
    "batches, expected",
    [
        ([(list(range(1)), list(range(1)))], 1.0),
        ([(list(range(4)), list(range(4)))], 1.0),
        ([(list(range(10)), list(range(5)))], 0.5),
        ([(list(range(4)), list(range(4))), (list(range(6)), list(range(1)))], 0.5),
        ([(list(range(10)), list(range(1)))], 0.1),
        ([(list(range(50)), list(range(46)))], 0.92),
        ([(list(range(10)), [])], 0.0),
        ([], 0.0),
    ],
)
def test_samples_transfer_ratio_is_transferred_over_inferred(batches, expected):
    assert samples_transfer_ratio_func({_KEY: batches}) == expected
