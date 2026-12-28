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

"""Tests for the metrics of the pose-estimation-llio example."""

import unittest
from pathlib import Path

import numpy as np

from core.testcasecontroller.metrics import get_metric_func

TESTENV = Path(__file__).parents[2] / "examples/industrialEI/pose-estimation-llio/testenv"
NAMES = ["drive_0009"]


def _score(name, true, pred):
    _, metric = get_metric_func({"name": name, "url": str(TESTENV / f"{name}.py")})
    return metric(NAMES, [(true, pred)])


def _straight(step, count=40):
    poses = np.stack([np.eye(4)] * count)
    poses[:, 0, 3] = np.arange(count) * step
    return poses


class TestPoseMetrics(unittest.TestCase):
    """The estimated poses are compared with the true ones."""

    def test_perfect_estimate(self):
        """A perfect estimate has no error, even though the car moves."""
        true = _straight(5)
        self.assertEqual(_score("position_error", true, true), 0)
        self.assertEqual(_score("orientation_error", true, true), 0)
        self.assertAlmostEqual(_score("trajectory_consistency", true, true), 1)

    def test_estimate_that_never_moves(self):
        """Standing still is not a good estimate of a moving car."""
        true, pred = _straight(5), _straight(0)
        self.assertAlmostEqual(_score("position_error", true, pred), 97.5)
        self.assertLess(_score("trajectory_consistency", true, pred), 0.5)

    def test_wrong_orientation(self):
        """A constant 90 degree turn is a 90 degree error."""
        true, pred = _straight(5), _straight(5)
        pred[:, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        self.assertAlmostEqual(_score("orientation_error", true, pred), 90)

    def test_all_sequences_count(self):
        """Every pose of every sequence is part of the average."""
        true = _straight(5)
        _, metric = get_metric_func(
            {"name": "position_error", "url": str(TESTENV / "position_error.py")})
        moved = true.copy()
        moved[:, 1, 3] += 4
        self.assertAlmostEqual(metric(NAMES, [(true, true), (true, moved)]), 2)

    def test_no_poses(self):
        """No result is an error, not a perfect score."""
        with self.assertRaises(ValueError):
            get_metric_func({"name": "position_error",
                             "url": str(TESTENV / "position_error.py")})[1](NAMES, [])


if __name__ == "__main__":
    unittest.main()
