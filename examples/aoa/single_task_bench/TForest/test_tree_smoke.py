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

"""Synthetic smoke test for Tree train/predict.

Uses generated data only. It does not run the TForest example end to end:
the dataset and the intermediate artifacts it needs are not in the repository.

Run from this folder: python -m unittest -v test_tree_smoke
"""

import unittest

import numpy as np
from sklearn.metrics import mean_absolute_error

from tree import Tree


class TreeSmokeTest(unittest.TestCase):
    """Train and query one Tree on a small synthetic regression problem."""

    def test_train_and_predict(self):
        rng = np.random.RandomState(0)
        features = rng.uniform(-1, 1, size=(200, 4))
        labels = 2 * features[:, 0] + features[:, 1]
        train_x, test_x = features[:160], features[160:]
        train_y, test_y = labels[:160], labels[160:]

        tree = Tree(train_x, test_x, train_y, test_y)
        tree.train()
        predictions = tree.predict(test_x)

        self.assertEqual(predictions.shape, test_y.shape)
        # Despite its name, Tree.r2 stores the negative mean absolute error.
        error = mean_absolute_error(test_y, predictions)
        self.assertAlmostEqual(tree.r2, -error)
        self.assertAlmostEqual(tree.predict_score(tree.model), -error)
        # The model must beat always predicting the training mean.
        baseline = np.full_like(test_y, train_y.mean())
        self.assertLess(error, mean_absolute_error(test_y, baseline))


if __name__ == "__main__":
    unittest.main()
