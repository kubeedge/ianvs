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

"""Regression tests for matching validator diagnostics across Git hunks."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.regression_detector import GitLineMapper  # pylint: disable=wrong-import-position


class GitLineMapperTests(unittest.TestCase):
    def test_insertions_around_an_unchanged_diagnostic(self):
        mapper = GitLineMapper("", "")
        # git diff -U0: @@ -1,0 +2 @@ and @@ -2,0 +4 @@
        mapper.hunks_by_file["job.yaml"] = [(1, 0, 1), (2, 0, 1)]
        self.assertEqual(mapper.map_line("job.yaml", 2), 3)
        self.assertEqual(mapper.map_line("job.yaml", 3), 5)

    def test_leading_insertion_and_replacement(self):
        mapper = GitLineMapper("", "")
        mapper.hunks_by_file["job.yaml"] = [(0, 0, 2), (2, 1, 1)]
        self.assertEqual(mapper.map_line("job.yaml", 1), 3)
        self.assertIsNone(mapper.map_line("job.yaml", 2))
