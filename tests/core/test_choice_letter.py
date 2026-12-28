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

"""Tests for reading the chosen option from a model reply."""

import unittest

from core.common.utils import get_choice_letter


class TestGetChoiceLetter(unittest.TestCase):
    """Check which option is read from a reply."""

    def test_replies(self):
        """The chosen option is read, not the last capital letter."""
        cases = [
            ("B", "B"),
            ("B", "The answer is B"),
            ("B", "B. DNA"),
            ("C", "C. Carbon Dioxide"),
            ("A", "A) The Constitution"),
            ("A", "A. Both statements are true"),
            ("B", "B. DNA\n\nDNA stores the genetic code. All Cells have it."),
            ("D", "The answer is D. Although B looks close, it is wrong."),
            ("B", "The answer is not A. It is B."),
            ("A", "The correct answer is:\n\\(\\boxed{A}\\)"),
            ("B", "**Answer:** B"),
            ("B", "答案是B"),
            ("D", "The closest one is Option D.\n\nSo it is 5/6."),
            ("C", "A. 1\nB. 2\nThe right one is C"),
        ]
        for expected, reply in cases:
            with self.subTest(reply=reply):
                self.assertEqual(get_choice_letter(reply), expected)

    def test_no_option_named(self):
        """A reply that names no option is not given a letter by accident."""
        replies = [
            None, "", "Clearly, the shape is the **rectangle**.",
            "According to the problem, x = 20", "A square has four sides",
            "- Option C: 2\n- Option D: 4\nSo the smallest is **1**.",
        ]
        for reply in replies:
            with self.subTest(reply=reply):
                self.assertIsNone(get_choice_letter(reply))


if __name__ == "__main__":
    unittest.main()
