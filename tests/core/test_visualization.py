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

"""Regression tests for heatmap figure cleanup."""

import matplotlib.pyplot as plt
import pytest

from core.storymanager.visualization.visualization import draw_heatmap_picture


@pytest.mark.parametrize("save_fails", [False, True])
def test_heatmap_closes_its_figure(tmp_path, monkeypatch, save_fails):
    """Headless rendering must release its figure, including on save errors."""
    (tmp_path / "output").mkdir()
    previous = plt.figure()
    original_figures = set(plt.get_fignums())
    monkeypatch.setattr(plt, "show", lambda: None)

    def fail_save(*args, **kwargs):
        raise OSError("cannot write image")

    if save_fails:
        monkeypatch.setattr(plt, "savefig", fail_save)
    try:
        if save_fails:
            with pytest.raises(OSError, match="cannot write image"):
                draw_heatmap_picture(str(tmp_path), "accuracy", [[0.5]])
        else:
            for _ in range(3):
                draw_heatmap_picture(str(tmp_path), "accuracy", [[0.5]])
            assert (tmp_path / "output" / "accuracy-heatmap.png").is_file()

        assert set(plt.get_fignums()) == original_figures
    finally:
        for number in set(plt.get_fignums()) - original_figures:
            plt.close(number)
        plt.close(previous)
