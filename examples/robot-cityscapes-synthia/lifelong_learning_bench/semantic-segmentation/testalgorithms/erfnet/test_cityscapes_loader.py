"""Regression tests for the ERFNet Cityscapes loader.

Sedna 0.6.x passes BaseDataSource.x as a numpy object array; the loader used
to test its truthiness (fails for more than one sample). Evaluation passes a
plain list of label paths, which must stay single-channel labels.
"""
import os
import sys
import types

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ERFNet"))
from dataloaders.datasets.cityscapes import CityscapesSegmentation  # noqa: E402


def _make_data(tmp_path, n):
    x = np.empty((n, 1), dtype=object)
    labels = []
    for i in range(n):
        img, lbl = tmp_path / f"img{i}.png", tmp_path / f"lbl{i}.png"
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(img)
        Image.fromarray(np.full((8, 8), 3, dtype=np.uint8)).save(lbl)
        x[i, 0] = str(img)
        labels.append(str(lbl))
    return types.SimpleNamespace(x=x, y=np.array(labels, dtype=object))


def test_object_array_data_with_several_samples(tmp_path):
    data = _make_data(tmp_path, 3)
    ds = CityscapesSegmentation(types.SimpleNamespace(), data=data, split="test")
    assert len(ds) == 3
    sample, _ = ds[0]
    assert tuple(sample["label"].shape) == (8, 8)


def test_plain_list_of_label_paths_gives_single_channel_labels(tmp_path):
    data = _make_data(tmp_path, 2)
    ds = CityscapesSegmentation(types.SimpleNamespace(), data=[str(p) for p in data.y], split="test")
    sample, _ = ds[0]
    assert tuple(sample["label"].shape) == (8, 8)
