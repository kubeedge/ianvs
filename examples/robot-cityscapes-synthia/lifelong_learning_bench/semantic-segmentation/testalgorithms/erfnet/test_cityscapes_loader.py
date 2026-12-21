"""Regression tests for the ERFNet Cityscapes loader.

Covers the BaseDataSource shapes from Sedna 0.6.x (multi-element object array,
inference with data.y=None, plain list of label paths, and 2D numpy label arrays).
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


def test_inference_with_none_labels(tmp_path):
    data = _make_data(tmp_path, 2)
    data.y = None
    ds = CityscapesSegmentation(types.SimpleNamespace(), data=data, split="test")
    assert len(ds) == 2
    sample, _ = ds[0]
    assert sample["image"].shape == (3, 8, 8)


def test_plain_list_of_label_paths_gives_single_channel_labels(tmp_path):
    data = _make_data(tmp_path, 2)
    ds = CityscapesSegmentation(
        types.SimpleNamespace(), data=[str(p) for p in data.y], split="test"
    )
    sample, _ = ds[0]
    assert tuple(sample["label"].shape) == (8, 8)


def test_2d_numpy_array_of_label_paths(tmp_path):
    data = _make_data(tmp_path, 2)
    arr = np.array([[str(p)] for p in data.y], dtype=object)
    ds = CityscapesSegmentation(types.SimpleNamespace(), data=arr, split="test")
    sample, _ = ds[0]
    assert tuple(sample["label"].shape) == (8, 8)


def test_eval_size_resizes_image_and_label_with_nearest(tmp_path):
    data = _make_data(tmp_path, 1)
    args = types.SimpleNamespace(eval_size=(16, 8))
    ds = CityscapesSegmentation(args, data=data, split="test")
    sample, _ = ds[0]
    assert tuple(sample["image"].shape) == (3, 8, 16)
    assert tuple(sample["label"].shape) == (8, 16)
    assert float(sample["label"].unique().item()) == 3.0
