"""Unit tests for Ianvs common file and configuration utilities."""

import pytest
import yaml

from core.common import utils


def test_is_local_file(tmp_path):
    """Recognize existing files and reject directories and missing paths."""
    file_path = tmp_path / "dataset.csv"
    file_path.write_text("id,value\n1,42\n", encoding="utf-8")

    assert utils.is_local_file(str(file_path))
    assert not utils.is_local_file(str(tmp_path))
    assert not utils.is_local_file(str(tmp_path / "missing.csv"))


def test_is_local_dir(tmp_path):
    """Recognize existing directories and reject files and missing paths."""
    directory = tmp_path / "datasets"
    directory.mkdir()

    file_path = tmp_path / "config.yaml"
    file_path.touch()

    assert utils.is_local_dir(str(directory))
    assert not utils.is_local_dir(str(file_path))
    assert not utils.is_local_dir(str(tmp_path / "missing"))


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("metadata.json", "jsonforllm"),
        ("datasets/metadata.json", "jsonforllm"),
        ("datasets/data.json", "json"),
        ("training.csv", "csv"),
        ("config.yaml", "yaml"),
        ("dataset.v2.jsonl", "jsonl"),
        ("README", ""),
        ("archive.tar.gz", "gz"),
        (".gitignore", ""),
    ],
)
def test_get_file_format(filename, expected):
    """Identify file formats and special metadata filenames."""
    assert utils.get_file_format(filename) == expected


@pytest.mark.parametrize("extension", [".yaml", ".yml"])
def test_yaml2dict_valid_config(tmp_path, extension):
    """Load nested YAML configuration using supported extensions."""
    config = tmp_path / f"config{extension}"

    config.write_text(
        "algorithm:\n"
        "  name: example\n"
        "  epochs: 10\n"
        "  enabled: true\n"
        "  layers: [32, 64]\n",
        encoding="utf-8",
    )

    expected = {
        "algorithm": {
            "name": "example",
            "epochs": 10,
            "enabled": True,
            "layers": [32, 64],
        }
    }

    assert utils.yaml2dict(str(config)) == expected


def test_yaml2dict_invalid_extension(tmp_path):
    """Reject configuration files with unsupported extensions."""
    config = tmp_path / "config.txt"
    config.write_text("epochs: 10\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="yaml format"):
        utils.yaml2dict(str(config))


def test_yaml2dict_missing_file(tmp_path):
    """Raise FileNotFoundError for a missing YAML configuration."""
    missing = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        utils.yaml2dict(str(missing))


def test_yaml2dict_malformed_yaml(tmp_path):
    """Propagate parsing errors for malformed YAML configurations."""
    config = tmp_path / "invalid.yaml"
    config.write_text("layers: [32, 64\n", encoding="utf-8")

    with pytest.raises(yaml.YAMLError):
        utils.yaml2dict(str(config))