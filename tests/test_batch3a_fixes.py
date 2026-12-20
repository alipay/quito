import importlib.util
import sys
import tomllib
from enum import Enum
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import yaml
from setuptools import find_packages

from quito.config.training import TrainerConfig
from quito.models import AutoModel, TSTransformer
from quito.models.utils.tstransformer_utils import masked_std


ROOT = Path(__file__).resolve().parents[1]


def test_package_discovery_and_pytest_options():
    packages = set(find_packages(where=str(ROOT), include=["quito*"]))
    for directory in (ROOT / "quito").rglob("*"):
        if directory.is_dir() and any(directory.glob("*.py")):
            assert ".".join(directory.relative_to(ROOT).parts) in packages
    assert "quito" in packages
    with (ROOT / "pyproject.toml").open("rb") as file:
        config = tomllib.load(file)
    setuptools = config["tool"]["setuptools"]
    assert setuptools["packages"]["find"]["include"] == ["quito*"]
    assert setuptools["package-data"]["quito"] == ["py.typed"]
    options = config["tool"]["pytest"]["ini_options"]["addopts"]
    assert "--verbose" in options
    assert not any(option.startswith("--cov") for option in options)


def test_trainer_config_defaults():
    first, second = TrainerConfig(), TrainerConfig()
    assert first.loss_kwargs == {}
    first.loss_kwargs["example"] = True
    assert second.loss_kwargs == {}


def test_list_models():
    models = AutoModel.list_models()
    assert models
    assert all(isinstance(model, str) for model in models)


def test_list_models_with_enum_keys(monkeypatch):
    class ModelName(Enum):
        EXAMPLE = "Example"

    monkeypatch.setattr("quito.models.auto.MODEL_MAPPING", {"Plain": object, ModelName.EXAMPLE: object})
    assert AutoModel.list_models() == ["Plain", "Example"]


@pytest.mark.parametrize("path", sorted((ROOT / "configs/tune").glob("*/config.yaml")), ids=lambda p: p.parent.name)
def test_tuning_model_registered(path):
    config = yaml.safe_load(path.read_text())
    assert config["model"]["model_name"] in AutoModel.list_models()


def test_merge_main(monkeypatch, capsys):
    path = ROOT / "examples/data_analysis/merge_train_valid_test.py"
    spec = importlib.util.spec_from_file_location("batch3a_merge", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", [str(path), "--help"])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 0
    assert "--data_dir" in capsys.readouterr().out
    merge = Mock()
    monkeypatch.setattr(module, "merge_train_valid_test", merge)
    monkeypatch.setattr(sys, "argv", [str(path)])
    module.main()
    merge.assert_called_once_with("datasets/parquet_data", "datasets/full_data")


@pytest.mark.parametrize("unbiased", [True, False])
@pytest.mark.parametrize("partial", [True, False])
def test_masked_std(unbiased, partial):
    x = torch.tensor([[1., 4., 7., 10.], [2., 6., 9., 15.]])
    mask = torch.ones_like(x, dtype=torch.bool)
    if partial:
        mask[0, 1] = False
        mask[1, 2:] = False
    expected = torch.stack([row[valid].std(unbiased=unbiased) for row, valid in zip(x, mask)])
    actual = masked_std(x, mask, dim=1, keepdim=True, unbiased=unbiased)
    torch.testing.assert_close(actual, expected.unsqueeze(1))


@pytest.mark.parametrize("quantiles", [False, True])
def test_predict_denormalizes(quantiles):
    prediction = torch.arange(24.).reshape(2, 4, 3)
    mean = torch.tensor([[[10., 20., 30.]], [[40., 50., 60.]]])
    std = torch.tensor([[[2., 3., 4.]], [[5., 6., 7.]]])
    if quantiles:
        prediction = torch.stack([prediction, prediction + 1], dim=-1)
    # Exercise predict without constructing the transformer network.
    model = Mock()
    model.forward.return_value = prediction, mean, std
    expected = prediction * (std.unsqueeze(-1) if quantiles else std)
    expected += mean.unsqueeze(-1) if quantiles else mean
    torch.testing.assert_close(TSTransformer.predict(model, x=torch.zeros(2, 4, 3)), expected)
