import logging
import sys
from pathlib import Path
from types import ModuleType

import pytest

from quito.config.model import TiRexModelConfig
from quito.models.tirex import TiRex


def test_default_backend():
    assert TiRexModelConfig().backend == "torch"


def test_cuda_backend():
    assert TiRexModelConfig(backend="cuda").backend == "cuda"


def test_invalid_backend():
    with pytest.raises(ValueError, match="backend"):
        TiRexModelConfig(backend="foo")


@pytest.fixture
def fake_tirex(monkeypatch):
    calls = []
    loaded_model = object()
    module = ModuleType("tirex")

    class TiRexZero:
        @staticmethod
        def from_pretrained(path, backend):
            calls.append((path, backend))
            return loaded_model

    module.TiRexZero = TiRexZero
    monkeypatch.setitem(sys.modules, "tirex", module)
    return calls, loaded_model


@pytest.mark.parametrize("backend", ["torch", "cuda", None])
def test_load_backend(backend, fake_tirex, caplog):
    config = TiRexModelConfig()
    if backend is None:
        from transformers import PretrainedConfig

        legacy_config = config.to_dict()
        legacy_config.pop("backend")
        config = PretrainedConfig(**legacy_config)
    else:
        config.backend = backend
    model = TiRex(config)
    with caplog.at_level(logging.INFO):
        model._load("NX-AI/TiRex")
    expected_backend = backend or "torch"
    calls, loaded_model = fake_tirex
    assert calls == [("NX-AI/TiRex", expected_backend)]
    assert model.model is loaded_model
    assert sum("Loading TiRex with backend" in r.message for r in caplog.records) == 1


@pytest.mark.parametrize("pretrained_path", [None, "NX-AI/TiRex"])
def test_yaml_config_backend(pretrained_path, fake_tirex):
    try:
        from omegaconf import OmegaConf
        from quito.config import AutoConfig
        from quito.models import AutoModel
    except ImportError as exc:
        pytest.skip(f"Config loading requires optional dependencies: {exc}")

    config_path = Path(__file__).resolve().parents[1] / "configs/evaluate/tirex/config.yaml"
    config_dict = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    config_dict["model"] = {"model_name": "TiRex", "backend": "cuda"}
    if pretrained_path:
        config_dict["model"]["pretrained_model_name_or_path"] = pretrained_path
    else:
        config_dict["resume"]["checkpoint_path"] = "NX-AI/TiRex"
    _, model_config, _ = AutoConfig.from_config(
        config=OmegaConf.create(config_dict), rank=-1, world_size=-1, local_rank=-1,
    )
    model = AutoModel.from_config(model_config, local_rank=-1)
    assert model.config.backend == "cuda"
    assert fake_tirex[0] == [("NX-AI/TiRex", "cuda")]
