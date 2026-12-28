"""CPU regression tests for configurable RevIN training loss space."""

import pytest
import torch
from torch import nn

from quito.config.model import (
    DLinearModelConfig,
    ModelConfig,
    PatchTSTModelConfig,
    PyraFormerModelConfig,
    TiRexModelConfig,
)
from quito.models.dlinear import DLinear
from quito.models.patchtst import PatchTST


@pytest.fixture(params=["dlinear", "patchtst"])
def model(request):
    torch.manual_seed(12)
    common = dict(
        seq_len=8, forecast_horizon=2, decoder_label_len=2,
        enc_in=2, input_dim=2, output_dim=2, c_out=2,
    )
    if request.param == "dlinear":
        result = DLinear(DLinearModelConfig(kernel_size=3, **common), local_rank=-1)
    else:
        config = PatchTSTModelConfig(
            patch_len=4, stride=2, e_layers=1, n_heads=2, d_model=8, d_ff=16,
            dropout=0.0, fc_dropout=0.0, head_dropout=0.0, **common,
        )
        result = PatchTST(config, local_rank=-1)
    result.loss_fn = nn.MSELoss()
    result.eval()
    return result


def batch():
    x = torch.arange(32, dtype=torch.float32).reshape(2, 8, 2) / 3
    y = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2) / 2 + 1
    return x, y


def manual_prediction(model, x, y):
    means = x.mean(1, keepdim=True).detach()
    centered = x - means
    stdev = torch.sqrt(centered.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
    norm_x = centered / stdev
    norm_y = (y - means) / stdev
    decoder = torch.cat([
        norm_y[:, :model.decoder_label_len, :],
        torch.zeros_like(norm_y[:, -model.forecast_horizon:, :]),
    ], dim=1)
    return model.forward(x=norm_x, y=decoder), norm_y, means, stdev


@pytest.mark.parametrize("space", ["revin", "data"])
def test_loss_formula_and_decoder_tokens(model, monkeypatch, space):
    x, y = batch()
    assert model.config.loss_space == "revin"
    # Leave the default untouched when checking the legacy formula.
    if space == "data":
        model.config.loss_space = space
    pred, norm_y, means, stdev = manual_prediction(model, x, y)
    if space == "data":
        expected = ((pred * stdev + means - y[:, -2:, :]) ** 2).mean()
    else:
        expected = ((pred - norm_y[:, -2:, :]) ** 2).mean()

    construct = model._construct_model_input
    received = []

    def check_decoder(x, y, x_mark, y_mark):
        received.append(y)
        return construct(x, y, x_mark, y_mark)

    monkeypatch.setattr(model, "_construct_model_input", check_decoder)
    actual = model.loss(x, y)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(received) == 1
    torch.testing.assert_close(received[0], norm_y, rtol=0, atol=0)


def test_constant_context_loss_inflation(model):
    x = torch.zeros(2, 8, 2)
    y = torch.ones(2, 4, 2)
    revin_loss = model.loss(x, y)
    model.config.loss_space = "data"
    data_loss = model.loss(x, y)
    assert data_loss > 0
    assert revin_loss > 1e3 * data_loss


@pytest.mark.parametrize("config_cls", [
    ModelConfig, DLinearModelConfig, PatchTSTModelConfig,
    TiRexModelConfig, PyraFormerModelConfig,
])
def test_invalid_loss_space(config_cls):
    with pytest.raises(ValueError, match="loss_space"):
        config_cls(loss_space="invalid")


def test_data_loss_masks_nan_targets(model):
    model.config.loss_space = "data"
    x, y = batch()
    mask = torch.ones_like(y)
    mask[:, -1, 0] = 0
    y[mask == 0] = float("nan")
    pred, _, means, stdev = manual_prediction(model, x, y)
    observed = mask[:, -2:, :] > 0
    expected = ((pred * stdev + means)[observed] - y[:, -2:, :][observed]).square().mean()
    actual = model.loss(x, y, y_mask=mask)
    assert torch.isfinite(actual)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_loss_space_has_no_effect_without_revin(model):
    model.use_revin = False
    x, y = batch()
    expected = (model.forward(x) - y[:, -2:, :]).square().mean()
    for space in ("revin", "data"):
        model.config.loss_space = space
        torch.testing.assert_close(model.loss(x, y), expected, rtol=0, atol=0)
