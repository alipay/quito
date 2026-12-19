import pytest
import torch

from quito.models.utils.tsmixer_utils import MixerLayer, TSMixer


@pytest.mark.parametrize('num_blocks', [1, 2, 4])
@pytest.mark.parametrize('output_channels', [None, 7])
def test_mixer_block_count_and_channels(num_blocks, output_channels):
    model = TSMixer(
        sequence_length=8, prediction_length=3, input_channels=5,
        output_channels=output_channels, num_blocks=num_blocks,
        dropout_rate=0, norm_type='layer',
    )
    assert len(model.mixer_layers) == num_blocks
    x = torch.randn(2, 8, 5)
    for index, layer in enumerate(model.mixer_layers):
        assert isinstance(layer, MixerLayer)
        channels_out = (output_channels or 5) if index == num_blocks - 1 else 5
        assert layer.feature_mixing.fc1.in_features == 5
        assert layer.feature_mixing.fc2.out_features == channels_out
        x = layer(x)
        assert x.shape == (2, 8, channels_out)
    assert model(torch.randn(2, 8, 5)).shape == (2, 3, output_channels or 5)


@pytest.mark.parametrize('num_blocks', [0, -1])
def test_mixer_rejects_nonpositive_blocks(num_blocks):
    with pytest.raises(ValueError, match='num_blocks'):
        TSMixer(sequence_length=8, prediction_length=3, input_channels=5, num_blocks=num_blocks)
