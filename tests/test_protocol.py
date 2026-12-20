from pathlib import Path

import pytest
from omegaconf import OmegaConf

from quito.config import AutoConfig
from quito.config.data import DataConfig, create_data_config
from quito.protocol import check_benchmark_protocol


CONFIGS = sorted(Path('configs/finetune').glob('*/*.yaml')) + sorted(Path('configs/evaluate').glob('*/*.yaml'))


@pytest.mark.parametrize('path', CONFIGS, ids=str)
def test_entrypoint_protocol(path, monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    # Always check the script's data path, even if optional model loading fails.
    config = OmegaConf.load(path)
    data = AutoConfig._get_data_config(config)
    check_benchmark_protocol(data)
    try:
        loaded, _, _ = AutoConfig.from_config(str(path))
    except Exception as exc:
        print(f'Skipping non-data config load for {path}: {exc}')
        pytest.skip(f'Non-data config load: {exc}')
    check_benchmark_protocol(loaded)


@pytest.mark.parametrize('factory', [AutoConfig._get_data_config, create_data_config])
@pytest.mark.parametrize('field,value', [
    ('global_test_point', '2023-09-01 00:00:00'), ('seq_len', 512),
    ('forecast_horizon', 96), ('features', 'MS'),
])
def test_panel_protocol_and_opt_out(factory, field, value):
    config = OmegaConf.load('configs/evaluate/patchtst/config.yaml')
    setattr(config.data.common, field, value)
    data = factory(config)
    assert getattr(data, field) == value
    with pytest.raises(ValueError, match=field):
        check_benchmark_protocol(data)
    config.data.common.allow_nonstandard_protocol = True
    check_benchmark_protocol(factory(config))
    config.data.common.allow_nonstandard_protocol = False
    for ds in config.data.datasets.values():
        ds.file_name = 'custom.parquet'
    check_benchmark_protocol(factory(config))


def test_default_cutoff_and_panel_basename():
    assert DataConfig(data_dir='.', dataset_configs={}).global_test_point == '2023-07-28 00:00:00'
    config = OmegaConf.load('configs/evaluate/patchtst/config.yaml')
    config.data.datasets.TEST_DATA_MIN.file_name = '/nested/open_min_data.parquet'
    config.data.common.seq_len = 512
    with pytest.raises(ValueError, match='seq_len'):
        check_benchmark_protocol(AutoConfig._get_data_config(config))
