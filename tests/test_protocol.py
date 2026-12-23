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


@pytest.mark.parametrize('file_name', ['panel_v2_hour.parquet', 'panel_v2_min.parquet'])
def test_v2_protocol(file_name):
    from types import SimpleNamespace
    data = SimpleNamespace(
        allow_nonstandard_protocol=False,
        ds_config_dict={'panel': SimpleNamespace(file_name=file_name)},
        global_test_point='2023-08-20 00:00:00',
        global_valid_point='2023-07-28 00:00:00',
        seq_len=96, forecast_horizon=48, features='M',
    )
    check_benchmark_protocol(data)
    for field in ['global_test_point', 'global_valid_point']:
        original = getattr(data, field)
        setattr(data, field, '2023-01-01 00:00:00')
        with pytest.raises(ValueError, match=field):
            check_benchmark_protocol(data)
        setattr(data, field, original)
    data.ds_config_dict['v1'] = SimpleNamespace(file_name='open_hour_data.parquet')
    with pytest.raises(ValueError, match='mix'):
        check_benchmark_protocol(data)
    del data.ds_config_dict['panel']
    data.global_test_point = '2023-07-28 00:00:00'
    with pytest.raises(ValueError, match='global_valid_point'):
        check_benchmark_protocol(data)
    data.allow_nonstandard_protocol = True
    check_benchmark_protocol(data)
