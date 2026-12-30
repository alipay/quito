import numpy as np
import pandas as pd
import pytest

from quito.config.data import DatasetConfig, Features, Freq
from quito.config.training import ModeType
from quito.datasets import TimeSeriesDataset


def _frame(string_ids=False):
    rng = np.random.default_rng(42)
    items = []
    for item_id in range(3):
        frame = pd.DataFrame(rng.normal(size=(200, 5)), columns=list('abcde'))
        frame['timestamp'] = pd.date_range('2024-01-01', periods=200, freq='h')
        frame['item_id'] = f'item-{item_id}' if string_ids else item_id
        items.append(frame)
    return pd.concat(items, ignore_index=True)


def _load(frame, monkeypatch, tmp_path, mode=ModeType.TRAIN, cutoff='2024-01-07 16:00:00', normalize=True):
    monkeypatch.setattr(pd, 'read_parquet', lambda path: frame.copy())
    config = DatasetConfig(
        train_ratio=0.6, valid_ratio=0.2, test_ratio=0.2,
        file_name='synthetic.parquet', is_pretrain=False, freq=Freq.H,
        ds_cls='TimeSeriesDataset',
    )
    return TimeSeriesDataset(
        data_dir=str(tmp_path), seq_len=12, decoder_label_len=4,
        forecast_horizon=6, features=Features.M, ds_config=config,
        mode=mode, global_test_point=cutoff, normalize=normalize,
    )


@pytest.mark.parametrize('string_ids', [False, True])
@pytest.mark.parametrize('cutoff', ['2024-01-07 16:00:00', None])
def test_aligned_items_preserve_splits_and_bytes(monkeypatch, tmp_path, string_ids, cutoff):
    frame = _frame(string_ids)
    sizes = (128, 32, 40) if cutoff else (120, 40, 40)
    train, valid, test = sizes
    # Preserve the legacy loader's sorting and array layout for byte comparisons.
    sorted_frame = frame.copy().sort_values(['item_id', 'timestamp'])
    raw = sorted_frame[list('abcde')].values.reshape(3, 200, 5)
    mean = np.mean(raw[:, :train, :], axis=1, keepdims=True)
    std = np.std(raw[:, :train, :], axis=1, keepdims=True) + 1e-8
    normalized = (raw - mean) / std
    timestamps = frame['timestamp'].iloc[:200].dt
    time_features = np.stack([
        timestamps.hour / 23.0, timestamps.dayofweek / 6.0,
        timestamps.day / 31.0, timestamps.month / 12.0,
    ], axis=1).astype(np.float32)
    for mode, start, end in [
        (ModeType.TRAIN, 0, train),
        (ModeType.VALID, train - 12, train + valid),
        (ModeType.TEST, train + valid - 12, train + valid + test),
    ]:
        dataset = _load(frame, monkeypatch, tmp_path, mode, cutoff)
        assert (dataset.train_size, dataset.valid_size, dataset.test_size) == sizes
        assert dataset.data.tobytes() == normalized[:, start:end, :].tobytes()
        assert dataset.time_features.tobytes() == time_features[start:end].tobytes()
        assert len(dataset) == 3 * (end - start - 12 - 6 + 1)
        assert dataset[0]['x'].shape == (12, 5)
        assert dataset.id_mask[:, 0, 0].tolist() == frame['item_id'].unique().tolist()


def test_time_features_only_process_the_shared_split(monkeypatch, tmp_path):
    frame = _frame(string_ids=True).sample(frac=1, random_state=9)
    processed = []
    original = TimeSeriesDataset._process_time_features

    def record_times(self, timestamps):
        processed.extend(timestamps)
        return original(self, timestamps)

    monkeypatch.setattr(TimeSeriesDataset, '_process_time_features', record_times)
    dataset = _load(frame, monkeypatch, tmp_path, mode=ModeType.TEST)
    # One shared calendar, including the 12 context hours before the cutoff.
    expected = pd.date_range('2024-01-07 04:00:00', periods=52, freq='h')
    assert processed == expected.tolist()
    assert dataset.time_features.shape == (52, 4)


@pytest.mark.parametrize('string_ids', [False, True])
@pytest.mark.parametrize('problem', ['shifted', 'shorter', 'missing_cutoff'])
def test_rejects_invalid_item_timestamps(monkeypatch, tmp_path, string_ids, problem):
    frame = _frame(string_ids)
    offending_id = 'item-1' if string_ids else 1
    mask = frame['item_id'] == offending_id
    cutoff = '2024-01-07 16:00:00'
    if problem == 'shifted':
        frame.loc[mask, 'timestamp'] += pd.Timedelta(hours=1)
    elif problem == 'shorter':
        frame = frame.drop(frame.index[mask][-1])
    else:
        cutoff = '2025-01-01'
        offending_id = 'item-0' if string_ids else 0
    with pytest.raises(ValueError, match=f'item_id {offending_id!r}'):
        _load(frame, monkeypatch, tmp_path, cutoff=cutoff)
