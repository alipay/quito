import numpy as np
import pytest

from quito.utils.data import split_train_val_test
from quito.utils.dataset_quality import evaluate_dataset, evaluate_series


def test_split_is_chronological_by_default():
    data = np.arange(20)
    train, val, test = split_train_val_test(data)
    np.testing.assert_array_equal(train, data[:14])
    np.testing.assert_array_equal(val, data[14:17])
    np.testing.assert_array_equal(test, data[17:])


def test_split_shuffle_is_explicit_and_reproducible():
    data = np.arange(100)
    first = split_train_val_test(data, shuffle=True, random_state=42)
    second = split_train_val_test(data, shuffle=True, random_state=42)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(np.concatenate(first), data)
    np.testing.assert_array_equal(np.sort(np.concatenate(first)), data)


def test_seasonality_aggregates():
    series = [np.sin(np.arange(n) * 2 * np.pi / 12) + np.arange(n) * 0.01
              for n in (60, 120)]
    values = [evaluate_series(s, period=12, compute_hurst=False) for s in series]
    result = evaluate_dataset(series, period=12, compute_hurst=False, verbose=False)
    seasons = [v.season_strength for v in values]
    assert result['weighted_metrics']['season_strength'] == pytest.approx(
        np.average(seasons, weights=[v.eff_length for v in values]))
    assert result['unweighted_metrics']['season_strength'] == pytest.approx(np.mean(seasons))
