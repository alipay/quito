"""Regression tests for seasonality detection without an in-band peak."""

import numpy as np
import pytest

from quito.utils.metrics import detect_seasonality_fft


@pytest.mark.parametrize("level", [0.0, 0.1, -3.5])
@pytest.mark.parametrize("length", [13, 24])
def test_constant_series_has_no_seasonality(level: float, length: int) -> None:
    """A flat series has no seasonal period even after mean subtraction."""
    assert detect_seasonality_fft(np.full(length, level)) == 1


def test_zero_threshold_still_requires_in_band_energy() -> None:
    """A signal with only period two cannot supply a peak at periods three to eight."""
    signal = np.tile([1.0, -1.0], 8)
    assert detect_seasonality_fft(signal, min_period=3, max_period=8, peak_threshold=0) == 1


@pytest.mark.parametrize(
    "length, period, minimum, maximum",
    [(33, 3, 3, 8), (98, 49, 2, 49), (77, 7, 7, 7)],
)
def test_inclusive_period_boundaries(length: int, period: int, minimum: int, maximum: int) -> None:
    """An exact FFT bin on either period boundary must remain eligible."""
    signal = np.sin(2 * np.pi * np.arange(length) / period)
    assert detect_seasonality_fft(signal, min_period=minimum, max_period=maximum) == period


def test_out_of_band_period_is_not_rounded_into_range() -> None:
    """A 3.25-sample period lies outside a band ending at three."""
    signal = np.sin(2 * np.pi * np.arange(26) / 3.25)
    assert detect_seasonality_fft(signal, min_period=2, max_period=3) == 1


@pytest.mark.parametrize("scale", [1.0, 1e-14])
def test_small_periodic_signal_keeps_its_period(scale: float) -> None:
    """The fallback should not depend on an absolute amplitude cutoff."""
    signal = scale * np.sin(2 * np.pi * np.arange(64) / 8)
    assert detect_seasonality_fft(signal) == 8
