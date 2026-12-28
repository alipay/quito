import pytest
import torch

from quito.config.evaluation import MetricType
from quito.metrics import cal_score


@pytest.mark.parametrize("metric", [MetricType.MAE, MetricType.MSE, MetricType.RMSE])
def test_masked_half_precision_reduction(metric: MetricType) -> None:
    actual = torch.zeros((2, 512, 64), dtype=torch.float16)
    score = cal_score(metric, actual + 1, actual, y_mask=torch.ones_like(actual))
    assert score == pytest.approx(1.0)


@pytest.mark.parametrize("metric", [MetricType.MAPE, MetricType.RMSE, MetricType.MASE])
def test_bfloat16_matches_float32(metric: MetricType) -> None:
    actual = torch.tensor([[[2.0], [4.0], [8.0]]], dtype=torch.bfloat16)
    prediction = actual + 1
    expected = cal_score(metric, prediction.float(), actual.float(), x_train=actual.float())
    assert cal_score(metric, prediction, actual, x_train=actual) == pytest.approx(expected)


def test_half_precision_square_before_reduction() -> None:
    actual = torch.zeros((1, 2, 1), dtype=torch.float16)
    assert cal_score(MetricType.RMSE, actual + 300, actual) == pytest.approx(300.0)
