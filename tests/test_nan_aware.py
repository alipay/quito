from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from quito.config.data import DatasetConfig, Features, Freq
from quito.config.evaluation import MetricType
from quito.config.training import ModeType
from quito.datasets import TimeSeriesDataset
from quito.metrics import MAE, MSE, MAPE, SMAPE, MASE, MASE_LEAK, SMASE, WAPE, cal_score
from quito.models.base import masked_loss
from quito.scripts.evaluate import ModelEvaluator, CheckpointResultsError, aggregate_checkpoint_results
from quito.trainers.trainers import NaiveTrainer


def frame():
    rng = np.random.default_rng(42)
    return pd.concat([
        pd.DataFrame(dict(a=rng.normal(size=300), b=rng.normal(size=300),
                          c=rng.normal(size=300), item_id=i,
                          timestamp=pd.date_range('2024-01-01', periods=300, freq='h')))
        for i in range(2)
    ], ignore_index=True)


def load(df, monkeypatch, tmp_path, **kwargs):
    monkeypatch.setattr(pd, 'read_parquet', lambda _: df.copy())
    config = DatasetConfig(train_ratio=.6, valid_ratio=.2, test_ratio=.2,
                           file_name='synthetic.parquet', is_pretrain=False,
                           freq=Freq.H, ds_cls='TimeSeriesDataset')
    options = dict(data_dir=str(tmp_path), seq_len=12, decoder_label_len=4,
                   forecast_horizon=6, features=Features.M, ds_config=config,
                   mode=ModeType.TRAIN, global_test_point=None)
    options.update(kwargs)
    return TimeSeriesDataset(**options)


@pytest.mark.parametrize('features', [Features.M, Features.S])
def test_nan_free(monkeypatch, tmp_path, features):
    df = frame()
    ds = load(df, monkeypatch, tmp_path, features=features)
    raw = df[['a', 'b', 'c']].values.reshape(2, 300, 3)
    expected = (raw - raw[:, :180].mean(1, keepdims=True)) / (raw[:, :180].std(1, keepdims=True) + 1e-8)
    expected = expected[:, :180]
    if features == Features.S:
        expected = expected.transpose(0, 2, 1).reshape(6, 180, 1)
    np.testing.assert_allclose(ds.data, expected, atol=1e-6)
    sample = ds[0]
    assert sample['x_mask'].eq(1).all() and sample['y_mask'].eq(1).all()
    np.testing.assert_allclose(sample['x'], expected[0, :12], atol=1e-6)
    np.testing.assert_allclose(sample['y'], expected[0, 8:18], atol=1e-6)
    true = torch.tensor(raw[:, 200:210])
    pred = true + .3
    x = torch.tensor(raw[:, :180])
    for metric in [MAE, MSE, MAPE, SMAPE, MASE, MASE_LEAK]:
        assert metric(pred, true, x_train=x, mask=torch.ones_like(true), x_mask=torch.ones_like(x)) == pytest.approx(metric(pred, true, x_train=x), abs=1e-6)
    for loss in [nn.L1Loss(), nn.MSELoss()]:
        assert masked_loss(loss, pred, true, torch.ones_like(true)) == pytest.approx(loss(pred, true).item(), abs=1e-6)
        assert masked_loss(loss, pred, true) == loss(pred, true)


@pytest.mark.parametrize('normalize', [True, False])
def test_nan_fill(monkeypatch, tmp_path, normalize):
    df = frame()
    df.loc[:3, 'a'] = np.nan
    df.loc[30:34, 'a'] = np.nan
    df.loc[:179, 'b'] = np.nan
    ds = load(df, monkeypatch, tmp_path, normalize=normalize)
    observed = ~np.isnan(df[['a', 'b', 'c']].values.reshape(2, 300, 3))
    np.testing.assert_array_equal(ds.obs_mask, observed[:, :180])
    assert ds.mean[0, 0, 0] == pytest.approx(np.nanmean(df.loc[:179, 'a']))
    assert ds.std[0, 0, 0] == pytest.approx(np.nanstd(df.loc[:179, 'a']) + 1e-8)
    assert ds.mean[0, 0, 1] == 0 and ds.std[0, 0, 1] == pytest.approx(1 + 1e-8)
    assert np.isfinite(ds.data).all()
    np.testing.assert_allclose(ds.data[0, :4, 0], 0 if normalize else ds.mean[0, 0, 0])
    np.testing.assert_array_equal(ds.data[0, 30:35, 0], np.repeat(ds.data[0, 29, 0], 5))
    for j in [0, 20, 25]:
        sample = ds[j]
        assert torch.isfinite(sample['x']).all() and torch.isfinite(sample['y']).all()
        np.testing.assert_array_equal(sample['y_mask'], observed[0, j+8:j+18])
    valid = load(df, monkeypatch, tmp_path, normalize=normalize, mode=ModeType.VALID)
    assert np.isfinite(valid.data).all()
    ds.select_user_data(1)
    np.testing.assert_array_equal(ds.obs_mask, observed[1:2, :180])


@pytest.mark.parametrize('loss', [nn.L1Loss(), nn.MSELoss()])
def test_masked_loss_gradients(loss):
    pred = torch.tensor([1., 9., 4.], requires_grad=True)
    true = torch.tensor([2., float('nan'), 6.])
    mask = torch.tensor([1., 0., 1.])
    assert MAE(pred.detach(), true, mask=mask) == 1.5
    result = masked_loss(loss, pred, true, mask)
    result.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad[1] == 0
    with pytest.raises(ValueError):
        masked_loss(nn.SmoothL1Loss(), pred, true, mask)


@pytest.mark.parametrize('metric', [MASE, SMASE])
def test_lag_pairs(metric):
    x = torch.tensor([1., 3., float('nan'), 10.]).reshape(1, 4, 1)
    xm = torch.tensor([1., 1., 0., 1.]).reshape_as(x)
    true = torch.tensor([4., float('nan')]).reshape(1, 2, 1)
    pred = torch.tensor([6., 99.]).reshape_as(true)
    ym = torch.tensor([1., 0.]).reshape_as(true)
    result = metric(pred, true, x_train=x, mask=ym, x_mask=xm)
    if metric is MASE:
        assert result == pytest.approx(1.)
    else:
        assert np.isfinite(result)
    assert np.isnan(metric(pred, true, x_train=x, mask=ym, x_mask=torch.zeros_like(x)))


@pytest.mark.parametrize("fill", [0.0, 1e6, np.nan])
def test_smase_detects_period_without_masked_values(fill: float) -> None:
    # Period four with a small trend: each observed lag-four pair differs by 0.2.
    history = np.tile([1.0, 4.0, 9.0, 2.0], 8) + np.arange(32) * 0.05
    observed = np.arange(32) % 5 != 1
    history[~observed] = fill
    target = np.zeros((1, 2, 1))
    score = SMASE(
        target + 1, target, x_train=history[None, :, None], x_mask=observed[None, :, None]
    )
    assert score == pytest.approx(5.0)


def test_smase_skips_series_without_lag_pairs():
    x = torch.arange(8, dtype=torch.float32).reshape(1, 8, 1).repeat(2, 1, 1)
    xm = torch.ones_like(x)
    xm[0] = 0
    true = torch.ones(2, 3, 1)
    pred = true + 2
    score = SMASE(pred, true, x_train=x, x_mask=xm)
    assert np.isfinite(score)
    assert score == pytest.approx(SMASE(pred[1:], true[1:], x_train=x[1:], x_mask=xm[1:]))


def test_mase_leak_target_lag_pairs():
    x = torch.tensor([10., 30., 50., 70.]).reshape(1, 4, 1)
    true = torch.tensor([1., 3., float('nan'), 10., 14.]).reshape(1, 5, 1)
    pred = torch.tensor([2., 6., 99., 12., 18.]).reshape_as(true)
    ym = torch.tensor([1., 1., 0., 1., 1.]).reshape_as(true)
    # Observed errors average 2.5; target lag differences average (2 + 4) / 2.
    assert MASE_LEAK(pred, true, x_train=x, mask=ym, x_mask=torch.zeros_like(x)) == pytest.approx(2.5 / 3)
    ym[:, 1::2] = 0
    assert np.isnan(MASE_LEAK(pred, true, x_train=x, mask=ym, x_mask=torch.ones_like(x)))


def test_global_valid_split(monkeypatch, tmp_path):
    df = frame()
    options = dict(global_valid_point=str(df.timestamp[180]), global_test_point=str(df.timestamp[240]))
    for mode, size in [(ModeType.TRAIN, 180), (ModeType.VALID, 72), (ModeType.TEST, 72)]:
        ds = load(df, monkeypatch, tmp_path, mode=mode, **options)
        assert (ds.train_size, ds.valid_size, ds.test_size) == (180, 60, 60)
        assert ds.data.shape[1] == size
    options['global_valid_point'] = '2025-01-01'
    with pytest.raises(ValueError, match='global_valid_point'):
        load(df, monkeypatch, tmp_path, **options)
    with pytest.raises(ValueError, match='requires'):
        load(df, monkeypatch, tmp_path, global_valid_point='2024-01-02')


def evaluator():
    obj = ModelEvaluator.__new__(ModelEvaluator)
    obj.batch_size = 1
    obj.training_config = SimpleNamespace(num_workers=0)
    obj.eval_count = 0
    obj.total_time = 0
    class Model:
        def eval_step(self, batch):
            y, mask = batch['y'], batch['y_mask']
            return {SimpleNamespaceKey: MAE(torch.zeros_like(y), y, mask=mask)}, torch.zeros_like(y)
    obj.model = Model()
    return obj


class SimpleNamespaceKey:
    name = 'MAE'


class ItemDataset:
    def __init__(self, empty=False):
        self.empty = empty

    def select_user_data(self, user_id):
        pass

    def __len__(self):
        return 3

    def __getitem__(self, index):
        mask = torch.tensor([[1.], [float(index == 1)]]) if index < 2 and not self.empty else torch.zeros(2, 1)
        return dict(y=torch.full((2, 1), float(index + 1)), y_mask=mask)


def test_evaluation_weighting_and_empty():
    result = evaluator().evaluate_user(7, ItemDataset())
    assert result['metrics']['MAE'] == pytest.approx(5 / 3)
    assert result['n_samples'] == 3 and result['n_observed'] == 3
    result = evaluator().evaluate_user(7, ItemDataset(empty=True))
    assert 'error' in result and result['n_observed'] == 0
    assert result['n_undefined_batches'] == {}
    with pytest.raises(CheckpointResultsError):
        aggregate_checkpoint_results({7: [result]}, 1)


@pytest.mark.parametrize('mase_values', [
    [float('nan'), 4.],
    [float('nan'), float('nan')],
    [2., 4.],
    [float('inf'), 4.],
])
@pytest.mark.parametrize('masked', [True, False])
def test_evaluation_per_metric_weights(monkeypatch, caplog, mase_values, masked):
    obj = evaluator()
    batches = []
    for n_obs in [1, 3]:
        batch = {'y': torch.zeros(n_obs, 1, 1)}
        if masked:
            batch['y_mask'] = torch.ones_like(batch['y'])
        batches.append(batch)
    monkeypatch.setattr('quito.scripts.evaluate.DataLoader', lambda *args, **kwargs: batches)
    values = iter(zip([2., 6.], mase_values))

    class MaseKey:
        name = 'MASE'

    def eval_step(batch):
        mae, mase = next(values)
        return {SimpleNamespaceKey: torch.tensor(mae), MaseKey: mase}, batch['y']

    obj.model.eval_step = eval_step
    result = obj.evaluate_user(7, ItemDataset())
    assert 'error' not in result
    assert result['n_observed'] == 4
    assert result['metrics']['MAE'] == (2. * 1 + 6. * 3) / 4
    undefined = sum(not np.isfinite(v) for v in mase_values)
    assert result['n_undefined_batches'] == ({'MASE': undefined} if undefined else {})
    warnings = [record for record in caplog.records if record.levelname == 'WARNING']
    assert len(warnings) == bool(undefined)
    if undefined:
        assert '7' in warnings[0].message and 'MASE' in warnings[0].message
        assert str(undefined) in warnings[0].message
    if undefined == 2:
        assert np.isnan(result['metrics']['MASE'])
        with pytest.raises(CheckpointResultsError, match='Non-finite metric: MASE'):
            aggregate_checkpoint_results({7: [result]}, 1)
    else:
        expected = 4. if undefined else (mase_values[0] * 1 + mase_values[1] * 3) / 4
        assert result['metrics']['MASE'] == expected
        aggregate_checkpoint_results({7: [result]}, 1)


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_rmse_pools_squared_errors_across_batches(batch_size: int) -> None:
    """The observed errors are 1, 2, 2 regardless of where batches end."""

    class Model(nn.Module):
        def eval_step(self, batch):
            y = batch["y"]
            pred = torch.zeros_like(y)
            mse = MSE(pred, y, mask=batch["y_mask"])
            return {MetricType.MSE: mse, MetricType.RMSE: np.sqrt(mse)}, pred

    runner = evaluator()
    runner.model = Model()
    runner.batch_size = batch_size
    metrics = runner.evaluate_user(7, ItemDataset())["metrics"]
    assert metrics["MSE"] == pytest.approx(3)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(3))

    trainer = NaiveTrainer.__new__(NaiveTrainer)
    trainer.model = Model()
    trainer.eval_dataloader = torch.utils.data.DataLoader(ItemDataset(), batch_size=batch_size)
    trainer.config = SimpleNamespace(sync_score=False, save_eval_results_top_k=0)
    trainer.current_eval_progress_bar = None
    trainer.global_rank = -1
    scores = trainer.evaluate()
    assert scores[MetricType.MSE] == pytest.approx(3)
    assert scores[MetricType.RMSE] == pytest.approx(np.sqrt(3))


def test_rmse_uses_only_defined_batch_weights(monkeypatch):
    runner = evaluator()
    batches = [{"y": torch.zeros(n, 1, 1)} for n in (1, 2, 1)]
    monkeypatch.setattr("quito.scripts.evaluate.DataLoader", lambda *args, **kwargs: batches)
    scores = iter([float("nan"), 2.0, 4.0])

    def eval_step(batch):
        return {MetricType.RMSE: next(scores), MetricType.MAE: 1.0}, batch["y"]

    runner.model.eval_step = eval_step
    result = runner.evaluate_user(7, ItemDataset())
    assert result["n_observed"] == 4
    assert result["n_undefined_batches"] == {"RMSE": 1}
    assert result["metrics"]["RMSE"] == pytest.approx(np.sqrt((2 * 2**2 + 4**2) / 3))
    assert result["metrics"]["MAE"] == 1.0


@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("masked", [False, True])
def test_percentage_metrics_use_only_eligible_points(batch_size, masked):
    class Dataset(ItemDataset):
        def __getitem__(self, index):
            # The first column is history, not part of the two-step forecast.
            targets = [[9., 0., 0.], [9., 1., 0.], [9., 1., 1.]]
            batch = {"y": torch.tensor(targets[index]).reshape(-1, 1)}
            if masked:
                batch["y_mask"] = torch.tensor([1., 1., float(index != 2)]).reshape(-1, 1)
            return batch

    class Model(nn.Module):
        def eval_step(self, batch):
            y = batch["y"][:, -2:]
            # A nonzero forecast for a zero target contributes to SMAPE only.
            pred = ((y[:, :1] != 0) & (y[:, -1:] == 0)).expand_as(y).float()
            mask = batch["y_mask"][:, -2:] if masked else None
            return {
                MetricType.MAPE: MAPE(pred, y, mask),
                MetricType.SMAPE: SMAPE(pred, y, mask),
            }, pred

    runner = evaluator()
    runner.model = Model()
    runner.batch_size = batch_size
    result = runner.evaluate_user(7, Dataset())
    mape = 100 * (1 / 2 if masked else 2 / 3)
    smape = 200 * (2 / 3 if masked else 3 / 4)
    assert result["metrics"]["MAPE"] == pytest.approx(mape)
    assert result["metrics"]["SMAPE"] == pytest.approx(smape)

    trainer = NaiveTrainer.__new__(NaiveTrainer)
    trainer.model = Model()
    trainer.eval_dataloader = torch.utils.data.DataLoader(Dataset(), batch_size=batch_size)
    trainer.config = SimpleNamespace(sync_score=False, save_eval_results_top_k=0)
    trainer.current_eval_progress_bar = None
    trainer.global_rank = -1
    scores = trainer.evaluate()
    assert scores[MetricType.MAPE] == pytest.approx(mape)
    assert scores[MetricType.SMAPE] == pytest.approx(smape)


@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("keep_quantile_dim", [True, False])
def test_wape_pools_zero_volume_batches_and_excludes_history(
    batch_size: int, keep_quantile_dim: bool
) -> None:
    class Dataset(ItemDataset):
        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            target = [[9.0, 0.0, 0.0], [9.0, -2.0, 0.0], [9.0, 0.5, float("nan")]]
            y = torch.tensor(target[index]).reshape(-1, 1)
            return {"y": y, "y_mask": torch.isfinite(y)}

    class Model(nn.Module):
        def eval_step(self, batch: dict) -> tuple[dict, torch.Tensor]:
            y = batch["y"][:, -2:]
            pred = torch.ones_like(y)
            score = cal_score(MetricType.WAPE, pred, y, y_mask=batch["y_mask"][:, -2:])
            return {MetricType.WAPE: score}, pred.unsqueeze(-1) if keep_quantile_dim else pred

    # Absolute error 2 + 4 + 0.5, absolute target volume 0 + 2 + 0.5.
    runner = evaluator()
    runner.model = Model()
    runner.batch_size = batch_size
    result = runner.evaluate_user(7, Dataset())
    assert result["metrics"]["WAPE"] == pytest.approx(260.0)
    assert result["n_undefined_batches"] == {}

    trainer = NaiveTrainer.__new__(NaiveTrainer)
    trainer.model = Model()
    trainer.eval_dataloader = torch.utils.data.DataLoader(Dataset(), batch_size=batch_size)
    trainer.config = SimpleNamespace(sync_score=False, save_eval_results_top_k=0)
    trainer.current_eval_progress_bar = None
    trainer.global_rank = -1
    assert trainer.evaluate()[MetricType.WAPE] == pytest.approx(260.0)


def test_wape_zero_volume_and_low_precision() -> None:
    values = torch.full((2, 512, 64), 2.0, dtype=torch.float16)
    assert cal_score(MetricType("wape"), values + 1, values) == pytest.approx(50.0)
    assert np.isnan(WAPE(values, torch.zeros_like(values)))
    assert np.isnan(WAPE(values, values, mask=torch.zeros_like(values)))


def test_percentage_metrics_pool_separate_counts_across_ranks(monkeypatch):
    import quito.trainers.base as base

    class Model(nn.Module):
        def eval_step(self, batch):
            y = batch["y"]
            pred = torch.ones_like(y)
            return {
                MetricType.MAPE: MAPE(pred, y),
                MetricType.SMAPE: SMAPE(pred, y),
                MetricType.WAPE: WAPE(pred, y),
            }, pred

    trainer = NaiveTrainer.__new__(NaiveTrainer)
    trainer.model = Model()
    trainer.eval_dataloader = [{"y": torch.zeros(1, 2, 1)}]
    trainer.config = SimpleNamespace(sync_score=True, save_eval_results_top_k=0)
    trainer.current_eval_progress_bar = None
    trainer.world_size = 2
    trainer.global_rank = 1
    trainer.device = "cpu"

    def gather_keys(output, keys):
        output[:] = [keys, keys]

    def reduce_totals(totals, op):
        # This rank has no nonzero target but two nonzero forecasts.
        torch.testing.assert_close(totals, totals.new_tensor([0., 400., 200., 0., 2., 0.]))
        # The other rank has two perfect nonzero forecasts.
        totals += totals.new_tensor([0., 0., 0., 2., 2., 2.])

    monkeypatch.setattr(base.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(base.dist, "all_gather_object", gather_keys)
    monkeypatch.setattr(base.dist, "all_reduce", reduce_totals)
    scores = trainer.evaluate()
    assert scores[MetricType.MAPE] == pytest.approx(0.)
    assert scores[MetricType.SMAPE] == pytest.approx(100.)
    assert scores[MetricType.WAPE] == pytest.approx(100.)
