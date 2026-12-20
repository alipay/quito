from types import SimpleNamespace

import numpy as np
import pytest
import torch

from quito.trainers.ddp import DistributedEvalSampler
from quito.trainers.trainers import NaiveTrainer
from test_datasets import _frame, _load


class ToyModel(torch.nn.Module):
    def eval_step(self, batch):
        target = next(iter(batch.values()))
        return {'mae': target.abs().mean()}, torch.zeros_like(target)


@pytest.mark.parametrize('batch_size', [3, 4])
@pytest.mark.parametrize('with_y', [True, False])
def test_validation_sample_mean(batch_size, with_y):
    # Exercise actual dataloader and evaluate paths without optimizer/checkpoints.
    trainer = NaiveTrainer.__new__(NaiveTrainer)
    trainer.model = ToyModel()
    trainer.config = SimpleNamespace(
        eval_batch_size=batch_size, batch_size=batch_size, num_workers=0,
        pin_memory=False, drop_last=True, sync_score=False, save_eval_results_top_k=0,
    )
    trainer.global_rank = -1
    trainer.world_size = 1
    trainer.current_eval_progress_bar = None
    samples = [{'y' if with_y else 'x': torch.tensor([float(i)])} for i in range(10)]
    trainer.eval_dataloader = trainer.get_eval_dataloader(samples)
    assert not trainer.eval_dataloader.drop_last
    assert trainer.evaluate()['mae'] == pytest.approx(4.5)


def test_distributed_eval_sampler():
    partitions = [list(DistributedEvalSampler(range(10), rank=r, num_replicas=3)) for r in range(3)]
    assert partitions == [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]]
    assert sorted(i for part in partitions for i in part) == list(range(10))
    assert len(DistributedEvalSampler(range(1), rank=2, num_replicas=3)) == 0


def test_normalize_false(monkeypatch, tmp_path):
    frame = _frame()
    dataset = _load(frame, monkeypatch, tmp_path, normalize=False)
    raw = frame.sort_values(['item_id', 'timestamp'])[list('abcde')].values.reshape(3, 200, 5)
    np.testing.assert_array_equal(dataset.data, raw[:, :128])
    assert dataset.inverse_transform(dataset.data) is dataset.data


@pytest.mark.parametrize('empty_rank', [False, True])
@pytest.mark.parametrize('sync_config', [False, True])
def test_distributed_validation_reduces_sums_and_counts(monkeypatch, empty_rank, sync_config):
    import quito.trainers.base as base

    trainer = NaiveTrainer.__new__(NaiveTrainer)
    trainer.model = ToyModel()
    trainer.config = SimpleNamespace(
        eval_batch_size=3, batch_size=3, num_workers=0, pin_memory=False,
        drop_last=True, sync_score=sync_config, save_eval_results_top_k=0,
    )
    trainer.world_size = 3
    trainer.global_rank = 2 if empty_rank else 0
    trainer.device = 'cpu'
    trainer.current_eval_progress_bar = None
    monkeypatch.setattr(base.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(base.dist, 'get_rank', lambda: trainer.global_rank)
    monkeypatch.setattr(base.dist, 'get_world_size', lambda: trainer.world_size)
    samples = [{'y': torch.tensor([float(i)])} for i in range(1 if empty_rank else 10)]
    trainer.eval_dataloader = trainer.get_eval_dataloader(samples)
    assert isinstance(trainer.eval_dataloader.sampler, DistributedEvalSampler)

    def gather_keys(output, keys):
        assert keys == ([] if empty_rank else ['mae'])
        output[:] = [['mae'], ['mae'], [] if empty_rank else ['mae']]

    def reduce_totals(totals, op):
        assert op == base.dist.ReduceOp.SUM
        # Local indices are 0, 3, 6, 9, or none for an empty rank.
        torch.testing.assert_close(totals, torch.tensor(
            [0., 0.] if empty_rank else [18., 4.], dtype=torch.float64))
        totals += torch.tensor([0., 1.] if empty_rank else [27., 6.])

    monkeypatch.setattr(base.dist, 'all_gather_object', gather_keys)
    monkeypatch.setattr(base.dist, 'all_reduce', reduce_totals)
    assert trainer.evaluate(sync_score=not sync_config)['mae'] == pytest.approx(0. if empty_rank else 4.5)
