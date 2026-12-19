import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from quito.config.model import ModelConfig
from quito.config.training import TrainerConfig
from quito.models.base import BaseModel
from quito.trainers.ddp import LossWrapper
from quito.trainers.trainers import NaiveTrainer


class TinyModel(BaseModel):
    def __init__(self):
        super().__init__(ModelConfig(seq_len=1, forecast_horizon=1), local_rank=-1)
        self.linear = nn.Linear(3, 1)

    def forward(self, x, **kwargs):
        return self.linear(x)

    def loss(self, x, y, **kwargs):
        return self.loss_fn(self(x), y)

    def predict(self, x, **kwargs):
        return self(x)


def _check_sync(rank, port, output_dir, find_unused_parameters):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        for bypass_ddp in (False, True):
            torch.manual_seed(10)
            original = TinyModel()
            model = DDP(LossWrapper(original), find_unused_parameters=find_unused_parameters)
            trainer = NaiveTrainer(
                model, use_gpu=False,
                config=TrainerConfig(loss_kwargs={}, optimizer='sgd', learning_rate=0.1, weight_decay=0),
            )
            assert trainer.actual_model is original
            torch.manual_seed(100 + rank)
            batch = {'x': torch.randn(8, 3), 'y': torch.randn(8, 1)}
            trainer.optimizer.zero_grad()
            loss = (trainer.actual_model.train_step(batch) if bypass_ddp
                    else trainer._training_step(batch))
            loss.backward()
            trainer.optimizer.step()

            params = torch.cat([p.detach().flatten() for p in model.parameters()])
            gathered = [torch.empty_like(params) for _ in range(2)]
            dist.all_gather(gathered, params)
            if bypass_ddp:
                # Negative control: the old training path must diverge.
                assert not torch.allclose(gathered[0], gathered[1])
            else:
                assert torch.equal(gathered[0], gathered[1])

                # Exercise the trainer's real save/load path and legacy key format.
                path = trainer._save_checkpoint(output_dir, None, f'rank{rank}')
                checkpoint = torch.load(path, weights_only=True)
                assert set(checkpoint['model_state_dict']) == {'linear.weight', 'linear.bias'}
                plain = TinyModel()
                plain.load(checkpoint)
                with torch.no_grad():
                    for parameter in original.parameters():
                        parameter.zero_()
                trainer._load_checkpoint(checkpoint)
                for actual, expected in zip(original.parameters(), plain.parameters()):
                    assert torch.equal(actual, expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('find_unused_parameters', [False, True])
def test_ddp_gradient_sync(tmp_path, find_unused_parameters):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    mp.spawn(_check_sync, args=(port, str(tmp_path), find_unused_parameters), nprocs=2, join=True)


def test_single_process_training_and_evaluation():
    model = TinyModel()
    trainer = NaiveTrainer(model, use_gpu=False, config=TrainerConfig(loss_kwargs={}))
    assert trainer.actual_model is model
    batch = {'x': torch.randn(8, 1, 3), 'y': torch.randn(8, 1, 1)}
    torch.testing.assert_close(trainer._training_step(batch), model.train_step(batch))
    scores, predictions = trainer._evaluation_step(batch)
    assert scores
    torch.testing.assert_close(predictions, model.predict(batch['x']))
