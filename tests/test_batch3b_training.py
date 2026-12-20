from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from quito.config.auto import AutoConfig
from quito.config.model import ModelConfig
from quito.config.training import TrainerConfig
from quito.models.base import BaseModel
from quito.trainers.trainers import NaiveTrainer
from quito.utils.distributed import DistributedGroupManager, select_device


class LinearModel(BaseModel):
    def __init__(self):
        super().__init__(ModelConfig(seq_len=1, forecast_horizon=1), local_rank=-1)
        self.linear = nn.Linear(1, 1)

    def forward(self, x, **kwargs):
        return self.linear(x)

    def loss(self, x, y, **kwargs):
        return self.loss_fn(self(x), y)

    def predict(self, x, **kwargs):
        return self(x)


def make_trainer(tmp_path, model=None, size=8, **kwargs):
    config = dict(
        num_epochs=2, batch_size=4, num_workers=0, pin_memory=False,
        drop_last=False, shuffle=False, optimizer='sgd', learning_rate=0.01,
        weight_decay=0, max_grad_norm=0, scheduler='constant',
        scheduler_kwargs={'factor': 1.0}, enable_checkpoints=False,
        enable_early_stopping=False, eval_epochs=None, eval_steps=None,
        logging_epochs=None, logging_steps=0, output_dir=str(tmp_path),
    )
    config.update(kwargs)
    data = [{'x': torch.tensor([i / 8.]), 'y': torch.tensor([i / 4.])} for i in range(size)]
    return NaiveTrainer(model or LinearModel(), train_dataset=data,
                        config=TrainerConfig(loss_kwargs={}, **config), use_gpu=False)


def test_weights_checkpoint_does_not_resume(tmp_path):
    source = make_trainer(tmp_path)
    source.epoch = 19
    path = source._save_checkpoint(tmp_path, None, 'weights')
    model = LinearModel()
    model.load(str(path))
    trainer = make_trainer(tmp_path, model=model, checkpoint_path=str(path))
    assert trainer.epoch == 0
    trainer.train()
    assert trainer.epoch == 1
    assert trainer.global_step == 4


def test_resume_restores_training_state_and_weights(tmp_path):
    source = make_trainer(tmp_path, optimizer='adam')
    source._train_epoch()
    source.scheduler.step()
    source.epoch = 19
    source.best_metric = 0.125
    source.patience_counter = 3
    path = source._save_checkpoint(tmp_path, None, 'resume')
    model = LinearModel()
    model.loaded = True  # A model weights checkpoint may already have been loaded.
    trainer = make_trainer(tmp_path, model=model, optimizer='adam', resume_from_checkpoint=str(path))
    assert trainer.checkpoint_path == str(path)
    assert trainer.epoch == 20
    assert trainer.global_step == source.global_step + 1
    assert trainer.best_metric == 0.125
    assert trainer.patience_counter == 3
    assert trainer.scheduler.state_dict() == source.scheduler.state_dict()
    for actual, expected in zip(trainer.model.parameters(), source.model.parameters()):
        torch.testing.assert_close(actual, expected)
    for key, expected in source.optimizer.state_dict()['state'].items():
        for name, value in expected.items():
            torch.testing.assert_close(trainer.optimizer.state_dict()['state'][key][name], value)
    old = torch.load(path, weights_only=True)
    del old['best_metric'], old['patience_counter']
    fresh = make_trainer(tmp_path, optimizer='adam')
    fresh._load_checkpoint(old)
    assert fresh.best_metric == float('inf')
    assert fresh.patience_counter == 0


def test_auto_config_keeps_model_checkpoint_separate(monkeypatch):
    config = OmegaConf.create({'training': {'trainer_name': 'NaiveTrainer', 'loss_kwargs': {},
                                            'resume_from_checkpoint': 'resume.ckpt'},
                               'resume': {'checkpoint_path': 'weights.ckpt'}})
    monkeypatch.setattr(AutoConfig, '_get_data_config', lambda config: None)
    monkeypatch.setattr(AutoConfig, '_get_model_config', lambda config: SimpleNamespace(checkpoint_path='model.ckpt'))
    _, _, training = AutoConfig.from_config(config)
    assert training.resume_from_checkpoint == 'resume.ckpt'
    assert training.checkpoint_path == 'weights.ckpt'
    del config.training.resume_from_checkpoint
    assert AutoConfig.from_config(config)[2].resume_from_checkpoint is None


@pytest.mark.parametrize('size', [8, 12])
def test_accumulation_matches_large_batch_including_partial_group(tmp_path, size):
    torch.manual_seed(17)
    accumulated = make_trainer(tmp_path, size=size, gradient_accumulation_steps=2)
    large_batch = make_trainer(tmp_path, size=size, batch_size=8)
    large_batch.model.load_state_dict(accumulated.model.state_dict())
    logged = []
    accumulated.on_batch_end = logged.append
    loss = accumulated._train_epoch()
    large_batch._train_epoch()
    assert accumulated.global_step == (size + 7) // 8
    assert loss == pytest.approx(np.mean(logged))
    for actual, expected in zip(accumulated.model.parameters(), large_batch.model.parameters()):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('use_gpu,available,rank,expected', [
    (True, True, 2, 'cuda:2'), (True, False, 0, 'cpu'),
    (False, True, 0, 'cpu'), (True, True, -1, 'cpu'),
])
def test_device_selection(monkeypatch, use_gpu, available, rank, expected):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: available)
    assert select_device(use_gpu, rank) == expected


def test_trainer_cpu_fallback_with_valid_ranks(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    trainer = NaiveTrainer(LinearModel(), local_rank=0, global_rank=0, world_size=1,
                           config=TrainerConfig(loss_kwargs={}, output_dir=str(tmp_path)))
    assert trainer.device == 'cpu'
    trainer.writer.close()


def test_cpu_process_group_uses_gloo(monkeypatch):
    import quito.utils.distributed as distributed

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda rank: pytest.fail('CUDA selected on CPU'))
    monkeypatch.setenv('MASTER_ADDR', 'localhost')
    calls = []
    monkeypatch.setattr(distributed.dist, 'init_process_group', lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(distributed.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(distributed.dist, 'destroy_process_group', lambda: None)
    with DistributedGroupManager('nccl', 0, 0, 2, use_gpu=False) as group:
        assert group.use_distributed
    assert calls == [{'backend': 'gloo', 'rank': 0, 'world_size': 2}]


def test_programmatic_finetune_does_not_parse_argv(monkeypatch, tmp_path):
    from quito.scripts import finetune

    config = OmegaConf.create({})
    training = TrainerConfig(loss_kwargs={})
    monkeypatch.setattr(finetune, 'parse_args', lambda: pytest.fail('argv was parsed'))
    monkeypatch.setattr(finetune, 'setup', lambda **kwargs: (-1, -1, -1, config, tmp_path))
    monkeypatch.setattr(finetune.AutoConfig, 'from_config', lambda *args, **kwargs: (None, None, training))
    monkeypatch.setattr(finetune, 'check_benchmark_protocol', lambda data: None)
    monkeypatch.setattr(finetune, 'load_datasets', lambda **kwargs: [1])
    monkeypatch.setattr(finetune.AutoModel, 'from_config', lambda **kwargs: nn.Linear(1, 1))
    calls = []
    monkeypatch.setattr(finetune.AutoTrainer, 'from_config',
                        lambda **kwargs: SimpleNamespace(train=lambda: calls.append(kwargs)))
    finetune.main(config=config, seed=27)
    assert training.seed == 27
    assert len(calls) == 1
    assert next(calls[0]['model'].parameters()).device.type == 'cpu'
