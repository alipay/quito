"""Adapt a model's training loss to DistributedDataParallel.forward."""

from torch import nn


class LossWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        return self.model.train_step(batch)
