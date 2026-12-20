"""Adapt a model's training loss to DistributedDataParallel.forward."""

from torch import nn
from torch.utils.data import Sampler


class LossWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        return self.model.train_step(batch)


class DistributedEvalSampler(Sampler):
    """Partition evaluation indices across ranks without padding or dropping."""

    def __init__(self, dataset, rank, num_replicas):
        self.indices = range(rank, len(dataset), num_replicas)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)
