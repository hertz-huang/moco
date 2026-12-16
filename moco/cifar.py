"""Optional CIFAR settings shared by pretraining and linear evaluation."""

import random

import torch
from torch import nn
from torchvision import transforms


def use_cifar_stem(model):
    model.conv1 = nn.Conv2d(3, model.conv1.out_channels, 3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()


def normalize():
    # Both CIFAR datasets used this normalization in the paired runs.
    return transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010]
    )


def seed_worker(seed):
    # Spawned DDP workers do not inherit the parent's RNG state.
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
