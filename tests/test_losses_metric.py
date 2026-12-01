import math

import torch

from rocov2clip.losses import clip_loss
from rocov2clip.metrics import recall_at_k


def test_loss_uniform_is_ln_b() -> None:
    batch_size = 16
    z = torch.nn.functional.normalize(torch.ones(batch_size, 8), dim=-1)
    scale = torch.tensor(10.0)
    loss = clip_loss(z, z, scale)
    assert abs(loss.item() - math.log(batch_size)) < 1e-4


def test_loss_perfect_alignment_is_small() -> None:
    z = torch.eye(16)
    scale = torch.tensor(100.0)
    loss = clip_loss(z, z, scale)
    assert loss.item() < 1e-3


def test_recall_perfect_and_worst() -> None:
    perfect = recall_at_k(torch.eye(50), ks=(1, 5, 10))
    assert perfect["R@1"] == 100.0
    assert perfect["medR"] == 1.0

    worst = recall_at_k(-torch.eye(50), ks=(1,))
    assert worst["R@1"] == 0.0
