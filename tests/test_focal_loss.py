import math

import pytest
import torch

from training_loss import focal_bce


def test_focal_bce_weights_each_anchor_class_without_reducing():
    logits = torch.zeros((1, 1, 3), requires_grad=True)
    targets = torch.tensor([[[1.0, 0.0, 0.5]]])
    loss = focal_bce(logits, targets, gamma=2.0, alpha=0.25)
    assert loss.shape == logits.shape
    assert loss.flatten().tolist() == pytest.approx(
        [math.log(2) / 16, 3 * math.log(2) / 16, math.log(2) / 8]
    )
    loss.sum().backward()
    assert torch.isfinite(logits.grad).all()
