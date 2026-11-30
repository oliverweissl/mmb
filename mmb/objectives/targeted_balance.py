"""Targeted balance criterion for VLM decision boundaries."""

from __future__ import annotations

from typing import Any

import torch
from mmb.core import Criterion
from torch import Tensor


def kway_margin(logprobs, truth: int) -> Tensor:
    """K-way margin g = lp[truth] - max over the other options (last axis); g < 0 iff another option wins.
    With two options it is lp[truth] - lp[other]."""
    lp = torch.as_tensor(logprobs, dtype=torch.float32)
    other = lp.clone()
    other[..., truth] = -float("inf")
    return lp[..., truth] - other.max(dim=-1).values


class TargetedBalance(Criterion):
    """Distance to the decision boundary: |K-way margin| with truth = target_classes[0]."""

    _name: str = "TgtBal"

    def __init__(self, inverse: bool = False) -> None:
        super().__init__(inverse=inverse, allow_batched=True)

    def evaluate(
        self,
        *,
        logits: Tensor,
        target_classes: tuple[int, int],
        batch_dim: int | None = None,
        **_: Any,
    ) -> list[float]:
        """Compute ``|lp[truth] - max_other lp|`` per sample."""
        if batch_dim is None:
            logits = logits.unsqueeze(0)
        return kway_margin(logits.float(), target_classes[0]).abs().tolist()


class SoftmaxBalance(TargetedBalance):
    """MIMICRY-style confidence balance ``|P(A) - P(B)|`` (ablation baseline)."""

    def evaluate(self, *, logits: Tensor, target_classes: tuple[int, int],
                 batch_dim: int | None = None, **_: Any) -> list[float]:
        if batch_dim is None:
            logits = logits.unsqueeze(0)
        p = logits.float().softmax(dim=-1)
        a, b = target_classes
        return (p[:, a] - p[:, b]).abs().tolist()
