"""Targeted balance criterion for VLM decision boundaries."""

from __future__ import annotations

from typing import Any

from mmb.core import Criterion
from torch import Tensor


class TargetedBalance(Criterion):
    """Measures imbalance between two target classes as ``|lp_A - lp_B|``."""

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
        """Compute ``|lp_A - lp_B|`` per sample."""
        if batch_dim is None:
            logits = logits.unsqueeze(0)

        a, b = target_classes
        gap = (logits[:, a] - logits[:, b]).abs()
        return gap.tolist()


class SoftmaxBalance(TargetedBalance):
    """MIMICRY-style confidence balance ``|P(A) - P(B)|`` (ablation baseline)."""

    def evaluate(self, *, logits: Tensor, target_classes: tuple[int, int],
                 batch_dim: int | None = None, **_: Any) -> list[float]:
        if batch_dim is None:
            logits = logits.unsqueeze(0)
        p = logits.float().softmax(dim=-1)
        a, b = target_classes
        return (p[:, a] - p[:, b]).abs().tolist()
