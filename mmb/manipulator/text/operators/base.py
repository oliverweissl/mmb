"""Base protocol and shared helpers for text-mutation operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..types import TokenSequence


@dataclass(frozen=True)
class OperatorContext:
    """Per-operator prepared state."""

    positions: NDArray[np.intp]

    @property
    def n_positions(self) -> int:
        return int(len(self.positions))


@runtime_checkable
class TextOperator(Protocol):
    """Stateless mutation operator for a stacked text-manipulation pipeline."""

    name: str
    """Canonical operator name; used for dispatch and config lookup."""

    def prepare(
        self,
        tokens: TokenSequence,
        exclude_words: frozenset[str] | None = None,
    ) -> OperatorContext:
        ...

    def gene_dim(self, ctx: OperatorContext) -> int:
        ...

    def gene_bounds(self, ctx: OperatorContext) -> NDArray[np.int64]:
        ...

    def apply(
        self,
        ctx: OperatorContext,
        genes: NDArray[np.int64],
        current: TokenSequence,
    ) -> TokenSequence:
        ...


def severity_to_k_max(
    severity: float,
    hard_cap: int = 1024,
    override: int | None = None,
) -> int:
    """Map severity ``S ∈ [0, 1]`` to per-position bucket count ``K_max``."""
    if not 0.0 <= severity <= 1.0:
        raise ValueError(f"severity must be in [0, 1], got {severity}")
    if override is not None:
        if override < 0:
            raise ValueError(f"k_max override must be ≥ 0, got {override}")
        return min(int(override), hard_cap)
    if severity == 0.0:
        return 0
    return min(1 + int(4 * severity), hard_cap)
