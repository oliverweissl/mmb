"""Sentence-level text distance criterion for SMOO."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from mmb.core import Criterion


class TextEmbeddingDistance(Criterion):
    """Cosine distance of manipulated text vs anchor, in SUT embedding space."""

    _name: str = "TextDist"

    def __init__(self, inverse: bool = False) -> None:
        super().__init__(inverse=inverse, allow_batched=True)

    def evaluate(
        self,
        *,
        text_distances: NDArray[np.floating],
        batch_dim: int | None = None,
        **_: Any,
    ) -> list[float]:
        """Return the provided per-individual distances as a list of floats."""
        arr = np.atleast_1d(np.asarray(text_distances, dtype=np.float64))
        return arr.tolist()
