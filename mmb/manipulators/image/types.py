"""Image data types kept after the 2026-11-28 trim"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CodeGrid:
    """A VQGAN-encoded image"""

    indices: NDArray[np.int64]  # (H, W), read-only after construction

    def __post_init__(self) -> None:
        if self.indices.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {self.indices.shape}")
        owned = self.indices.copy()
        owned.flags.writeable = False
        object.__setattr__(self, "indices", owned)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.indices.shape[0], self.indices.shape[1])

    @property
    def n_tokens(self) -> int:
        return int(self.indices.size)

    @property
    def fingerprint(self) -> str:
        """Stable 16-char hex digest of the grid content."""
        return hashlib.sha256(self.indices.tobytes()).hexdigest()[:16]

    def replace(
        self,
        rows: NDArray[np.intp],
        cols: NDArray[np.intp],
        codes: NDArray[np.int64],
    ) -> CodeGrid:
        """Return a new grid with specified positions overwritten."""
        out = self.indices.copy()
        out.flags.writeable = True
        out[rows, cols] = codes
        return CodeGrid(out)
