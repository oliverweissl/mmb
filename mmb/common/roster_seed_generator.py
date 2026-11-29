"""Anchor image record for the combinatorial cell expansion (used by scripts/build_cells.py)."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class SeedImage:
    """One anchor image: the PIL image, its concrete class, and its 0-based index within that class."""

    image: Image.Image
    class_concrete: str
    seed_idx_in_class: int
