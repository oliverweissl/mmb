"""Shared protocol for image-manipulation backends."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from PIL import Image


@runtime_checkable
class ImageManipulationContextLike(Protocol):
    """Subset of context surface that callers depend on."""

    @property
    def genotype_dim(self) -> int: ...

    @property
    def gene_bounds(self) -> NDArray[np.int64]: ...

    @property
    def target_class(self) -> str | None: ...

    @property
    def candidate_strategy(self) -> str: ...

    def zero_genotype(self) -> NDArray[np.int64]: ...

    def random_genotype(self, rng: np.random.Generator) -> NDArray[np.int64]: ...


@runtime_checkable
class ImageBackend(Protocol):
    """Image-manipulation backend surface used by :class:`VLMManipulator` and runners."""

    def prepare(
        self,
        image: Image.Image,
        target_class: str | None = None,
        origin_class: str | None = None,
    ) -> ImageManipulationContextLike:
        """Encode the seed image and build the per-seed search space."""

    def apply(
        self,
        ctx: ImageManipulationContextLike,
        genotype: NDArray[np.int64],
    ) -> Image.Image:
        """Apply one genotype to produce a manipulated image."""

    def apply_batch(
        self,
        ctx: ImageManipulationContextLike,
        genotypes: NDArray[np.int64],
    ) -> list[Image.Image]:
        """Apply N genotypes in one forward (where the backend supports it)."""

    def baseline_image(self, ctx: ImageManipulationContextLike) -> Image.Image:
        """Return the image at the all-zeros genotype."""

    def attach_modal_builder(self, builder: Any) -> None:
        """Late-bind a class-target builder used by :meth:`precompute_targets`."""

    def precompute_targets(self, target_classes: tuple[str, ...]) -> None:
        """Pre-populate any per-class caches needed for the run."""


__all__ = ["ImageBackend", "ImageManipulationContextLike"]
