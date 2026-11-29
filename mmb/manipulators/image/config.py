"""Image backend settings (continuous genotype, 2026-11-28)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .latent import LatentImageConfig

BACKENDS = ("vqgan_latent",)


@dataclass(frozen=True)
class ImageConfig:
    """:param backend"""

    backend: str = "vqgan_latent"
    preset: str = "f8-16384"
    resolution: int = 256
    decode_batch_size: int = 1
    latent: LatentImageConfig = field(default_factory=LatentImageConfig)

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"image.backend must be one of {BACKENDS}; got {self.backend!r} "
                             "(the codebook and StyleGAN backends were removed 2026-11-28)")


__all__ = ["BACKENDS", "ImageConfig"]
