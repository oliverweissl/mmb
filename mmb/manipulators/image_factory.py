"""Backend factory"""

from __future__ import annotations

from mmb.manipulators.image.config import ImageConfig
from mmb.manipulators.image.latent import LatentImageManipulator
from mmb.manipulators.image_backend import ImageBackend


def build_image_backend(*, image_config: ImageConfig, device: str, **_: object) -> ImageBackend:
    """Construct the image backend selected by ``image_config.backend``."""
    if image_config.backend == "vqgan_latent":
        return LatentImageManipulator.from_config(device=device, image_config=image_config)
    raise ValueError(f"Unknown image.backend={image_config.backend!r} — expected 'vqgan_latent'.")


__all__ = ["build_image_backend"]
