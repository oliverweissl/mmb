"""Shared component-init + seed-gen + backend-precompute helpers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

from .slot_items_seed_generator import slot_items_seeds

logger = logging.getLogger(__name__)


@dataclass
class SharedComponents:
    """All process-wide singletons needed by the per-seed loop."""

    sut: "VLMSUT"  # noqa: F821 — forward, resolved at runtime
    image_manip: "ImageBackend"  # noqa: F821
    text_manip: "TextManipulator"  # noqa: F821
    data_source: "ImageNetCache"  # noqa: F821


def init_shared_components(
    exp_cfg: "ExperimentConfig",  # noqa: F821
    data_source: "ImageNetCache",  # noqa: F821
) -> SharedComponents:
    """Load text manipulator, image manipulator and SUT, one after the other (loading is not thread-safe)."""
    from mmb.manipulators.image_backend import ImageBackend
    from mmb.manipulators.image_factory import build_image_backend
    from mmb.manipulators.text import TextManipulator
    from mmb.sut.vlm_sut import VLMSUT

    # SONAR loads first, alone: transformers 5's from_pretrained loading context is not thread-safe
    logger.info(
        "Text manipulator starting (SONAR latent)...  d=%d m_max=%g",
        exp_cfg.text.d, exp_cfg.text.m_max,
    )
    text_manip = TextManipulator.from_config(text_config=exp_cfg.text, device=exp_cfg.device)
    logger.info("Text manipulator loaded")

    # Image backend and SUT load serially too: loading them on two threads crashed runs (segfaults in libcuda and
    # during imports, "CUDA error: invalid resource handle"); the parallel load saved only seconds per run
    logger.info(
        "Image manipulator starting (%s)...  preset=%s basis=%s d=%d m_max=%g",
        exp_cfg.image.backend, exp_cfg.image.preset, exp_cfg.image.latent.basis,
        exp_cfg.image.latent.d, exp_cfg.image.latent.m_max,
    )
    image_manip: ImageBackend = build_image_backend(image_config=exp_cfg.image, device=exp_cfg.device)
    logger.info("Image manipulator loaded")

    logger.info("SUT starting...  %s on %s", exp_cfg.sut.model_id, exp_cfg.device)
    sut: VLMSUT = VLMSUT(exp_cfg)
    logger.info("SUT loaded")

    return SharedComponents(
        sut=sut,
        image_manip=image_manip,
        text_manip=text_manip,
        data_source=data_source,
    )


def prepare_pipeline_seeds(
    components: SharedComponents,
    exp_cfg: "ExperimentConfig",  # noqa: F821
) -> Sequence:
    """Generate seeds per the config's seed mode."""
    return _generate_seeds_for_mode(components, exp_cfg)


def _generate_seeds_for_mode(
    components: SharedComponents,
    exp_cfg: "ExperimentConfig",  # noqa: F821
) -> Sequence:
    """Dispatch to the configured seed-generation mode."""
    if exp_cfg.seeds.mode == "slot_items":
        logger.info("Generating seeds (slot_items)")
        return slot_items_seeds(components.sut, exp_cfg, components.data_source)
    raise ValueError(  # pragma: no cover — guarded by SeedConfig.__post_init__
        f"Unknown seeds.mode={exp_cfg.seeds.mode!r}"
    )


__all__ = [
    "SharedComponents",
    "init_shared_components",
    "prepare_pipeline_seeds",
]
