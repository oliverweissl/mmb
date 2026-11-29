"""Shared component-init + seed-gen + backend-precompute helpers."""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

from .slot_items_seed_generator import slot_items_seeds

logger = logging.getLogger(__name__)


@dataclass
class SharedComponents:
    """All process-wide singletons needed by the per-seed loop."""

    sut: "VLMSUT"  # noqa: F821 — forward, resolved at runtime
    image_manip: "ImageBackend"  # noqa: F821
    text_manip: "CompositeTextManipulator"  # noqa: F821
    data_source: "ImageNetCache"  # noqa: F821


def init_shared_components(
    exp_cfg: "ExperimentConfig",  # noqa: F821
    data_source: "ImageNetCache",  # noqa: F821
) -> SharedComponents:
    """Parallel load text manipulator, image manipulator, and SUT."""
    from mmb.manipulator.image_backend import ImageBackend
    from mmb.manipulator.image_factory import build_image_backend
    from mmb.manipulator.text.composite import CompositeTextManipulator
    from mmb.sut import VLMSUT

    pool = ThreadPoolExecutor(max_workers=3)

    logger.info(
        "Composite text manipulator starting (profile=%s)...",
        exp_cfg.text.composite.profile,
    )
    text_fut: Future[CompositeTextManipulator] = pool.submit(
        CompositeTextManipulator.from_config,
        text_config=exp_cfg.text,
        device=exp_cfg.device,
    )

    logger.info(
        "Image manipulator starting (%s)...  preset=%s basis=%s d=%d m_max=%g",
        exp_cfg.image.backend, exp_cfg.image.preset, exp_cfg.image.latent.basis,
        exp_cfg.image.latent.d, exp_cfg.image.latent.m_max,
    )
    image_fut: Future[ImageBackend] = pool.submit(
        build_image_backend, image_config=exp_cfg.image, device=exp_cfg.device,
    )

    sut_device = exp_cfg.device
    logger.info(
        "SUT starting...  %s on %s", exp_cfg.sut.model_id, sut_device,
    )
    sut_fut: Future[VLMSUT] = pool.submit(VLMSUT, exp_cfg)

    sut: VLMSUT = sut_fut.result()
    logger.info("SUT loaded")

    text_manip: CompositeTextManipulator = text_fut.result()
    logger.info("Text manipulator loaded")

    image_manip: ImageBackend = image_fut.result()
    logger.info("Image manipulator loaded")

    pool.shutdown(wait=False)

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
