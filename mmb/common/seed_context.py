"""Pure helpers shared by the evolutionary and PDQ pipelines."""

from __future__ import annotations

import logging
from typing import Any, Iterable, Sequence

from mmb.config import SeedTriple
from mmb.manipulator.vlm_manipulator import VLMManipulator

logger = logging.getLogger(__name__)


def seed_target_class(seed: SeedTriple) -> str:
    """Resolve the seed's concrete (L0) target class name."""
    meta = seed.metadata or {}
    concrete = meta.get("target_class_concrete")
    if concrete:
        return str(concrete)
    return seed.class_b


def collect_target_classes(seeds: Iterable[SeedTriple]) -> tuple[str, ...]:
    """Return the deduplicated, sorted L0 target classes for ``seeds``."""
    return tuple(sorted({seed_target_class(s) for s in seeds}))


def build_context_meta(manipulator: VLMManipulator) -> dict[str, Any]:
    """Snapshot the manipulator's prepared context for offline reconstruction."""
    img_ctx = manipulator.image_context
    txt_ctx = manipulator.text_context

    text_meta = {
        "text_original_tokens": list(txt_ctx.original_tokens.tokens),
        "text_pos_tags": list(txt_ctx.original_tokens.pos_tags),
        "text_op_order": list(txt_ctx.op_order),
        "text_op_gene_dims": list(txt_ctx.op_gene_dims),
        "text_gene_bounds": txt_ctx.gene_bounds.tolist(),
    }

    if hasattr(img_ctx, "basis_name"):
        return {
            "image_backend": "vqgan_latent",
            "image_basis": img_ctx.basis_name,
            "image_d": int(img_ctx.genotype_dim),
            "image_z0_norm": float(img_ctx.z0_norm),
            "image_latent_meta": dict(img_ctx.meta),
            "image_target_class": img_ctx.target_class,
            "image_candidate_strategy": img_ctx.candidate_strategy,
            **text_meta,
        }

    return {
        "image_backend": type(img_ctx).__name__,
        "image_d": int(img_ctx.genotype_dim),
        "image_target_class": getattr(img_ctx, "target_class", None),
        "image_candidate_strategy": getattr(img_ctx, "candidate_strategy", None),
        **text_meta,
    }


def apply_seed_filter(
    seeds: Sequence[SeedTriple],
    filter_indices: tuple[int, ...],
) -> list[tuple[int, SeedTriple]]:
    """Keep only the requested indices from a generated seed pool."""
    if not filter_indices:
        return list(enumerate(seeds))
    filter_set = set(filter_indices)
    out_of_range = {i for i in filter_set if i < 0 or i >= len(seeds)}
    if out_of_range:
        raise ValueError(
            f"seeds.filter_indices references out-of-range indices "
            f"{sorted(out_of_range)} for a pool of size {len(seeds)}. "
            "Either adjust filter_indices or regenerate the seed pool "
            "with the same n_per_class / max_logprob_gap / n_categories."
        )
    kept = [(i, s) for i, s in enumerate(seeds) if i in filter_set]
    logger.info(
        "Seed filter active: %d of %d seeds retained",
        len(kept), len(seeds),
    )
    logger.debug("Retained seed indices: %s", sorted(filter_set))
    return kept
