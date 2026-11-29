"""Combinatorial pair expansion for the Exp-100 roster pipeline."""

from __future__ import annotations

import logging
from typing import Sequence

from mmb.common.abstraction import resolve_label
from mmb.common.roster_seed_generator import SeedImage
from mmb.config import AbstractionConfig, SeedTriple
from mmb.data.taxonomy import common_ancestor_level

logger = logging.getLogger(__name__)


def combinatorial_pairs(
    seed_images: Sequence[SeedImage],
    class_list: Sequence[str],
    abstraction: AbstractionConfig,
) -> list[SeedTriple]:
    """Expand a roster anchor pool into ordered + abstracted SeedTriples."""
    class_list = tuple(class_list)
    if not class_list:
        raise ValueError("class_list must be non-empty.")

    by_class: dict[str, list[SeedImage]] = {c: [] for c in class_list}
    for s in seed_images:
        if s.class_concrete not in by_class:
            raise ValueError(
                f"SeedImage for class {s.class_concrete!r} has no slot in "
                f"class_list={list(class_list)!r}."
            )
        by_class[s.class_concrete].append(s)

    out: list[SeedTriple] = []
    n_pairs_total = 0
    n_pairs_filtered_disjoint = 0
    n_cells_total = 0
    n_cells_filtered = 0

    for i, anchor_cls in enumerate(class_list):
        for j, target_cls in enumerate(class_list):
            if i == j:
                continue
            if abstraction.directions == "forward" and not (i < j):
                continue
            if abstraction.directions == "reverse" and not (i > j):
                continue

            n_pairs_total += 1
            cancestor = common_ancestor_level(anchor_cls, target_cls)

            pair_cell_count = 0
            for la in abstraction.levels_anchor:
                for lt in abstraction.levels_target:
                    n_cells_total += 1
                    if abstraction.apply_disjointness:
                        if cancestor is not None and max(la, lt) >= cancestor:
                            n_cells_filtered += 1
                            continue

                    anchor_label = resolve_label(anchor_cls, la)
                    target_label = resolve_label(target_cls, lt)

                    pair_cell_count += 1
                    for seed in by_class.get(anchor_cls, []):
                        meta = {
                            "level_anchor": la,
                            "level_target": lt,
                            "anchor_class_concrete": anchor_cls,
                            "target_class_concrete": target_cls,
                            "anchor_label_in_prompt": anchor_label,
                            "target_label_in_prompt": target_label,
                            "common_ancestor_level": cancestor,
                            "seed_idx_in_class": seed.seed_idx_in_class,
                            "anchor_position": i,
                            "target_position": j,
                        }
                        out.append(SeedTriple(
                            image=seed.image,
                            class_a=anchor_label,
                            class_b=target_label,
                            metadata=meta,
                        ))

            if pair_cell_count == 0:
                n_pairs_filtered_disjoint += 1

    logger.info(
        "Combinatorial expansion: %d ordered pairs (%d fully filtered), "
        "%d cells total (%d filtered by disjointness), %d SeedTriples emitted.",
        n_pairs_total, n_pairs_filtered_disjoint,
        n_cells_total, n_cells_filtered, len(out),
    )
    return out


__all__ = ["combinatorial_pairs"]
