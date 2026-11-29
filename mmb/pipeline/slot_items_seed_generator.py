"""Explicit sentence-slot seed source (Exp-105)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from mmb.pipeline.config import SLOT_PLACEHOLDER, ExperimentConfig, SeedTriple, SlotItem

logger = logging.getLogger(__name__)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def instantiate(template: str, filler: str) -> str:
    """Substitute *filler* into the carrier template's ``{slot}``."""
    return template.replace(SLOT_PLACEHOLDER, filler)


def item_candidates(item: SlotItem) -> tuple[str, ...]:
    """All instantiated candidate sentences, in ``fillers`` order."""
    return tuple(instantiate(item.template, f) for f in item.fillers)


def item_pair(item: SlotItem) -> tuple[str, str]:
    """The two instantiated sentences named by the item's ``pair`` fillers."""
    a, b = item.pair
    return instantiate(item.template, a), instantiate(item.template, b)


def resolve_item_image(raw: Path | str) -> Path:
    """Resolve an item's image path, failing fast if it does not exist."""
    p = Path(raw).expanduser()
    if p.is_absolute():
        if p.is_file():
            return p
        raise FileNotFoundError(
            f"slot_items image not found: {p}"
        )
    tried: list[Path] = []
    for cand in (REPO_ROOT / p, Path.cwd() / p):
        if cand in tried:
            continue
        if cand.is_file():
            return cand
        tried.append(cand)
    raise FileNotFoundError(
        f"slot_items image {str(raw)!r} not found. Tried: "
        + ", ".join(str(t) for t in tried)
        + ". Paths are resolved relative to the repo root."
    )


def load_item_image(path: Path) -> Image.Image:
    """Load a seed image as RGB."""
    return Image.open(path).convert("RGB")


def build_seed_triples(
    items: Sequence[SlotItem],
    images: Sequence[Image.Image],
    image_paths: Sequence[Path] | None = None,
) -> list[SeedTriple]:
    """Pure transform"""
    if len(items) != len(images):
        raise ValueError(
            f"build_seed_triples: {len(items)} items but {len(images)} images."
        )
    paths = list(image_paths) if image_paths is not None else [
        Path(it.image) for it in items
    ]
    seeds: list[SeedTriple] = []
    for idx, (item, image, path) in enumerate(zip(items, images, paths)):
        candidates = item_candidates(item)
        cand_a, cand_b = item_pair(item)
        meta: dict[str, Any] = {
            "candidates": list(candidates),
            "template": item.template,
            "fillers": list(item.fillers),
            "pair_fillers": list(item.pair),
            "filler_a": item.pair[0],
            "filler_b": item.pair[1],
            "image_path": str(path),
            "item_idx": idx,
        }
        if getattr(item, "meta", None):
            meta.update(dict(item.meta))
        if getattr(item, "prompt", None):
            meta["prompt_template"] = item.prompt
        seeds.append(SeedTriple(
            image=image,
            class_a=cand_a,
            class_b=cand_b,
            metadata=meta,
        ))
    return seeds


def slot_items_seeds(
    sut: Any, exp_cfg: ExperimentConfig, data_source: Any,
) -> list[SeedTriple]:
    """Entry point matching the other seed generators' signature."""
    if exp_cfg.seeds.mode != "slot_items":
        raise ValueError(
            f"slot_items_seeds() requires seeds.mode='slot_items'; "
            f"got {exp_cfg.seeds.mode!r}."
        )
    cfg = exp_cfg.seeds.slot_items
    if cfg is None:  # pragma: no cover — guarded by SeedConfig.__post_init__
        raise ValueError(
            "seeds.mode='slot_items' requires a seeds.slot_items config block."
        )

    items = list(cfg.items)
    paths = [resolve_item_image(it.image) for it in items]
    images = [load_item_image(p) for p in paths]
    seeds = build_seed_triples(items, images, paths)
    logger.info(
        "slot_items: %d seed(s) — %s",
        len(seeds),
        "; ".join(
            f"[{i}] {p.name}: {s.class_a!r} vs {s.class_b!r}"
            for i, (p, s) in enumerate(zip(paths, seeds))
        ),
    )
    return seeds


__all__ = [
    "REPO_ROOT",
    "build_seed_triples",
    "instantiate",
    "item_candidates",
    "item_pair",
    "load_item_image",
    "resolve_item_image",
    "slot_items_seeds",
]
