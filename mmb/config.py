"""Experiment configuration (frozen dataclasses, loaded from YAML by dacite).

Any key omitted in the YAML falls back to the default below. ``ImageConfig`` and ``TextConfig`` live in their
component modules and are re-exported here.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mmb.manipulator.image.config import ImageConfig
from mmb.manipulator.text.config import TextConfig

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_PROMPT_TEMPLATE: str = "What is the main subject in this image?"
DEFAULT_ANSWER_FORMAT: str = " Answer with exactly one of these options: {categories}."


@dataclass(frozen=True)
class SUTConfig:
    """VLM under test (HuggingFace transformers)."""

    model_id: str = "Qwen/Qwen3.5-9B"
    backend: str = "torch"
    max_pixels: int | None = None
    # Canonical scoring (docs/DETERMINISM_2026-11-28.md): one single-path SUT call per input.
    batched_scoring: bool = False


@dataclass(frozen=True)
class AbstractionConfig:
    """Taxonomy levels for the combinatorial cell expansion (used by scripts/build_cells.py).

    Levels: -1 concrete label, 0 fine, 1 mid, 2 super (see :mod:`mmb.data.taxonomy`).
    """

    levels_anchor: tuple[int, ...] = (0, 1, 2)
    levels_target: tuple[int, ...] = (0, 1, 2)
    apply_disjointness: bool = True
    directions: str = "both"

    def __post_init__(self) -> None:
        for lvl in (*self.levels_anchor, *self.levels_target):
            if lvl not in (-1, 0, 1, 2):
                raise ValueError(f"abstraction levels must be in (-1, 0, 1, 2); got {lvl}")
        if self.directions not in ("both", "forward", "reverse"):
            raise ValueError(f"directions must be 'both' | 'forward' | 'reverse'; got {self.directions!r}")


# Placeholder a slot-item template must contain (literal replace, never str.format).
SLOT_PLACEHOLDER: str = "{slot}"


@dataclass(frozen=True)
class SlotItem:
    """One seed: image, carrier template with ``{slot}``, candidate fillers and the search pair.

    Every filler instantiates the template into a full candidate sentence; those sentences are the
    scored contrast set. *pair* names the two fillers of the search contrast.
    """

    image: Path
    template: str
    fillers: tuple[str, ...]
    pair: tuple[str, ...]
    prompt: str | None = None  # per-item question (overrides config.prompt_template)
    meta: dict | None = None   # merged into SeedTriple.metadata (cell keys, anchors, protect_words, ...)

    def __post_init__(self) -> None:
        t = self.template
        if SLOT_PLACEHOLDER not in t:
            raise ValueError(f"slot_items item template must contain {SLOT_PLACEHOLDER!r}; got {t!r}")
        if not self.fillers:
            raise ValueError(f"slot_items item {t!r} has an empty `fillers` list.")
        dupes = sorted({f for f in self.fillers if self.fillers.count(f) > 1})
        if dupes:
            raise ValueError(f"slot_items item {t!r} has duplicate fillers {dupes}.")
        if len(self.pair) != 2:
            raise ValueError(f"slot_items item {t!r} needs exactly 2 `pair` entries; got {list(self.pair)}")
        if self.pair[0] == self.pair[1]:
            raise ValueError(f"slot_items item {t!r} has identical `pair` entries {self.pair[0]!r}.")
        missing = [p for p in self.pair if p not in self.fillers]
        if missing:
            raise ValueError(f"slot_items item {t!r}: `pair` entries {missing} are not in `fillers`.")


@dataclass(frozen=True)
class SlotItemsConfig:
    """One seed per item, in listed order (``seeds.filter_indices`` addresses these positions)."""

    items: tuple[SlotItem, ...] = ()

    def __post_init__(self) -> None:
        if not self.items:
            raise ValueError("seeds.slot_items.items must list at least one item.")


@dataclass(frozen=True)
class SeedConfig:
    """Seed inputs: explicit slot items. *filter_indices* keeps only those 0-based positions."""

    mode: str = "slot_items"
    filter_indices: tuple[int, ...] = ()
    slot_items: SlotItemsConfig | None = None

    def __post_init__(self) -> None:
        if self.mode != "slot_items":
            raise ValueError(f"seeds.mode must be 'slot_items'; got {self.mode!r}")


@dataclass(frozen=True)
class SamplingConfig:
    """Initial population: r_k = r_min + (r_max - r_min) * ((k + U) / n) ** power."""

    mode: str = "stratified_magnitude"
    r_min: float = 0.02
    r_max: float = 1.0
    power: float = 2.0

    def __post_init__(self) -> None:
        if self.mode != "stratified_magnitude":
            raise ValueError(f"optimizer.sampling.mode must be 'stratified_magnitude'; got {self.mode!r}")


@dataclass(frozen=True)
class MutationConfig:
    """Block-wise polynomial mutation; prob None = 1/len(block)."""

    prob: float | None = None
    eta: float = 20.0

    def __post_init__(self) -> None:
        if self.prob is not None and not 0.0 <= self.prob <= 1.0:
            raise ValueError(f"mutation.prob must be in [0, 1] or null; got {self.prob!r}")
        if self.eta < 0.0:
            raise ValueError(f"mutation.eta must be >= 0; got {self.eta!r}")


@dataclass(frozen=True)
class CrossoverConfig:
    """SBX crossover."""

    prob: float = 0.9
    eta: float = 15.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.prob <= 1.0:
            raise ValueError(f"crossover.prob must be in [0, 1]; got {self.prob!r}")
        if self.eta < 0.0:
            raise ValueError(f"crossover.eta must be >= 0; got {self.eta!r}")


@dataclass(frozen=True)
class MMBAConfig:
    """MMBA Phase 2: line-search resolution *eps*, crossing threshold *tau* (m < -tau)."""

    eps: float = 1e-3
    tau: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.eps < 1.0:
            raise ValueError(f"optimizer.mmba.eps must be in (0, 1); got {self.eps!r}")
        if self.tau < 0.0:
            raise ValueError(f"optimizer.mmba.tau must be >= 0; got {self.tau!r}")


@dataclass(frozen=True)
class OptimizerConfig:
    """algorithm: mmba | mmba_unguided | deepjanus | agemoea2 (MIMICRY-style arm a5).

    boundary_objective: logprob_gap | softmax_balance; proximity_only drops the magnitude objectives.
    """

    algorithm: str = "agemoea2"
    boundary_objective: str = "logprob_gap"
    proximity_only: bool = False
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    mutation: MutationConfig = field(default_factory=MutationConfig)
    crossover: CrossoverConfig = field(default_factory=CrossoverConfig)
    mmba: MMBAConfig = field(default_factory=MMBAConfig)


@dataclass(frozen=True)
class SeedTriple:
    """One seed: image, the two labels of the search pair, and per-seed metadata.

    The tester reads ``metadata["prompt_template"]`` (per-item question) and ``metadata["candidates"]``
    (scored candidate sentences; class_a / class_b are two of them).
    """

    image: Image.Image
    class_a: str
    class_b: str
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete experiment definition.

    modality: joint | image_only (text block off) | text_only (image block off).
    """

    device: str = "mps"
    categories: tuple[str, ...] = ()
    prompt_template: str = DEFAULT_PROMPT_TEMPLATE
    answer_format: str = DEFAULT_ANSWER_FORMAT
    generations: int = 100
    pop_size: int = 50
    seed: int | None = None
    save_dir: Path = field(default_factory=lambda: Path("runs"))
    name: str = "vlm_boundary"
    modality: str = "joint"
    # ImageNet cache dirs: first is writable, the rest read-only fallbacks.
    cache_dirs: tuple[Path, ...] = ()
    sut: SUTConfig = field(default_factory=SUTConfig)
    image: ImageConfig = field(default_factory=ImageConfig)
    text: TextConfig = field(default_factory=TextConfig)
    seeds: SeedConfig = field(default_factory=SeedConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    # Free-form analysis tags copied into stats.json["run_meta"]; no effect on the search.
    tags: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.modality not in ("joint", "image_only", "text_only"):
            raise ValueError(f"modality must be 'joint' | 'image_only' | 'text_only'; got {self.modality!r}")


def resolve_categories(config: ExperimentConfig, all_labels: list[str] | tuple[str, ...]) -> ExperimentConfig:
    """Fill empty ``categories`` from the data source's label set."""
    if config.categories:
        return config
    return dataclasses.replace(config, categories=tuple(all_labels))


def apply_modality(exp: ExperimentConfig) -> ExperimentConfig:
    """image_only: text profile 'noop' (text_dim 0); text_only: image.latent.d 0; joint: unchanged."""
    if exp.modality == "image_only":
        comp = dataclasses.replace(exp.text.composite, profile="noop", operators=(), overrides={})
        logger.info("modality=image_only → forcing text profile to 'noop'")
        return dataclasses.replace(exp, text=dataclasses.replace(exp.text, composite=comp))
    if exp.modality == "text_only":
        logger.info("modality=text_only → forcing image.latent.d to 0 (no image genes)")
        return dataclasses.replace(
            exp, image=dataclasses.replace(exp.image, latent=dataclasses.replace(exp.image.latent, d=0)),
        )
    return exp


__all__ = [
    "AbstractionConfig", "CrossoverConfig", "DEFAULT_ANSWER_FORMAT", "DEFAULT_PROMPT_TEMPLATE",
    "ExperimentConfig", "ImageConfig", "MMBAConfig", "MutationConfig", "OptimizerConfig", "SLOT_PLACEHOLDER",
    "SamplingConfig", "SeedConfig", "SeedTriple", "SlotItem", "SlotItemsConfig", "SUTConfig", "TextConfig",
    "apply_modality", "resolve_categories",
]
