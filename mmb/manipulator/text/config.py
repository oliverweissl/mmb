"""Configuration types for text manipulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .types import CONTENT_POS_TAGS


@dataclass(frozen=True)
class TextCompositeConfig:
    """Composite text-manipulator configuration."""

    profile: str | None = None
    profile_library: Path = field(
        default_factory=lambda: Path("configs/templates/text_profiles.yaml")
    )
    operators: tuple[dict[str, Any], ...] = ()
    overrides: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class TextConfig:
    """Text manipulator settings (composite-only)."""

    spacy_model: str = "en_core_web_sm"
    content_pos_tags: frozenset[str] = CONTENT_POS_TAGS
    composite: TextCompositeConfig = field(
        default_factory=lambda: TextCompositeConfig(profile="question_pool_only")
    )
