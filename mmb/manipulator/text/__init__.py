"""Text manipulator (run time"""

from .composite import (
    CANONICAL_ORDER,
    CompositeManipulationContext,
    CompositeTextManipulator,
)
from .config import TextCompositeConfig, TextConfig
from .profiles import (
    OperatorSpec,
    TextProfile,
    build_operators_from_specs,
    load_profile_library,
    resolve_profile,
)
from .types import CONTENT_POS_TAGS, TokenSequence, tokenize

__all__ = [
    "CANONICAL_ORDER",
    "CONTENT_POS_TAGS",
    "CompositeManipulationContext",
    "CompositeTextManipulator",
    "OperatorSpec",
    "TextCompositeConfig",
    "TextConfig",
    "TextProfile",
    "TokenSequence",
    "build_operators_from_specs",
    "load_profile_library",
    "resolve_profile",
    "tokenize",
]
