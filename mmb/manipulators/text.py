"""Continuous text block: two genes (t, u) pick a question from the validated pool question_pool.json (next to this file)."""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)
POOL = str(Path(__file__).with_name("question_pool.json"))
DEFAULT_N_BANDS = 20
PROFILES = ("question_pool_only", "noop")    # noop: no text genes (set by mmb/pipeline/config.py for modality image_only)


@dataclass(frozen=True)
class TextCompositeConfig:
    """Text profile (question_pool_only | noop) and per-operator overrides ({question_pool: {w_txt}})."""

    profile: str | None = "question_pool_only"
    overrides: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class TextConfig:
    """Text manipulator settings."""

    spacy_model: str = "en_core_web_sm"
    composite: TextCompositeConfig = field(default_factory=TextCompositeConfig)


@lru_cache(maxsize=4)
def load_pool(path: str) -> dict:
    """The parsed pool file (cached)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"question pool {path} missing")
    return json.loads(p.read_text())


def select_index(distances, t: float, u: float, *, w_txt: float, d_max: float, n_bands: int = DEFAULT_N_BANDS) -> int:
    """Pure mapping (t, u) -> index into `distances` (sorted ascending, distances[0] = 0 = the original)."""
    d = np.asarray(distances, dtype=np.float64)
    if d.size == 0:
        raise ValueError("empty pool (needs at least the original)")
    t = float(t)
    if not math.isfinite(t) or t <= 0.0 or d.size == 1:
        return 0
    if d_max <= 0 or n_bands < 1:
        raise ValueError(f"d_max must be > 0 and n_bands >= 1, got {d_max}, {n_bands}")
    h = float(d_max) / int(n_bands)
    target = float(w_txt) * t * float(d_max)
    band = np.floor(d / h + 1e-12).astype(np.int64)
    occupied = np.unique(band)                      # ascending
    lo, hi = occupied * h, (occupied + 1) * h
    gap = np.where(target < lo, lo - target, np.where(target >= hi, target - hi, 0.0))
    k = int(occupied[int(np.argmin(gap))])          # argmin returns the first (lowest) band on ties
    members = np.flatnonzero(band == k)             # already in distance order
    u = min(max(float(u) if math.isfinite(float(u)) else 0.0, 0.0), np.nextafter(1.0, 0.0))
    return int(members[min(int(u * members.size), members.size - 1)])


def scale(genes, lam: float) -> NDArray[np.float64]:
    """Text block of scale(g, lam): t -> lam * t (clipped to [0, 1]), u unchanged."""
    g = np.array(genes, dtype=np.float64, copy=True)
    if g.size:
        g[0] = min(max(lam * g[0], 0.0), 1.0)
    return g


@dataclass(frozen=True)
class TextContext:
    """Per-seed state: texts[0] is the stripped original (d = 0), texts[1:] the pool sorted by distance."""

    text: str
    tokens: tuple[str, ...]
    pos_tags: tuple[str, ...]
    texts: tuple[str, ...]
    distances: tuple[float, ...]
    op_order: tuple[str, ...]           # ("question_pool",), or () for profile noop

    @property
    def genotype_dim(self) -> int:
        return 2 if len(self.texts) > 1 else 0

    @property
    def op_gene_dims(self) -> tuple[int, ...]:
        return (self.genotype_dim,) if self.op_order else ()

    @property
    def is_continuous(self) -> bool:
        return self.genotype_dim > 0

    @property
    def gene_bounds(self) -> NDArray:
        return np.array([1.0, 1.0]) if self.genotype_dim else np.empty(0, dtype=np.int64)

    @property
    def xl(self) -> NDArray[np.float64]:
        return np.zeros(self.genotype_dim)

    @property
    def xu(self) -> NDArray[np.float64]:
        return np.ones(self.genotype_dim)

    @property
    def magnitude_mask(self) -> NDArray[np.bool_]:
        return np.array([True, False]) if self.genotype_dim else np.empty(0, bool)

    @property
    def upper_open(self) -> NDArray[np.bool_]:
        return np.array([False, True]) if self.genotype_dim else np.empty(0, bool)

    def zero_genotype(self) -> NDArray:
        return np.zeros(self.genotype_dim, dtype=np.float64 if self.genotype_dim else np.int64)

    def random_genotype(self, rng: np.random.Generator) -> NDArray:
        """Uniform (t, u) in [0, 1) (u upper-open)."""
        return rng.random(2).astype(np.float64) if self.genotype_dim else np.empty(0, dtype=np.int64)


class TextManipulator:
    """Replaces the whole question by a pool member chosen by (t, u); pool=None disables the block."""

    def __init__(self, nlp, pool: str | None = POOL, w_txt: float = 1.0) -> None:
        self._nlp = nlp
        self.pool = pool
        self.w_txt = float(w_txt)

    @classmethod
    def from_config(cls, text_config: TextConfig, device: str | None = None) -> "TextManipulator":
        """Build from the text config (profile question_pool_only or noop)."""
        import spacy
        comp = text_config.composite
        if comp.profile not in PROFILES:
            raise KeyError(f"text profile {comp.profile!r} not in {PROFILES}")
        ov = dict((comp.overrides or {}).get("question_pool", {}))
        if set(ov) - {"w_txt"}:
            raise ValueError(f"unsupported question_pool overrides {sorted(set(ov) - {'w_txt'})}")
        nlp = spacy.load(text_config.spacy_model, disable=["ner", "parser", "lemmatizer"])
        return cls(nlp, POOL if comp.profile == "question_pool_only" else None, float(ov.get("w_txt", 1.0)))

    @property
    def d_max(self) -> float:
        return float(load_pool(self.pool)["meta"]["d_max"])

    @property
    def n_bands(self) -> int:
        return int(load_pool(self.pool)["meta"].get("n_bands", DEFAULT_N_BANDS))

    def prepare(self, text: str, exclude_words: frozenset[str] | None = None) -> TextContext:
        """Tag the question (for the trace) and look up its pool; exclude_words is already applied in the pool."""
        doc = self._nlp(text)
        tok, pos = tuple(t.text for t in doc), tuple(t.pos_ for t in doc)
        q = text.strip()
        if self.pool is None:
            return TextContext(text, tok, pos, (q,), (0.0,), ())
        entry = load_pool(self.pool)["questions"].get(q)
        if entry is None or not entry["pool"]:
            logger.warning("no pool in %s for %r: text block off", self.pool, q)
            return TextContext(text, tok, pos, (q,), (0.0,), ("question_pool",))
        return TextContext(text, tok, pos, (q,) + tuple(x["text"] for x in entry["pool"]),
                           (0.0,) + tuple(float(x["dist"]) for x in entry["pool"]), ("question_pool",))

    def select(self, ctx: TextContext, genes) -> int:
        """Pool index for genes (t, u)."""
        return select_index(ctx.distances, float(genes[0]), float(genes[1]), w_txt=self.w_txt, d_max=self.d_max,
                            n_bands=self.n_bands)

    def render(self, ctx: TextContext, genes) -> tuple[str, float]:
        """(question, its distance d) for genes (t, u)."""
        i = self.select(ctx, genes) if ctx.genotype_dim else 0
        return ctx.texts[i], ctx.distances[i]

    def apply(self, ctx: TextContext, genes) -> str:
        """The question for genes (t, u); the original text when t selects index 0 or the block is off."""
        if len(genes) != ctx.genotype_dim:
            raise ValueError(f"text genotype length {len(genes)} != expected {ctx.genotype_dim}")
        i = self.select(ctx, genes) if ctx.genotype_dim else 0
        return ctx.text if i == 0 else ctx.texts[i]
