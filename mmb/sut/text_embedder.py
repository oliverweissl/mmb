"""Cached text embedding + anchor distance on top of ``scorer.encode_text``."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from mmb import distlock


class TextEmbedder:
    """In-process LRU around ``scorer.encode_text`` (usually the SUT's own scorer)."""

    def __init__(self, scorer, model_id: str, device_str: str = "cpu") -> None:
        self._scorer = scorer
        self._model_id = model_id
        self._device_str = device_str
        self._embed_mem = lru_cache(maxsize=16384)(self._miss_single)

    @property
    def cache_stats(self) -> dict[str, int]:
        return {"hits": 0, "misses": 0}

    def embed(self, text: str) -> np.ndarray:
        return self._embed_mem(text).copy()

    def embed_many(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed(t) for t in texts], axis=0)

    def cosine_distances_to(self, anchor_embedding: np.ndarray, texts: list[str]) -> np.ndarray:
        """``1 - cos_sim`` of each text to *anchor_embedding*, clamped at 0."""
        vecs = self.embed_many(texts)
        vn = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)
        an = anchor_embedding / (np.linalg.norm(anchor_embedding) + 1e-12)
        return np.clip(1.0 - vn @ an, 0.0, None).astype(np.float32)

    def _miss_single(self, text: str) -> np.ndarray:
        with distlock.lock(self._device_str):
            return self._scorer.encode_text([text])[0]
