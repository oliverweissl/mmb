"""VLM system-under-test: ``process_input(image, text)`` -> log-prob tensor over the labels."""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image
from torch import Tensor

from mmb.pipeline.config import ExperimentConfig
from mmb.core import SUT

from .scorer import create_scorer
from .text_embedder import TextEmbedder


class VLMSUT(SUT):
    """Wraps a :class:`~mmb.sut.scorer.VLMScorer`; pass *scorer* / *text_embedder* to share weights."""

    def __init__(self, config: ExperimentConfig | None = None, *, scorer=None, text_embedder=None) -> None:
        self._config = config or ExperimentConfig()
        self._device = torch.device(self._config.device)
        self._scorer = scorer if scorer is not None else create_scorer(
            model_id=self._config.sut.model_id, device=self._config.device,
            max_pixels=self._config.sut.max_pixels,
        )
        self._prompt = self._config.prompt_template + self._config.answer_format.format(
            categories=", ".join(self._config.categories),
        )
        self._text_embedder = text_embedder if text_embedder is not None else TextEmbedder(
            self._scorer, self._config.sut.model_id, device_str=self.device_str,
        )

    def process_input(
        self, image: Image.Image, text: str | None = None, categories: tuple[str, ...] | None = None,
    ) -> Tensor:
        """Label log-prob per category (input order): length-normalised, or summed with sut.label_logprob "sum";
        *text* is the full prompt."""
        cats = categories if categories is not None else self._config.categories
        prompt = text if text is not None else self._prompt
        if self._config.sut.label_logprob == "sum":
            return self._scorer.score_categories_sum_tensor(image, prompt, cats)
        return self._scorer.score_categories_tensor(image, prompt, cats)

    def input_valid(self, inpt: Any, cond: Any) -> tuple[bool, Any]:
        image, text = inpt if isinstance(inpt, tuple) else (inpt, None)
        logprobs = self.process_input(image, text=text)
        return self._config.categories[int(logprobs.argmax().item())] == cond, logprobs

    @property
    def text_embedder(self) -> TextEmbedder | None:
        return self._text_embedder

    @property
    def scorer(self):
        return self._scorer

    @property
    def device_str(self) -> str:
        return str(self._device)

    cache_stats = property(lambda self: {"hits": 0, "misses": 0})
    last_call_cached = False
