"""VLM scorers"""

from __future__ import annotations

import copy
import datetime
import gc
import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


class VLMScorer:
    """Base scorer"""

    default_dtype = torch.bfloat16

    def __init__(self, model_id: str, device: str, max_pixels: int | None = None) -> None:
        self._device = torch.device(device)
        proc_kwargs: dict = {}
        if max_pixels is not None:
            proc_kwargs["max_pixels"] = max_pixels
        self._processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
        self._model = self._create_model(model_id)
        self._model.eval()

    def _create_model(self, model_id: str):
        if "ministral" in model_id.lower():
            from transformers import FineGrainedFP8Config
            return AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=torch.bfloat16, device_map=str(self._device),
                quantization_config=FineGrainedFP8Config(dequantize=True),
            )
        return AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=self.default_dtype, device_map=str(self._device),
        )

    # Ministral's chat template writes today's and yesterday's date into its system prompt, so its scores change with
    # the calendar day; date="YYYY-MM-DD" pins both (None: the template's own clock, as in the RQ1 runs)
    date: str | None = None

    def _pin_date(self, text: str) -> str:
        if self.date is None:
            return text
        y = (datetime.date.fromisoformat(self.date) - datetime.timedelta(days=1)).isoformat()
        text = re.sub(r"The current date is \d{4}-\d{2}-\d{2}\.", f"The current date is {self.date}.", text)
        return re.sub(r'"yesterday" is \d{4}-\d{2}-\d{2}', f'"yesterday" is {y}', text)

    def _prepare_inputs(self, image: Image.Image, prompt: str) -> dict:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self._pin_date(self._processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
        ))
        return self._processor(text=[text], images=[image], return_tensors="pt").to(self._device)

    @property
    def tokenizer(self):
        return self._processor.tokenizer

    @property
    def device(self) -> torch.device:
        return self._device

    def _text_backbone(self) -> torch.nn.Module:
        inner = getattr(self._model, "model", self._model)
        return getattr(inner, "language_model", inner)

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> np.ndarray:
        """Mean-pooled last hidden state of the language backbone (no image, no template)."""
        batch = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=512,
        ).to(self._device)
        out = self._text_backbone()(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False,
        )
        hidden = out.last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return pooled.float().cpu().numpy()

    def score_categories(
        self, image: Image.Image, prompt: str, categories: list[str] | tuple[str, ...],
    ) -> list[tuple[str, float, float, int]]:
        """``(label, log_prob, log_prob_norm, n_tokens)`` per label, sorted by log_prob_norm."""
        inputs = self._prepare_inputs(image, prompt)
        with torch.no_grad():
            prefix_out = self._model(**inputs, use_cache=True)
        prefix_kvs, last_logits = prefix_out.past_key_values, prefix_out.logits[0, -1, :]

        scored: list[tuple[str, float, float, int]] = []
        for lbl in categories:
            label_tok_ids = self.tokenizer.encode(lbl, add_special_tokens=False)
            label_ids = torch.tensor(label_tok_ids, device=self._device)
            n_tokens = len(label_tok_ids)
            if n_tokens == 0:
                scored.append((lbl, float("-inf"), float("-inf"), 0))
                continue
            total_lp = F.log_softmax(last_logits.float(), dim=-1)[label_ids[0]].item()
            if n_tokens > 1:
                with torch.no_grad():
                    cont_out = self._model(
                        input_ids=label_ids[:-1].unsqueeze(0),
                        past_key_values=copy.deepcopy(prefix_kvs),
                    )
                for i in range(n_tokens - 1):
                    lp = F.log_softmax(cont_out.logits[0, i, :].float(), dim=-1)
                    total_lp += lp[label_ids[i + 1]].item()
            scored.append((lbl, total_lp, total_lp / n_tokens, n_tokens))
        return sorted(scored, key=lambda x: x[2], reverse=True)

    def score_categories_tensor(
        self, image: Image.Image, prompt: str, categories: list[str] | tuple[str, ...],
    ) -> torch.Tensor:
        """log_prob_norm per category, in input order."""
        lp_by_label = {lbl: norm for lbl, _, norm, _ in self.score_categories(image, prompt, categories)}
        return torch.tensor([lp_by_label[c] for c in categories], dtype=torch.float32)

    def score_categories_sum_tensor(
        self, image: Image.Image, prompt: str, categories: list[str] | tuple[str, ...],
    ) -> torch.Tensor:
        """Summed label log-prob (log P(label | prompt), not length-normalised) per category, in input order."""
        lp_by_label = {lbl: total for lbl, total, _, _ in self.score_categories(image, prompt, categories)}
        return torch.tensor([lp_by_label[c] for c in categories], dtype=torch.float32)

    def cleanup(self) -> None:
        gc.collect()
        if self._device.type == "cuda":
            torch.cuda.empty_cache()


class QwenVLScorer(VLMScorer):
    """Qwen3.5: image inside the message, thinking disabled, ~400 image tokens."""

    default_dtype = torch.float16

    def __init__(self, model_id: str, device: str, max_pixels: int | None = None) -> None:
        super().__init__(model_id, device, max_pixels if max_pixels is not None else 512 * 28 * 28)

    def _prepare_inputs(self, image: Image.Image, prompt: str) -> dict:
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = self._processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False,
        )
        return self._processor(text=[text], images=[image], return_tensors="pt").to(self._device)


    @torch.no_grad()
    def generate(self, image: Image.Image, prompt: str) -> tuple[str, None, None]:
        """Greedy free generation (50 new tokens); used by the agreement replay."""
        inputs = self._prepare_inputs(image, prompt)
        gen_ids = self._model.generate(**inputs, max_new_tokens=50)
        answer = self.tokenizer.decode(gen_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return answer.strip(), None, None


def create_scorer(model_id: str, device: str, max_pixels: int | None = None, **_ignored) -> VLMScorer:
    """Qwen ids get :class:`QwenVLScorer`, every other id the chat-template scorer."""
    cls = QwenVLScorer if "qwen" in model_id.lower() else VLMScorer
    return cls(model_id, device, max_pixels=max_pixels)
