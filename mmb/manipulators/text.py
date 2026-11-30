"""Continuous text block: the question's SONAR sentence embedding (Duquenne et al., 2023; 1024-d) moves along d fixed
orthonormal directions and the SONAR decoder turns it back into a question, mirroring the latent image block
(2026-11-29). HuggingFace ports: cointegrated/SONAR_200_text_encoder, raxtemur/SONAR_200_text_decoder (CC-BY-NC 4.0)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from mmb import distlock

logger = logging.getLogger(__name__)
ENCODER, DECODER, LANG = "cointegrated/SONAR_200_text_encoder", "raxtemur/SONAR_200_text_decoder", "eng_Latn"
DIM = 1024


@dataclass(frozen=True)
class TextConfig:
    """Latent text block: d directions (0 = no text genes, image_only), edit radius m_max * |e0|, weight w_txt."""

    d: int = 16
    m_max: float = 1.0
    w_txt: float = 1.0
    max_new_tokens: int = 48
    batch_size: int = 64
    basis_seed: int = 0

    def __post_init__(self) -> None:
        if self.d < 0 or self.m_max <= 0 or self.w_txt < 0:
            raise ValueError(f"text needs d >= 0, m_max > 0, w_txt >= 0; got {self.d}, {self.m_max}, {self.w_txt}")


def scale(genes, lam: float) -> NDArray[np.float64]:
    """Text block of scale(g, lam): c -> lam * c."""
    return np.asarray(genes, dtype=np.float64) * float(lam)


def keeps_words(text: str, words) -> bool:
    """Every protected word still occurs as a whole word (case-insensitive)."""
    return all(re.search(rf"\b{re.escape(w)}\b", text, re.IGNORECASE) for w in words)


@dataclass(frozen=True)
class TextContext:
    """Per-seed state: the question, its embedding e0, the basis (d, 1024) and the words that must stay."""

    text: str
    e0: torch.Tensor
    e0_norm: float
    basis: torch.Tensor
    protect: tuple[str, ...] = ()

    @property
    def genotype_dim(self) -> int:
        return int(self.basis.shape[0])

    @property
    def is_continuous(self) -> bool:
        return True

    @property
    def gene_bounds(self) -> NDArray:
        return np.full(self.genotype_dim, 2, dtype=np.int64)

    @property
    def xl(self) -> NDArray[np.float64]:
        return -np.ones(self.genotype_dim)

    @property
    def xu(self) -> NDArray[np.float64]:
        return np.ones(self.genotype_dim)

    @property
    def magnitude_mask(self) -> NDArray[np.bool_]:
        return np.ones(self.genotype_dim, bool)

    @property
    def upper_open(self) -> NDArray[np.bool_]:
        return np.zeros(self.genotype_dim, bool)

    def zero_genotype(self) -> NDArray[np.float64]:
        return np.zeros(self.genotype_dim)

    def random_genotype(self, rng: np.random.Generator) -> NDArray[np.float64]:
        return rng.uniform(-1.0, 1.0, self.genotype_dim)


class TextManipulator:
    """e = e0 + w_txt * m_max * |e0| / sqrt(d) * (c @ B), decoded greedily by SONAR; c = 0 is the question."""

    def __init__(self, config: TextConfig | None = None, device: str = "cpu") -> None:
        self._cfg = config or TextConfig()
        self._device = torch.device(device)
        self.w_txt = float(self._cfg.w_txt)
        self._tok = self._enc = self._dec = None
        if self._cfg.d:
            from transformers import AutoTokenizer, M2M100ForConditionalGeneration
            from transformers.models.m2m_100.modeling_m2m_100 import M2M100Encoder
            dt = torch.float16 if self._device.type == "cuda" else torch.float32
            self._tok = AutoTokenizer.from_pretrained(ENCODER)  # same NLLB vocabulary as the decoder
            self._tok.src_lang = LANG
            self._enc = M2M100Encoder.from_pretrained(ENCODER, dtype=dt).to(self._device).eval()
            self._dec = M2M100ForConditionalGeneration.from_pretrained(DECODER, dtype=dt)
            self._dec.lm_head.weight = self._dec.model.shared.weight  # tied in SONAR; the port ships no lm_head
            self._dec = self._dec.to(self._device).eval()
        rng = np.random.default_rng(self._cfg.basis_seed)
        q = np.linalg.qr(rng.standard_normal((DIM, max(self._cfg.d, 1))))[0][:, :self._cfg.d]
        self._basis = torch.tensor(q.T.copy(), dtype=torch.float32, device=self._device)

    @classmethod
    def from_config(cls, text_config: TextConfig, device: str | None = None) -> "TextManipulator":
        return cls(text_config, device or "cpu")

    @property
    def config(self) -> TextConfig:
        return self._cfg

    def embed(self, texts: list[str]) -> torch.Tensor:
        """SONAR sentence embeddings (n, 1024): mean-pooled encoder states, float32."""
        b = self._tok(texts, return_tensors="pt", padding=True).to(self._device)
        with distlock.lock(str(self._device)), torch.no_grad():
            h = self._enc(**b).last_hidden_state.float()
        m = b.attention_mask.unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1)

    def prepare(self, text: str, exclude_words: frozenset[str] | None = None) -> TextContext:
        """exclude_words: words the edited question must keep (object noun, 'image')."""
        q = text.strip()
        e0 = self.embed([q])[0] if self._cfg.d else torch.zeros(DIM, device=self._device)
        return TextContext(q, e0, float(e0.norm()), self._basis, tuple(sorted(exclude_words or ())))

    def decode(self, emb: torch.Tensor) -> list[str]:
        """Greedy SONAR decoding of embeddings (n, 1024)."""
        from transformers.modeling_outputs import BaseModelOutput
        bos = self._tok.convert_tokens_to_ids(LANG)
        out: list[str] = []
        for s in range(0, len(emb), self._cfg.batch_size):
            e = emb[s:s + self._cfg.batch_size].unsqueeze(1).to(self._dec.dtype)
            with distlock.lock(str(self._device)), torch.no_grad():
                ids = self._dec.generate(encoder_outputs=BaseModelOutput(last_hidden_state=e), forced_bos_token_id=bos,
                                         max_new_tokens=self._cfg.max_new_tokens, max_length=None, num_beams=1,
                                         do_sample=False)
            out += self._tok.batch_decode(ids, skip_special_tokens=True)
        return [" ".join(t.split()) for t in out]

    def apply_batch(self, ctx: TextContext, genotypes: NDArray) -> list[str]:
        """Questions for genotypes (n, d); a decode that drops a protected word falls back to the question."""
        G = np.atleast_2d(np.asarray(genotypes, dtype=np.float32))
        if G.shape[1] != ctx.genotype_dim:
            raise ValueError(f"text genotype length {G.shape[1]} != d = {ctx.genotype_dim}")
        out = [ctx.text] * len(G)
        idx = np.flatnonzero(np.any(G != 0, axis=1))
        if idx.size and ctx.genotype_dim:
            coef = self.w_txt * self._cfg.m_max * ctx.e0_norm / np.sqrt(ctx.genotype_dim)
            C = torch.as_tensor(G[idx], device=self._device)
            for i, t in zip(idx, self.decode(ctx.e0[None] + coef * (C @ ctx.basis))):
                out[i] = t if keeps_words(t, ctx.protect) else ctx.text
        return out

    def apply(self, ctx: TextContext, genes) -> str:
        return self.apply_batch(ctx, np.asarray(genes)[None])[0]


__all__ = ["TextConfig", "TextContext", "TextManipulator", "keeps_words", "scale"]
