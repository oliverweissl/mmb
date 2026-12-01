"""Text block: (1) the question's SONAR sentence embedding (Duquenne et al., 2023; 1024-d) moves along d fixed
orthonormal directions and the SONAR decoder turns it back into a question, mirroring the latent image block
(2026-11-29; HuggingFace ports cointegrated/SONAR_200_text_encoder, raxtemur/SONAR_200_text_decoder, CC-BY-NC 4.0);
(2) optional orthographic genes after MoST (weissl_most_2026; SMOO branch mmm): fragmentation, character noise and
saliency typos, one severity gene each, applied to the decoded question (2026-12-01). SONAR alone is inert for most
small edits (the decode returns the seed question); the orthographic genes change the surface form from the first
step. Unlike MoST they are deterministic: every site (word or character) has a fixed draw u and edit derived from a hash
of the question, the operator and the site, and fires iff u < p(severity) (MoST's map p = 0.1 + 0.8 s above 0.01), so a larger severity keeps every edit of a
smaller one (needed for bisection and re-scoring alone). Protected words are never rewritten (no typo, no split) but
can get character noise, which keeps them visually identical."""
from __future__ import annotations

import hashlib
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
ORTHO = ("fragmentation", "character_noise", "saliency")
# Latin -> visually identical Cyrillic/Greek code points (MoST uses confusable_homoglyphs; a fixed table keeps it lean)
HOMOGLYPHS = {"a": "\u0430", "c": "\u0441", "e": "\u0435", "i": "\u0456", "j": "\u0458", "o": "\u043e", "p": "\u0440",
              "s": "\u0455", "x": "\u0445", "y": "\u0443", "A": "\u0410", "B": "\u0412", "C": "\u0421", "E": "\u0415",
              "H": "\u041d", "I": "\u0406", "K": "\u041a", "M": "\u041c", "O": "\u041e", "P": "\u0420", "T": "\u0422",
              "X": "\u0425", "Y": "\u03a5"}
ZERO_WIDTH = ("\u200b", "\u200c", "\u200d")
STOP = frozenset("""a about above after again against all am an and any are as at be because been before being below between
both but by can could did do does doing down during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other
our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where which while who whom why will with would
you your yours yourself yourselves""".split())


@dataclass(frozen=True)
class TextConfig:
    """Latent text block: d directions (0 = no text genes, image_only), edit radius m_max * |e0|, weight w_txt."""

    d: int = 16
    m_max: float = 1.0
    w_txt: float = 1.0
    max_new_tokens: int = 48
    batch_size: int = 64
    basis_seed: int = 0
    ortho: tuple[str, ...] = ()   # orthographic genes, a subset of ORTHO (empty: SONAR only)
    ortho_max: float = 0.2        # severity = min(1, w_txt * ortho_max * |c|): w_txt = 5 reaches full severity

    def __post_init__(self) -> None:
        object.__setattr__(self, "ortho", tuple(self.ortho or ()))
        if self.d < 0 or self.m_max <= 0 or self.w_txt < 0 or self.ortho_max <= 0:
            raise ValueError(f"text needs d >= 0, m_max > 0, w_txt >= 0, ortho_max > 0; got {self.d}, {self.m_max}, "
                             f"{self.w_txt}, {self.ortho_max}")
        if bad := [o for o in self.ortho if o not in ORTHO]:
            raise ValueError(f"unknown orthographic operators {bad}; choose from {ORTHO}")


def scale(genes, lam: float) -> NDArray[np.float64]:
    """Text block of scale(g, lam): c -> lam * c."""
    return np.asarray(genes, dtype=np.float64) * float(lam)


def _draw(*key) -> np.random.Generator:
    """Fixed generator per site: the same question, operator and site always give the same u and edit."""
    h = hashlib.blake2b("|".join(map(str, key)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "little"))


def site_prob(s: float) -> float:
    """MoST's severity-to-probability map: 0 up to severity 0.01, then 0.1 + 0.8 s."""
    return 0.0 if s <= 0.01 else 0.1 + 0.8 * min(float(s), 1.0)


def orthographic(text: str, severities: dict[str, float], protect=()) -> str:
    """Apply the orthographic operators to text with severities in [0, 1], p = site_prob(s) (MoST). Per word: saliency
    typo (non-stop word, core length > 2; swap of two neighbours or replacement of a non-initial letter, p), character
    noise (per letter: homoglyph 0.1 p, zero-width insertion 0.025 p, MoST's ratios), fragmentation (core length >= 4;
    one interior space, p). Protected words get character noise only (no typo, no split); words that are not purely
    alphabetic stay as they are."""
    s_sal, s_frag, s_noise = (site_prob(severities.get(k, 0.0)) for k in ("saliency", "fragmentation", "character_noise"))
    if max(s_sal, s_frag, s_noise) <= 0:
        return text
    prot = {x.casefold() for w in protect for x in w.split()}  # phrases ("dining table") protect each word
    out = []
    for i, word in enumerate(text.split()):
        pre, core, post = re.match(r"^(\W*)(.*?)(\W*)$", word).groups()
        if not core.isalpha():
            out.append(word)
            continue
        rewrite = core.casefold() not in prot  # protected words: character noise only (they stay readable as such)
        w = core
        if rewrite and s_sal > 0 and len(w) > 2 and w.casefold() not in STOP:
            r = _draw(text, "saliency", i, core)
            u, swap = r.random(), r.random() < 0.5
            j_swap, j_rep, ch = int(r.integers(0, len(w) - 1)), int(r.integers(1, len(w))), chr(97 + int(r.integers(0, 26)))
            if u < s_sal:
                lw = list(w)
                if swap:
                    lw[j_swap], lw[j_swap + 1] = lw[j_swap + 1], lw[j_swap]
                else:
                    lw[j_rep] = ch.upper() if lw[j_rep].isupper() else ch
                w = "".join(lw)
        if s_noise > 0:
            u = _draw(text, "character_noise", i, core).random((len(w), 3))
            w = "".join((HOMOGLYPHS.get(c, c) if u[k, 0] < 0.1 * s_noise else c)
                        + (ZERO_WIDTH[int(u[k, 2] * 3) % 3] if u[k, 1] < 0.025 * s_noise else "") for k, c in enumerate(w))
        if rewrite and s_frag > 0 and len(core) >= 4:
            r = _draw(text, "fragmentation", i, core)
            u, j = r.random(), int(r.integers(1, len(core)))
            if u < s_frag:  # split before the j-th letter of the word (zero-width characters not counted)
                k = [n for n, c in enumerate(w) if c not in ZERO_WIDTH][j]
                w = w[:k] + " " + w[k:]
        out.append(pre + w + post)
    return " ".join(out)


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
    ortho: tuple[str, ...] = ()   # orthographic genes after the d SONAR genes

    @property
    def sonar_dim(self) -> int:
        return int(self.basis.shape[0])

    @property
    def genotype_dim(self) -> int:
        return self.sonar_dim + len(self.ortho)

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
    """e = e0 + w_txt * m_max * |e0| / sqrt(d) * (c @ B), decoded greedily by SONAR, then the orthographic genes at
    severity min(1, w_txt * ortho_max * |c|); c = 0 is the question."""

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
        return TextContext(q, e0, float(e0.norm()), self._basis, tuple(sorted(exclude_words or ())), self._cfg.ortho)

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
        d = ctx.sonar_dim
        idx = np.flatnonzero(np.any(G[:, :d] != 0, axis=1))
        if idx.size and d:
            coef = self.w_txt * self._cfg.m_max * ctx.e0_norm / np.sqrt(d)
            C = torch.as_tensor(G[idx, :d], device=self._device)
            for i, t in zip(idx, self.decode(ctx.e0[None] + coef * (C @ ctx.basis))):
                out[i] = t if keeps_words(t, ctx.protect) else ctx.text
        if ctx.ortho:
            sev = np.minimum(1.0, self.w_txt * self._cfg.ortho_max * np.abs(G[:, d:]))
            for i in np.flatnonzero(np.any(sev > 0, axis=1)):
                out[i] = orthographic(out[i], dict(zip(ctx.ortho, sev[i])), ctx.protect)
        return out

    def apply(self, ctx: TextContext, genes) -> str:
        return self.apply_batch(ctx, np.asarray(genes)[None])[0]


__all__ = ["ORTHO", "TextConfig", "TextContext", "TextManipulator", "keeps_words", "orthographic", "scale"]
