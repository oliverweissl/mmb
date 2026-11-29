"""Multi-modal manipulator: one genotype = [image block | text block]."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from mmb.core import Manipulator

from .text import TextContext, TextManipulator, scale as text_scale


class VLMManipulator(Manipulator):
    """Renders a genotype into (image, question) with the image backend and the question-pool text block."""

    def __init__(self, image_manipulator, text_manipulator: TextManipulator) -> None:
        self._image = image_manipulator
        self._text = text_manipulator
        self._image_ctx = None
        self._text_ctx: TextContext | None = None

    def prepare(self, image: Image.Image, text: str, exclude_words: frozenset[str] | None = None,
                target_class: str | None = None, origin_class: str | None = None) -> None:
        """Prepare both blocks for a seed (image, question)."""
        self._image_ctx = self._image.prepare(image, target_class=target_class, origin_class=origin_class)
        self._text_ctx = self._text.prepare(text, exclude_words=exclude_words)

    @property
    def is_prepared(self) -> bool:
        return self._image_ctx is not None and self._text_ctx is not None

    @property
    def image_dim(self) -> int:
        return self._image_ctx.genotype_dim

    @property
    def text_dim(self) -> int:
        return self._text_ctx.genotype_dim

    @property
    def genotype_dim(self) -> int:
        return self.image_dim + self.text_dim

    @property
    def gene_bounds(self) -> NDArray:
        return np.concatenate([self._image_ctx.gene_bounds, self._text_ctx.gene_bounds])

    @property
    def image_continuous(self) -> bool:
        return bool(getattr(self._image, "is_continuous", False))

    @property
    def text_continuous(self) -> bool:
        return self._text_ctx is not None and (self.text_dim == 0 or self._text_ctx.is_continuous)

    @property
    def is_continuous(self) -> bool:
        return self.image_continuous and self.text_continuous

    @property
    def image_slice(self) -> slice:
        return slice(0, self.image_dim)

    @property
    def text_slice(self) -> slice:
        return slice(self.image_dim, self.genotype_dim)

    @property
    def xl(self) -> NDArray[np.float64]:
        img = np.asarray(self._image_ctx.xl, float) if hasattr(self._image_ctx, "xl") else np.zeros(self.image_dim)
        return np.concatenate([img, self._text_ctx.xl if self.text_dim else np.empty(0)])

    @property
    def xu(self) -> NDArray[np.float64]:
        img = (np.asarray(self._image_ctx.xu, float) if hasattr(self._image_ctx, "xu")
               else np.asarray(self._image_ctx.gene_bounds, float) - 1.0)
        return np.concatenate([img, self._text_ctx.xu if self.text_dim else np.empty(0)])

    @property
    def magnitude_mask(self) -> NDArray[np.bool_]:
        return np.concatenate([np.ones(self.image_dim, bool), self._text_ctx.magnitude_mask])

    @property
    def upper_open(self) -> NDArray[np.bool_]:
        return np.concatenate([np.zeros(self.image_dim, bool), self._text_ctx.upper_open])

    def scale(self, g: NDArray, lam: float) -> NDArray[np.float64]:
        """scale(g, lam): image block via the backend (default lam * c), text t -> lam * t."""
        G = np.asarray(g, dtype=np.float64)
        one = G.ndim == 1
        G = np.atleast_2d(G).copy()
        d = self.image_dim
        img_scale = getattr(self._image, "scale", None)
        for r in range(len(G)):
            G[r, :d] = img_scale(G[r, :d], lam) if img_scale is not None else lam * G[r, :d]
            if self.text_dim:
                G[r, d:] = text_scale(G[r, d:], lam)
        return G[0] if one else G

    @property
    def w_img(self) -> float:
        return float(getattr(self._image, "w_img", 1.0))

    @w_img.setter
    def w_img(self, value: float) -> None:
        if not hasattr(self._image, "w_img"):
            raise AttributeError(f"{type(self._image).__name__} has no image weight w_img")
        self._image.w_img = float(value)

    @property
    def w_txt(self) -> float:
        return float(self._text.w_txt)

    @w_txt.setter
    def w_txt(self, value: float) -> None:
        self._text.w_txt = float(value)

    @property
    def image_manipulator(self):
        return self._image

    @property
    def image_context(self):
        return self._image_ctx

    @property
    def text_context(self) -> TextContext:
        return self._text_ctx

    def baseline_image(self) -> Image.Image:
        """The image at the all-zero genotype."""
        if self._image_ctx is None:
            raise RuntimeError("Call prepare() before baseline_image().")
        return self._image.baseline_image(self._image_ctx)

    def manipulate(self, candidates=None, *, weights, **kwargs):
        """Render genotypes into (images, texts)."""
        if not self.is_prepared:
            raise RuntimeError("Call prepare() before manipulate().")
        weights = np.atleast_2d(np.asarray(weights))
        img = weights[:, :self.image_dim]
        txt = weights[:, self.image_dim:]
        img = img.astype(np.float64) if self.image_continuous else img.astype(np.int64)
        txt = txt.astype(np.float64) if self.text_continuous and self.text_dim else txt.astype(np.int64)
        images = self._image.apply_batch(self._image_ctx, img)
        return images, [self._text.apply(self._text_ctx, txt[i]) for i in range(len(weights))]

    def get_images(self, z):
        raise NotImplementedError("use manipulate()")

    def zero_genotype(self) -> NDArray:
        cont = self.image_continuous or (self.text_dim and self.text_continuous)
        return np.zeros(self.genotype_dim, dtype=np.float64 if cont else np.int64)

    def random_genotype(self, rng: np.random.Generator) -> NDArray:
        return np.concatenate([self._image_ctx.random_genotype(rng), self._text_ctx.random_genotype(rng)])
