"""Real-coded genotype space shared by every search method."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray

IMAGE, TEXT = "image", "text"


def _as_slice(s) -> slice:
    if s is None:
        return slice(0, 0)
    if isinstance(s, slice):
        return s
    a, b = s
    return slice(int(a), int(b))


@dataclass(frozen=True)
class GenotypeSpace:
    """Bounds, blocks and scale operation of the real-coded genotype."""

    xl: NDArray[np.float64]
    xu: NDArray[np.float64]
    image_slice: slice
    text_slice: slice
    magnitude_mask: NDArray[np.bool_]
    upper_open: NDArray[np.bool_]
    scale_fn: Optional[Callable[[NDArray, float], NDArray]] = field(default=None, compare=False)
    w_img: float = 1.0
    w_txt: float = 1.0

    @classmethod
    def contract(cls, d_img: int, d_txt: int = 16, w_img: float = 1.0,
                 w_txt: float = 1.0) -> "GenotypeSpace":
        """The contract: ``[c_img (d_img) | c_txt (d_txt)]``, every gene in [-1, 1]; d_txt = 0 drops the text block."""
        n = d_img + d_txt
        return cls(-np.ones(n), np.ones(n), slice(0, d_img), slice(d_img, n), np.ones(n, bool), np.zeros(n, bool),
                   None, float(w_img), float(w_txt))

    @classmethod
    def from_manipulator(cls, m) -> "GenotypeSpace":
        """Read the contract from a manipulator (or any duck-typed stub)."""
        if hasattr(m, "xl") and hasattr(m, "xu"):
            xl, xu = m.xl, m.xu
        else:
            b = m.bounds
            if isinstance(b, tuple) and len(b) == 2:
                xl, xu = b
            else:
                b = np.asarray(b, float); xl, xu = b[:, 0], b[:, 1]
        xl = np.asarray(xl, float); xu = np.asarray(xu, float)
        n = len(xl)
        im, tx = _as_slice(m.image_slice), _as_slice(m.text_slice)
        mag = getattr(m, "magnitude_mask", None)
        opn = getattr(m, "upper_open", None)
        mag = np.ones(n, bool) if mag is None else mag
        opn = np.zeros(n, bool) if opn is None else opn
        return cls(xl, xu, im, tx, np.asarray(mag, bool), np.asarray(opn, bool),
                   getattr(m, "scale", None), float(getattr(m, "w_img", 1.0)),
                   float(getattr(m, "w_txt", 1.0)))

    @property
    def n_var(self) -> int:
        return len(self.xl)

    @property
    def blocks(self) -> list[tuple[str, slice]]:
        """Non-empty blocks in genotype order."""
        out = []
        for name, s in ((IMAGE, self.image_slice), (TEXT, self.text_slice)):
            if s.stop > s.start:
                out.append((name, s))
        return out

    def block(self, name: str) -> slice:
        return self.image_slice if name == IMAGE else self.text_slice

    def zero(self) -> NDArray[np.float64]:
        return np.zeros(self.n_var)

    def sanitize(self, x: NDArray) -> NDArray[np.float64]:
        """Clip to the box; open upper bounds stay strictly below xu."""
        x = np.clip(np.asarray(x, dtype=np.float64), self.xl, self.xu)
        if self.upper_open.any():
            top = np.nextafter(self.xu, -np.inf)
            x[..., self.upper_open] = np.minimum(x[..., self.upper_open], top[self.upper_open])
        return x

    def scale(self, g: NDArray, lam: float) -> NDArray[np.float64]:
        """Global scale: magnitude genes times lam (manipulator's definition if given)."""
        if self.scale_fn is not None:
            return np.asarray(self.scale_fn(np.asarray(g, float), float(lam)), dtype=np.float64)
        out = np.array(g, dtype=np.float64, copy=True)
        out[..., self.magnitude_mask] *= lam
        return out

    def scale_block(self, g: NDArray, lam: float, name: str) -> NDArray[np.float64]:
        """Scale one block only; the other block is left as it is."""
        s = self.block(name)
        out = np.array(g, dtype=np.float64, copy=True)
        out[..., s] = self.scale(g, lam)[..., s]
        return out

    def block_magnitude(self, g: NDArray, name: str) -> NDArray[np.float64] | float:
        """Weighted RMS of the block: w_img * RMS(c_img), w_txt * RMS(c_txt)."""
        g = np.asarray(g, dtype=np.float64)
        s = self.block(name)
        if s.stop <= s.start:
            return np.zeros(g.shape[:-1]) if g.ndim > 1 else 0.0
        mask = self.magnitude_mask[s]
        v = g[..., s][..., mask]
        if v.shape[-1] == 0:
            return np.zeros(g.shape[:-1]) if g.ndim > 1 else 0.0
        return (self.w_img if name == IMAGE else self.w_txt) * np.sqrt(np.mean(v ** 2, axis=-1))

    def magnitude(self, g: NDArray) -> NDArray[np.float64] | float:
        """L2 norm of the weighted block magnitudes."""
        parts = [self.block_magnitude(g, b) for b, _ in self.blocks]
        if not parts:
            return 0.0
        return np.sqrt(sum(np.asarray(p) ** 2 for p in parts))
