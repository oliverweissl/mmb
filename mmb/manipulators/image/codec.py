"""VQGAN codec"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from PIL import Image
from torchvision.transforms import functional as TF

from mmb import distlock

from .types import CodeGrid


class VQGANCodec:
    """Encode/decode images through a pretrained VQGAN."""

    __slots__ = (
        "_model",
        "_device",
        "_resolution",
        "_codebook",
        "_n_codes",
        "_embed_dim",
        "_grid_size",
    )

    def __init__(
        self,
        model: nn.Module,
        device: str | torch.device = "cpu",
        resolution: int = 256,
    ) -> None:
        self._device = torch.device(device)
        self._resolution = resolution
        self._model = model.eval().to(self._device)

        weight = model.quantize.embedding.weight
        self._codebook: NDArray[np.float32] = (
            weight.detach().cpu().numpy().copy()
        )
        self._n_codes, self._embed_dim = self._codebook.shape

        self._grid_size = self._probe_grid_size()

    def _probe_grid_size(self) -> tuple[int, int]:
        """Run one encode on a zero image to learn the spatial grid shape."""
        r = self._resolution
        dummy = torch.zeros(1, 3, r, r, device=self._device)
        with torch.no_grad():
            _, _, (_, _, indices) = self._model.encode(2.0 * dummy - 1.0)
        n = indices.numel()
        side = int(n**0.5)
        if side * side != n:
            raise ValueError(
                f"Expected square grid, got {n} tokens "
                f"(sqrt ≈ {n**0.5:.2f})"
            )
        return (side, side)


    @property
    def codebook(self) -> NDArray[np.float32]:
        """(n_codes, embed_dim) codebook matrix. Read-only view."""
        view = self._codebook.view()
        view.flags.writeable = False
        return view

    @property
    def n_codes(self) -> int:
        return self._n_codes

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def grid_size(self) -> tuple[int, int]:
        """Spatial dimensions of the code grid, e.g. (16, 16)."""
        return self._grid_size

    @property
    def resolution(self) -> int:
        """Pixel resolution the codec operates at (square)."""
        return self._resolution


    def preprocess(self, image: Image.Image) -> Image.Image:
        """Resize and center-crop to the codec's resolution."""
        img = image.convert("RGB")
        img = TF.resize(
            img,
            self._resolution,
            interpolation=TF.InterpolationMode.LANCZOS,
            antialias=True,
        )
        return TF.center_crop(img, [self._resolution, self._resolution])

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        """PIL image → VQGAN input tensor [1, 3, H, W] in [-1, 1]."""
        img = self.preprocess(image)
        t = TF.to_tensor(img)  # [3, H, W] in [0, 1]
        t = 2.0 * t - 1.0  # → [-1, 1]
        return t.unsqueeze(0).to(self._device)

    def _postprocess(self, tensor: torch.Tensor) -> Image.Image:
        """VQGAN output tensor [1, 3, H, W] in [-1, 1] → PIL image."""
        t = tensor.squeeze(0).clamp(-1.0, 1.0)
        t = (t + 1.0) / 2.0  # → [0, 1]
        return TF.to_pil_image(t.cpu())


    def encode(self, image: Image.Image) -> CodeGrid:
        """Encode a PIL image to a discrete code grid."""
        x = self._preprocess(image)
        with distlock.lock(str(self._device)), torch.no_grad():
            _, _, (_, _, indices) = self._model.encode(x)
        h, w = self._grid_size
        grid = indices.cpu().numpy().reshape(h, w).astype(np.int64)
        return CodeGrid(grid)

    def decode(self, grid: CodeGrid) -> Image.Image:
        """Decode a code grid back to a PIL image."""
        return self.decode_batch([grid])[0]

    def decode_batch(
        self, grids: list[CodeGrid], chunk_size: int = 32,
    ) -> list[Image.Image]:
        """Decode N code grids in batched VQGAN forwards."""
        if not grids:
            return []
        h, w = self._grid_size
        out: list[Image.Image] = []
        for start in range(0, len(grids), chunk_size):
            sub = grids[start:start + chunk_size]
            n = len(sub)
            flat = np.stack(
                [g.indices.ravel() for g in sub], axis=0,
            ).reshape(-1)
            with distlock.lock(str(self._device)), torch.no_grad():
                indices = torch.from_numpy(flat).long().to(self._device)
                shape = (n, h, w, self._embed_dim)
                z_q = self._model.quantize.get_codebook_entry(indices, shape)
                x = self._model.decode(z_q)  # (n, 3, H, W) in [-1, 1]
                x = x.clamp(-1.0, 1.0).add(1.0).mul(0.5).cpu()
            out.extend(TF.to_pil_image(x[i]) for i in range(n))
        return out
