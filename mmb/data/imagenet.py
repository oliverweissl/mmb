"""ImageNet data loading utilities."""

from __future__ import annotations

import json
import logging
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path

from PIL import Image
from datasets import load_dataset
from tqdm import tqdm

logger = logging.getLogger(__name__)

IMAGENET_LABELS_URL = (
    "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels"
    "/master/imagenet-simple-labels.json"
)

_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "imagenet"


@dataclass(frozen=True)
class ImageSample:
    """A single ImageNet validation image with its class metadata."""

    image: Image.Image
    class_idx: int
    class_name: str


class ImageNetCache:
    """Multi-location ImageNet image cache."""

    def __init__(self, dirs: Sequence[Path] = ()) -> None:
        resolved = list(dirs) if dirs else [Path(".cache") / "imagenet"]
        self._primary = resolved[0]
        self._fallbacks = tuple(resolved[1:])
        self._index: dict[str, list[Path]] = self._scan()
        active = [d for d in self._fallbacks if d.exists()]
        if active:
            logger.info(
                "ImageNet cache fallbacks: %s",
                ", ".join(str(d) for d in active),
            )


    @staticmethod
    def _safe_name(category: str) -> str:
        return category.replace(" ", "_").lower()

    def _scan(self) -> dict[str, list[Path]]:
        """Scan all cache dirs once; build safe_name → sorted paths index."""
        index: dict[str, list[Path]] = {}
        for d in (self._primary, *self._fallbacks):
            images_root = d / "category_images"
            if not images_root.exists():
                continue
            for cat_dir in sorted(images_root.iterdir()):
                if not cat_dir.is_dir():
                    continue
                safe = cat_dir.name
                seen = {p.name for p in index.get(safe, [])}
                for p in sorted(cat_dir.glob("*.png")):
                    if p.name.startswith("._"):
                        continue
                    if p.name not in seen:
                        seen.add(p.name)
                        index.setdefault(safe, []).append(p)
        for paths in index.values():
            paths.sort(key=lambda p: p.name)
        return index

    def _cached(self, category: str) -> list[Path]:
        """Return the *live* list for *category* (creates one if absent)."""
        safe = self._safe_name(category)
        if safe not in self._index:
            self._index[safe] = []
        return self._index[safe]


    def labels(self) -> list[str]:
        """Load the 1000 ImageNet class labels (download once to primary)."""
        for d in (self._primary, *self._fallbacks):
            f = d / "imagenet_labels.json"
            if f.exists():
                return json.loads(f.read_text())
        self._primary.mkdir(parents=True, exist_ok=True)
        dest = self._primary / "imagenet_labels.json"
        urllib.request.urlretrieve(IMAGENET_LABELS_URL, dest)
        return json.loads(dest.read_text())


    def _save_image(
        self, category: str, image: Image.Image, index: int,
    ) -> Path:
        """Save *image* to the primary cache under *category*."""
        cat_dir = self._primary / "category_images" / self._safe_name(category)
        cat_dir.mkdir(parents=True, exist_ok=True)
        path = cat_dir / f"{index:05d}.png"
        image.save(path)
        return path


    def load_samples(
        self,
        categories: list[str],
        n_per_class: int,
    ) -> list[ImageSample]:
        """Load ImageNet validation images by category, with caching."""
        labels = self.labels()
        if not categories:
            categories = labels
        cat_to_idx = {cat: labels.index(cat) for cat in categories}
        cached = {cat: self._cached(cat) for cat in categories}
        need = {
            cat: n_per_class - len(paths)
            for cat, paths in cached.items()
            if len(paths) < n_per_class
        }

        if need:
            total_cached = sum(len(v) for v in cached.values())
            total_needed = sum(need.values())
            n_dirs = 1 + sum(1 for d in self._fallbacks if d.exists())
            logger.info(
                f"Cache has {total_cached} images across {n_dirs} dir(s). "
                f"Need {total_needed} more across {len(need)} categories. "
                f"Streaming ImageNet..."
            )
            self._stream_and_cache(labels, need, cached)
        else:
            logger.info(
                f"Cache hit: all {len(categories)} categories have "
                f">= {n_per_class} images."
            )

        return [
            ImageSample(
                image=Image.open(p).convert("RGB"),
                class_idx=cat_to_idx[cat],
                class_name=cat,
            )
            for cat in categories
            for p in cached[cat][:n_per_class]
        ]

    def _stream_and_cache(
        self,
        labels: list[str],
        need: dict[str, int],
        cached: dict[str, list[Path]],
    ) -> None:
        """Stream ImageNet val and cache missing images to the primary dir."""
        cat_indices = {labels.index(cat): cat for cat in need}
        remaining = dict(need)

        repo = os.environ.get("MMB_IMAGENET_REPO", "ILSVRC/imagenet-1k")
        local = os.environ.get("MMB_IMAGENET_DIR")
        if local:
            ds = load_dataset(
                "parquet", data_files=str(Path(local) / "data" / "validation-*.parquet"),
                split="train", streaming=True,
            )
        else:
            ds = load_dataset(repo, split="validation", streaming=True)

        for sample in tqdm(ds, desc="Streaming ImageNet val", total=50_000):
            label_idx = sample["label"]
            if label_idx not in cat_indices:
                continue

            cat = cat_indices[label_idx]
            if remaining[cat] <= 0:
                continue

            image = sample["image"].convert("RGB")
            next_idx = len(cached[cat])
            path = self._save_image(cat, image, next_idx)
            cached[cat].append(path)
            remaining[cat] -= 1

            if all(v <= 0 for v in remaining.values()):
                break


def load_samples(
    categories: list[str],
    n_per_class: int,
    cache_dir: Path = _DEFAULT_CACHE_DIR,
) -> list[ImageSample]:
    """Load samples using a single cache directory."""
    return ImageNetCache(dirs=[cache_dir]).load_samples(categories, n_per_class)


