"""ImageNet-1k class clusters (data in imagenet_class_mapping.json)."""
import json
from pathlib import Path

_D = json.loads((Path(__file__).with_suffix(".json")).read_text())
CANONICAL_L2: tuple[str, ...] = tuple(_D["CANONICAL_L2"])
imagenet_clusters: dict[str, list[str]] = _D["imagenet_clusters"]
