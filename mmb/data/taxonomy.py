"""Query API over the curated ImageNet-1k class taxonomy."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterator

from .imagenet_class_mapping import imagenet_clusters

N_LEVELS = 3

_level_index: dict[int, dict[str, list[str]]] | None = None


def _build_level_index() -> dict[int, dict[str, list[str]]]:
    """Invert the mapping into level → cluster → members."""
    index: dict[int, dict[str, list[str]]] = {
        lvl: defaultdict(list) for lvl in range(N_LEVELS)
    }
    for cls_name, path in imagenet_clusters.items():
        for lvl, label in enumerate(path):
            index[lvl][label].append(cls_name)
    return {lvl: dict(d) for lvl, d in index.items()}


def _ensure_index() -> dict[int, dict[str, list[str]]]:
    global _level_index
    if _level_index is None:
        _level_index = _build_level_index()
    return _level_index


def cluster_of(class_name: str, level: int = 0) -> str | None:
    """Cluster label of ``class_name`` at ``level`` (0 = finest, 2 = super-cat)."""
    if level < 0 or level >= N_LEVELS:
        raise ValueError(f"level must be in [0, {N_LEVELS}); got {level}")
    path = imagenet_clusters.get(class_name)
    if path is None:
        raise KeyError(f"unknown class {class_name!r}")
    return path[level] if level < len(path) else None


def path_of(class_name: str) -> tuple[str, ...]:
    """Full cluster path for a class, tuple of length 1-3."""
    path = imagenet_clusters.get(class_name)
    if path is None:
        raise KeyError(f"unknown class {class_name!r}")
    return tuple(path)


def siblings(class_name: str, level: int = 0) -> list[str]:
    """Classes sharing the same cluster as ``class_name`` at ``level``."""
    label = cluster_of(class_name, level=level)
    if label is None:
        return []
    members = _ensure_index()[level].get(label, [])
    return [m for m in members if m != class_name]


def common_ancestor_level(a: str, b: str) -> int | None:
    """Smallest level at which ``a`` and ``b`` share a cluster label."""
    path_a = imagenet_clusters.get(a)
    path_b = imagenet_clusters.get(b)
    if path_a is None:
        raise KeyError(f"unknown class {a!r}")
    if path_b is None:
        raise KeyError(f"unknown class {b!r}")

    for lvl in range(min(len(path_a), len(path_b))):
        if path_a[lvl] == path_b[lvl]:
            return lvl
    return None


def pair_bucket(a: str, b: str) -> str:
    """Human-readable bucket label for a pair."""
    lvl = common_ancestor_level(a, b)
    if lvl is None:
        return "cross"
    if lvl == 0:
        return "same_L0"
    if lvl == 1:
        return "same_L1"
    return "same_L2"


def members(cluster_label: str, level: int) -> list[str]:
    """All classes in ``cluster_label`` at ``level``."""
    if level < 0 or level >= N_LEVELS:
        raise ValueError(f"level must be in [0, {N_LEVELS}); got {level}")
    return list(_ensure_index()[level].get(cluster_label, []))


def cluster_labels(level: int) -> list[str]:
    """All cluster labels present at ``level``."""
    if level < 0 or level >= N_LEVELS:
        raise ValueError(f"level must be in [0, {N_LEVELS}); got {level}")
    return sorted(_ensure_index()[level].keys())


def cluster_sizes(level: int) -> dict[str, int]:
    """Cluster-size histogram at ``level`` (label → member count)."""
    if level < 0 or level >= N_LEVELS:
        raise ValueError(f"level must be in [0, {N_LEVELS}); got {level}")
    return {k: len(v) for k, v in _ensure_index()[level].items()}


def pairs_within(cluster_label: str, level: int) -> Iterator[tuple[str, str]]:
    """All unordered pairs of class names within a cluster."""
    ms = members(cluster_label, level)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            yield ms[i], ms[j]


def coverage_report() -> dict[str, object]:
    """Quick summary of the taxonomy for sanity checks."""
    idx = _ensure_index()
    depths = Counter(len(p) for p in imagenet_clusters.values())
    top_lvl2 = Counter()
    for p in imagenet_clusters.values():
        if len(p) >= 3:
            top_lvl2[p[2]] += 1
    return {
        "n_classes": len(imagenet_clusters),
        "depth_distribution": dict(depths),
        "n_labels_L0": len(idx[0]),
        "n_labels_L1": len(idx[1]),
        "n_labels_L2": len(idx[2]),
        "L2_histogram": dict(top_lvl2.most_common()),
    }


__all__ = [
    "N_LEVELS",
    "cluster_of",
    "cluster_sizes",
    "cluster_labels",
    "common_ancestor_level",
    "coverage_report",
    "members",
    "pair_bucket",
    "pairs_within",
    "path_of",
    "siblings",
]
