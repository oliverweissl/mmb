"""Taxonomy-abstraction helpers for the roster seed pipeline."""

from __future__ import annotations

from typing import Iterable

from mmb.data.taxonomy import N_LEVELS, cluster_of, path_of


def validate_class_list(class_list: Iterable[str]) -> None:
    """Verify every class has a complete L0/L1/L2 path."""
    bad_unknown: list[str] = []
    bad_short: list[tuple[str, tuple[str, ...]]] = []
    for name in class_list:
        try:
            p = path_of(name)
        except KeyError:
            bad_unknown.append(name)
            continue
        if len(p) < N_LEVELS:
            bad_short.append((name, p))
    if not bad_unknown and not bad_short:
        return
    parts: list[str] = []
    if bad_unknown:
        parts.append(
            f"unknown to taxonomy: {bad_unknown!r}"
        )
    if bad_short:
        msgs = [f"{n!r} has only path {list(p)} (need {N_LEVELS} levels)"
                for n, p in bad_short]
        parts.append("incomplete taxonomy paths: " + "; ".join(msgs))
    raise ValueError(
        "Roster class_list validation failed — "
        + " | ".join(parts)
    )


def resolve_label(class_concrete: str, level: int) -> str:
    """Return the cluster label of *class_concrete* at *level*."""
    if level == -1:
        return class_concrete
    label = cluster_of(class_concrete, level=level)
    if label is None:
        raise ValueError(
            f"class {class_concrete!r} has no label at level {level}; "
            "validate_class_list should have caught this earlier."
        )
    return label


__all__ = ["resolve_label", "validate_class_list"]
