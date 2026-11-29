"""Process-local device mutex."""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager, nullcontext
from typing import Iterator

logger = logging.getLogger(__name__)


_LOCKS: dict[str, threading.Lock] = {}
_REGISTRY_LOCK = threading.Lock()
_ENABLED = False


def configure(enable: bool) -> None:
    """Toggle device locking process-wide."""
    global _ENABLED
    _ENABLED = bool(enable)


def _get_lock(device: str) -> threading.Lock:
    held = _LOCKS.get(device)
    if held is not None:
        return held
    with _REGISTRY_LOCK:
        held = _LOCKS.get(device)
        if held is None:
            held = threading.Lock()
            _LOCKS[device] = held
        return held


@contextmanager
def lock(device: str) -> Iterator[None]:
    """Acquire the mutex for *device* for the duration of the ``with`` block."""
    if not _ENABLED:
        with nullcontext():
            yield
        return
    held = _get_lock(device)
    held.acquire()
    try:
        yield
    finally:
        held.release()
