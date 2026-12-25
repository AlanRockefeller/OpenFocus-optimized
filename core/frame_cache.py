"""Byte-bounded caches of decoded frame pixels, shared by every reader in the process."""

from __future__ import annotations

import threading
from collections import OrderedDict

from utils.logging_setup import get_logger

logger = get_logger("core.source_frames")


class FrameCache:
    """Strong references to decoded pixels, bounded by actual array bytes."""

    def __init__(self, max_bytes=None):
        self.max_bytes = 256 * 1024 ** 2 if max_bytes is None else max(0, int(max_bytes))
        self._last_adapted_max = self.max_bytes if max_bytes is None else None
        self.bytes, self._items, self._lock = 0, OrderedDict(), threading.RLock()

    def adapt_to_memory(self, snapshot=None) -> int:
        """Scale cache capacity to free RAM unless externally pinned."""
        if self._last_adapted_max != self.max_bytes:
            return self.max_bytes
        try:
            from core import resource_policy as policy
            snap = snapshot or policy.probe_memory()
            if not getattr(snap, 'ram_known', False):
                return self.max_bytes
            budget = policy.ram_budget(snap)
        except Exception:
            logger.debug('cache budget adaptation failed', exc_info=True)
            return self.max_bytes
        target = min(1024 * 1024 ** 2, max(min(64 * 1024 ** 2, budget // 2), budget // 5))
        with self._lock:
            if self._last_adapted_max == self.max_bytes:
                self.max_bytes = self._last_adapted_max = target
                self.make_room(0)
            return self.max_bytes

    def get(self, key):
        with self._lock:
            if (image := self._items.pop(key, None)) is not None:
                self._items[key] = image
                logger.debug('source cache hit bytes=%d entries=%d', self.bytes, len(self._items))
            return image

    def make_room(self, size):
        """Drop old cache owners before allocation; live consumers keep their views."""
        with self._lock:
            while self._items and self.bytes + size > self.max_bytes:
                _, removed = self._items.popitem(last=False)
                self.bytes -= removed.nbytes
                logger.debug('source cache eviction bytes=%d released=%d', self.bytes, removed.nbytes)

    def put(self, key, image, *, should_cancel=None, still_valid=None) -> bool:
        """Keep ``image`` under ``key`` if it fits, and return whether it was kept.

        With ``still_valid``, keep it only if that returns true when checked
        under the lock, so a ``clear()`` that follows a change it detects
        cannot come between the check and the store.
        """
        from core.source_frames import _check_resolution_cancel
        with self._lock:
            _check_resolution_cancel(should_cancel)
            if still_valid is not None and not still_valid():
                return False
            if (previous := self._items.pop(key, None)) is not None:
                self.bytes -= previous.nbytes
            self.make_room(image.nbytes)
            if kept := image.nbytes <= self.max_bytes:
                self._items[key] = image
                self.bytes += image.nbytes
            logger.debug('source cache fill bytes=%d budget=%d', self.bytes, self.max_bytes)
            return kept

    def clear(self):
        with self._lock:
            self._items.clear()
            self.bytes = 0

    def discard(self, key, owner=None):
        """Drop one entry, if present; live consumers keep their views.

        With ``owner``, a weak reference to the pixels a reader stored, drop the
        entry only while it still holds those pixels, not a later replacement.
        """
        with self._lock:
            if owner is not None and self._items.get(key) is not owner():
                return
            if (removed := self._items.pop(key, None)) is not None:
                self.bytes -= removed.nbytes

    def restore_capacity(self, max_bytes) -> None:
        """Return an adaptive cache to an earlier capacity; a pinned capacity is kept."""
        with self._lock:
            if self._last_adapted_max == self.max_bytes:
                self.max_bytes = self._last_adapted_max = max(0, int(max_bytes))
                self.make_room(0)
