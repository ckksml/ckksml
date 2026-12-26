"""A cache of encoded plaintexts, bounded in bytes and evicting the least recently used entry.

Programs multiply by the same model constants for every group of samples, so encoding each constant once per level
saves most of the encoding work. An encoded plaintext is as large as half a ciphertext (N x primes x 8 bytes, 20 MB
at N = 2^15 and depth 74), so the cache is bounded by memory, not by a number of entries. The bound is
``CKKSML_PLAINTEXT_CACHE_MB`` when set, otherwise 1 GiB or 1/16 of the physical memory, whichever is smaller.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Hashable
from typing import Any

from ...common.memory import physical_memory_bytes

DEFAULT_MAX_BYTES = 1 << 30


def default_max_bytes() -> int:
    env = os.environ.get("CKKSML_PLAINTEXT_CACHE_MB")
    if env:
        return max(0, int(float(env) * (1 << 20)))
    total = physical_memory_bytes()
    return DEFAULT_MAX_BYTES if total is None else min(DEFAULT_MAX_BYTES, total // 16)


class PlaintextCache:
    """Maps a key to an encoded plaintext. ``owner``, when given, is the object the key was made from (a numpy
    array keyed by its id): an entry is returned only while it is still that object, since ids are reused."""

    def __init__(self, max_bytes: int | None = None):
        self.max_bytes = default_max_bytes() if max_bytes is None else int(max_bytes)
        self.nbytes = 0
        self._entries: OrderedDict[Hashable, tuple[Any, Any, int]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: Hashable, owner: Any = None) -> Any:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or (owner is not None and entry[0] is not owner):
                return None
            self._entries.move_to_end(key)
            return entry[1]

    def put(self, key: Hashable, plaintext: Any, nbytes: int, owner: Any = None) -> None:
        if nbytes > self.max_bytes:
            return
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self.nbytes -= old[2]
            while self._entries and self.nbytes + nbytes > self.max_bytes:
                _, (_, _, size) = self._entries.popitem(last=False)
                self.nbytes -= size
            self._entries[key] = (owner, plaintext, nbytes)
            self.nbytes += nbytes

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.nbytes = 0
