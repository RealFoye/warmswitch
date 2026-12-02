"""A prefix-indexed store of cached prompt state with a byte budget.

Entries map a token sequence to an opaque payload (KV tensors for the local
backend, nothing for the simulator). Lookup returns the entry sharing the
longest prefix with the query; the caller may use that many tokens of it.
Eviction is least-recently-used; entries that are a prefix of a newer entry
are dropped because the newer one covers them.
"""

from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .prefix import lcp


@dataclass(eq=False)
class Entry:
    tokens: np.ndarray
    payload: Any
    nbytes: int
    origin: str  # "serve" or "warm"
    last_used: int = 0
    hits: int = 0
    id: int = field(default_factory=itertools.count().__next__)


class PrefixStore:
    def __init__(self, budget_bytes: int, bytes_per_token: int):
        self.budget_bytes = int(budget_bytes)
        self.bytes_per_token = int(bytes_per_token)
        self._entries: list[Entry] = []
        self._clock = itertools.count(1)
        self._lock = threading.RLock()
        self.evicted_tokens = 0
        self.evicted_warm_unused_tokens = 0

    @property
    def used_bytes(self) -> int:
        return sum(e.nbytes for e in self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, tokens: Sequence[int], touch: bool = True, hit: bool = False) -> tuple[Entry | None, int]:
        with self._lock:
            best, best_n = None, 0
            for e in self._entries:
                n = lcp(e.tokens, tokens)
                if n > best_n:
                    best, best_n = e, n
            if best is not None and touch:
                best.last_used = next(self._clock)
            if best is not None and hit:
                best.hits += 1
            return best, best_n

    def insert(self, tokens: Sequence[int], payload: Any, origin: str) -> Entry:
        arr = np.asarray(tokens, dtype=np.int64)
        e = Entry(arr, payload, len(arr) * self.bytes_per_token, origin, next(self._clock))
        with self._lock:
            if e.nbytes > self.budget_bytes:
                return e  # A single oversized request must not flush the cache.
            # Drop entries fully covered by the new one.
            self._entries = [x for x in self._entries if not (len(x.tokens) <= len(arr) and lcp(x.tokens, arr) == len(x.tokens))]
            self._entries.append(e)
            self._evict(protect=e)
        return e

    def _evict(self, protect: Entry) -> None:
        while self.used_bytes > self.budget_bytes and len(self._entries) > 1:
            victim = min((x for x in self._entries if x is not protect), key=lambda x: x.last_used)
            self._entries.remove(victim)
            self.evicted_tokens += len(victim.tokens)
            if victim.origin == "warm" and victim.hits == 0:
                self.evicted_warm_unused_tokens += len(victim.tokens)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
