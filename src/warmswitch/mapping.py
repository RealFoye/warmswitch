"""Optional cross-model KV mapping ("mapped switch").

Translating one model's KV cache into another's (DroidSpeak, C2C, ridge
mappings between same-family sizes, vllm-cross-model-kv, ...) is an active
research area with its own open-source code. warmswitch does not implement a
mapping. It defines the plug-in point and a quality gate: a mapper reports the
retention it measured offline for a (source, target) pair, and the decider
only considers a mapped switch when that retention is at or above
``min_retention``. Below it, the request falls back to a warm or cold switch.
"""

from __future__ import annotations

from typing import Protocol

from .backends.base import Backend
from .types import Message


class KVMapper(Protocol):
    def retention(self, source: str, target: str) -> float | None:
        """Measured task-quality retention for this pair, or None if unsupported."""

    def estimate(self, source: Backend, target: Backend, messages: list[Message]) -> tuple[float, int]:
        """(seconds to map, tokens the target must still prefill afterwards)."""

    def apply(self, source: Backend, target: Backend, messages: list[Message]) -> None:
        """Write mapped KV into ``target``'s cache for ``messages``."""


class RetentionGate:
    def __init__(self, mapper: KVMapper, min_retention: float = 0.97):
        self.mapper = mapper
        self.min_retention = min_retention

    def candidate(self, source: Backend, target: Backend, messages: list[Message]) -> tuple[float, float, int] | None:
        r = self.mapper.retention(source.name, target.name)
        if r is None or r < self.min_retention:
            return None
        seconds, rest = self.mapper.estimate(source, target, messages)
        return r, seconds, rest


class TableMapper:
    """A stand-in mapper for tests and simulations: retention and speed come
    from a table, and ``apply`` marks the target's prompt as cached."""

    def __init__(self, retention: dict[tuple[str, str], float], seconds_per_token: float = 1e-5):
        self.table = retention
        self.seconds_per_token = seconds_per_token
        self.applied: list[tuple[str, str]] = []

    def retention(self, source: str, target: str) -> float | None:
        return self.table.get((source, target))

    def estimate(self, source: Backend, target: Backend, messages: list[Message]) -> tuple[float, int]:
        total, cached = source.prompt_len(messages)
        return cached * self.seconds_per_token, max(target.prompt_len(messages)[0] - cached, 1)

    def apply(self, source: Backend, target: Backend, messages: list[Message]) -> None:
        self.applied.append((source.name, target.name))
        if hasattr(target, "store"):
            ids = target.fmt.encode(messages, add_generation_prompt=True)
            _, src_cached = source.prompt_len(messages)
            n = min(src_cached, len(ids) - 1)
            target.store.insert(ids[:n], None, "mapped")
