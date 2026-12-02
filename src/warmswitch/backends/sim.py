"""A backend with a latency formula instead of a model.

Used by the unit tests and by the budget/predictor sweep in ``benchmarks``.
It has a real prefix store and real prefix alignment; only the forward pass
is replaced by ``a + b*n + c*n*ctx/1024`` seconds. Nothing it reports is a
measurement.
"""

from __future__ import annotations

import time

from ..kvstore import PrefixStore
from ..prefix import ModelFormat, stable_prefix
from ..templates import get_template
from ..tokenization import ByteTokenizer
from ..types import GenerationResult, Message, WarmReport
from .base import Backend, OnToken, ShouldStop, WarmTarget


class SimBackend(Backend):
    supports_warm_token_limit = True

    def __init__(
        self,
        name: str,
        fmt: ModelFormat | None = None,
        a: float = 0.01,
        b: float = 1e-4,
        c: float = 5e-6,
        decode_s: float = 0.02,
        chunk_size: int = 256,
        bytes_per_token: int = 1024,
        kv_budget_bytes: int = 1 << 30,
        realtime: bool = False,
    ):
        super().__init__()
        self.name = name
        self.fmt = fmt or ModelFormat(get_template("chatml"), ByteTokenizer())
        self.a, self.b, self.c, self.decode_s = a, b, c, decode_s
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        self.bytes_per_token = bytes_per_token
        self.store = PrefixStore(kv_budget_bytes, bytes_per_token)
        self.realtime = realtime
        self.prefilled = {"serve": 0, "warm": 0}

    def true_prefill_s(self, n_new: int, ctx: int) -> float:
        return self.a + self.b * n_new + self.c * n_new * ctx / 1024 if n_new > 0 else 0.0

    def warm_target(self, messages: list[Message]) -> WarmTarget:
        ids = stable_prefix(self.fmt, messages)
        return WarmTarget(self.name, len(ids), ids)

    def cached_len(self, target: WarmTarget) -> int:
        return self.store.lookup(target.payload, touch=False)[1]

    def prompt_len(self, messages: list[Message]) -> tuple[int, int]:
        ids = self.fmt.encode(messages, add_generation_prompt=True)
        n = self.store.lookup(ids, touch=False)[1]
        return len(ids), min(n, len(ids) - 1)

    def warm(self, target: WarmTarget, should_stop: ShouldStop, time_budget_s: float | None = None) -> WarmReport:
        ids = target.payload
        _, start = self.store.lookup(ids)
        pos, spent = start, 0.0
        limit = target.end_position(start)
        while pos < limit and not should_stop():
            end = min(pos + self.chunk_size, limit)
            dt = self.true_prefill_s(end - pos, end)
            if time_budget_s is not None and spent + dt > time_budget_s:
                break
            if self.realtime:
                time.sleep(dt)
            spent += dt
            self.prefilled["warm"] += end - pos
            pos = end
            self.store.insert(ids[:pos], None, "warm")
        return WarmReport(self.name, len(ids), start, pos - start, spent, pos >= len(ids))

    def generate(self, messages: list[Message], max_tokens: int, on_token: OnToken | None = None) -> GenerationResult:
        ids = self.fmt.encode(messages, add_generation_prompt=True)
        _, n = self.store.lookup(ids, hit=True)
        n = min(n, len(ids) - 1)
        new = len(ids) - n
        ttft = self.true_prefill_s(new, len(ids)) + self.decode_s
        total = ttft + max(max_tokens - 1, 0) * self.decode_s
        if self.realtime:
            time.sleep(total)
        self.prefilled["serve"] += new
        self.store.insert(ids, None, "serve")
        text = "ok"
        if on_token:
            on_token(text)
        return GenerationResult(self.name, text, len(ids), n, max_tokens, ttft, total)

    def stats(self) -> dict:
        return {"prefilled_tokens": dict(self.prefilled), "store_entries": len(self.store), "store_bytes": self.store.used_bytes}
