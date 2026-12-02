"""An in-process transformers model with its own prefix KV cache.

This is the backend the CPU demo runs on. It keeps a :class:`PrefixStore` of
per-layer key/value tensors, prefills in chunks, and lets a real request
preempt a warm-up at the next chunk boundary. Reusing cached KV is exact: the
logits after a cache hit equal the logits of a full recompute (see
``tests/test_local_backend.py``).

For real deployments use :class:`~warmswitch.backends.openai_compat.OpenAICompatBackend`
in front of vLLM or SGLang, which have their own prefix caches.
"""

from __future__ import annotations

import inspect
import threading
import time
from typing import Any

from ..kvstore import PrefixStore
from ..prefix import ModelFormat, stable_prefix
from ..types import GenerationResult, Message, WarmReport
from .base import Backend, OnToken, ShouldStop, WarmTarget

PRESETS: dict[str, dict[str, int]] = {
    # name: hidden, layers, heads, kv heads, intermediate
    "tiny": dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, intermediate_size=128),
    "small": dict(hidden_size=256, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, intermediate_size=688),
    "base": dict(hidden_size=512, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=4, intermediate_size=1376),
    "large": dict(hidden_size=768, num_hidden_layers=12, num_attention_heads=12, num_key_value_heads=4, intermediate_size=2048),
}


def random_model(preset: str, vocab_size: int, seed: int = 0, max_positions: int = 16384):
    """A Llama-architecture model with random weights ("stand-in weights").

    Latency depends on shapes, not on weight values, so these give honest
    prefill/decode timings for their size. Their output text is noise.
    """
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab_size, max_position_embeddings=max_positions, **PRESETS[preset])
    return LlamaForCausalLM(cfg).eval()


class LocalBackend(Backend):
    supports_warm_token_limit = True

    def __init__(self, name: str, model: Any, fmt: ModelFormat, kv_budget_bytes: int = 2 << 30, chunk_size: int = 256):
        import torch

        super().__init__()
        self.name = name
        self.model = model
        self.fmt = fmt
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        cfg = model.config
        head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        kv_heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
        dtype_size = torch.finfo(next(model.parameters()).dtype).bits // 8
        self.bytes_per_token = 2 * cfg.num_hidden_layers * kv_heads * head_dim * dtype_size
        self.store = PrefixStore(kv_budget_bytes, self.bytes_per_token)
        self._lock = threading.Lock()
        self._waiting = 0  # serving requests waiting for the lock
        self._epoch = 0  # bumped by every serving request; a warm-up stops when it changes
        self._wlock = threading.Lock()
        params = inspect.signature(model.forward).parameters
        self._cache_kw = "cache" if "cache" in params and "past_key_values" not in params else "past_key_values"
        self.prefilled = {"serve": 0, "warm": 0}

    # -- KV plumbing -----------------------------------------------------------
    def _to_cache(self, kv):
        from transformers import DynamicCache

        cache = DynamicCache()
        if kv is not None:
            for i, (k, v) in enumerate(kv):
                cache.update(k, v, i)
        return cache

    @staticmethod
    def _from_cache(cache) -> list:
        if hasattr(cache, "layers"):
            return [(layer.keys, layer.values) for layer in cache.layers]
        return list(zip(cache.key_cache, cache.value_cache))  # older transformers

    @staticmethod
    def _slice(kv, n: int):
        return [(k[:, :, :n], v[:, :, :n]) for k, v in kv]

    def _forward(self, ids: list[int], kv):
        import torch

        cache = self._to_cache(kv)
        x = torch.tensor([ids], dtype=torch.long, device=self.model.get_input_embeddings().weight.device)
        with torch.inference_mode():
            out = self.model(input_ids=x, use_cache=True, **{self._cache_kw: cache})
        returned = getattr(out, self._cache_kw, None)
        state = self._from_cache(cache if returned is None else returned)
        expected = len(ids) + (kv[0][0].shape[-2] if kv else 0)
        if len(state) != self.model.config.num_hidden_layers or any(
            k is None or v is None or k.shape[-2] != expected or v.shape[-2] != expected for k, v in state
        ):
            raise ValueError("LocalBackend requires a full-length per-layer KV cache")
        return out.logits[0, -1], state

    def _start(self, ids: list[int], hit: bool) -> tuple[int, Any]:
        entry, n = self.store.lookup(ids, hit=hit)
        if entry is None or n == 0:
            return 0, None
        return n, self._slice(entry.payload, n)

    # -- Backend API -------------------------------------------------------------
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
        ids = list(target.payload)
        t0 = time.perf_counter()
        epoch = self._epoch
        start, kv = self._start(ids, hit=False)
        pos = start
        limit = target.end_position(start)
        while pos < limit:
            if should_stop() or self._waiting or self._epoch != epoch:
                break
            if time_budget_s is not None and time.perf_counter() - t0 >= time_budget_s:
                break
            end = min(pos + self.chunk_size, limit)
            with self._lock:
                if should_stop() or self._waiting or self._epoch != epoch:
                    break
                _, kv = self._forward(ids[pos:end], kv)
                self.store.insert(ids[:end], kv, "warm")
                self.prefilled["warm"] += end - pos
                pos = end
        return WarmReport(self.name, len(ids), start, pos - start, time.perf_counter() - t0, pos >= len(ids))

    def generate(self, messages: list[Message], max_tokens: int, on_token: OnToken | None = None) -> GenerationResult:
        import torch

        t0 = time.perf_counter()
        ids = self.fmt.encode(messages, add_generation_prompt=True)
        with self._wlock:
            self._waiting += 1
            self._epoch += 1
        self._lock.acquire()
        with self._wlock:
            self._waiting -= 1
        try:
            n, kv = self._start(ids, hit=True)
            n = min(n, len(ids) - 1)  # need logits of the last prompt token
            if kv is not None:
                kv = self._slice(kv, n)
            pos, logits = n, None
            while pos < len(ids):  # chunked prefill keeps peak memory flat
                end = min(pos + self.chunk_size, len(ids))
                logits, kv = self._forward(ids[pos:end], kv)
                pos = end
            self.prefilled["serve"] += len(ids) - n
            self.store.insert(ids, kv, "serve")
            out: list[int] = [int(torch.argmax(logits))]
            ttft = time.perf_counter() - t0
            if on_token:
                on_token(self.fmt.tokenizer.decode(out[-1:]))
            for _ in range(max_tokens - 1):
                logits, kv = self._forward(out[-1:], kv)
                out.append(int(torch.argmax(logits)))
                if on_token:
                    on_token(self.fmt.tokenizer.decode(out[-1:]))
        finally:
            self._lock.release()
        total = time.perf_counter() - t0
        text = self.fmt.tokenizer.decode(out)
        return GenerationResult(self.name, text, len(ids), n, len(out), ttft, total, "length")

    def first_token_logits(self, messages: list[Message], use_cache: bool):
        """Logits for the first generated token, with or without the prefix
        cache. Used to check that cache hits are exact."""
        ids = self.fmt.encode(messages, add_generation_prompt=True)
        with self._lock:
            n, kv = self._start(ids, hit=False) if use_cache else (0, None)
            n = min(n, len(ids) - 1)
            if kv is not None:
                kv = self._slice(kv, n)
            logits, _ = self._forward(ids[n:], kv)
        return logits, n

    def stats(self) -> dict:
        return {
            "prefilled_tokens": dict(self.prefilled),
            "store_entries": len(self.store),
            "store_bytes": self.store.used_bytes,
            "bytes_per_token": self.bytes_per_token,
        }
