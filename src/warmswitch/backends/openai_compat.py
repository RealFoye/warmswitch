"""A backend in front of an OpenAI-compatible server with prefix caching
(vLLM ``--enable-prefix-caching``, SGLang's radix cache).

The gateway cannot see the server's tokens or cache, so this backend keeps a
ledger of message prefixes it has sent (served or warmed) with the prompt
token counts the server reported, and treats a matching message prefix as
cached. That is an estimate: the server may have evicted it. The ground truth
comes back with each response as ``usage.prompt_tokens_details.cached_tokens``
(vLLM needs ``--enable-prompt-tokens-details``), and the ledger is corrected
from it.

A warm-up is a request with ``max_tokens=1`` whose messages end with the last
assistant turn; ``warm_extra_body`` defaults to ``{"add_generation_prompt":
false}`` so the server renders the conversation without opening a new turn.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any

import httpx

from ..types import GenerationResult, Message, WarmReport
from .base import Backend, OnToken, ShouldStop, WarmTarget


def _chain(messages: list[Message]) -> list[str]:
    """Cumulative hashes: ``out[i]`` identifies ``messages[: i + 1]``."""
    h = hashlib.sha256()
    out = []
    for m in messages:
        h.update(json.dumps(m, sort_keys=True, ensure_ascii=False).encode())
        out.append(h.hexdigest()[:24])
    return out


class OpenAICompatBackend(Backend):
    def __init__(
        self,
        name: str,
        base_url: str,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        warm_extra_body: dict[str, Any] | None = None,
        bytes_per_token: int = 0,
        client: httpx.Client | None = None,
        max_ledger: int = 4096,
    ):
        super().__init__()
        self.name = name
        self.model = model or name
        self.bytes_per_token = bytes_per_token
        self.warm_extra_body = {"add_generation_prompt": False} if warm_extra_body is None else warm_extra_body
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = client or httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)
        self.tokens_per_char = 0.25
        self._ledger: dict[str, int] = {}  # message-chain hash -> prompt tokens
        self._order: list[str] = []
        self._max_ledger = max_ledger
        self._lock = threading.Lock()
        self.reported = {"prompt_tokens": 0, "cached_tokens": 0, "warm_requests": 0}

    # -- ledger ------------------------------------------------------------------
    def _est_tokens(self, messages: list[Message]) -> int:
        chars = sum(len(json.dumps(m.get("content", ""), ensure_ascii=False)) for m in messages)
        return int(chars * self.tokens_per_char) + 4 * len(messages)

    def _record(self, messages: list[Message], prompt_tokens: int) -> None:
        key = _chain(messages)[-1] if messages else None
        if key is None:
            return
        with self._lock:
            if key not in self._ledger:
                self._order.append(key)
            self._ledger[key] = prompt_tokens
            while len(self._order) > self._max_ledger:
                self._ledger.pop(self._order.pop(0), None)

    def _ledger_match(self, messages: list[Message]) -> tuple[int, int]:
        """(tokens cached, number of leading messages they cover)."""
        chain = _chain(messages)
        with self._lock:
            for i in range(len(chain) - 1, -1, -1):
                if chain[i] in self._ledger:
                    return self._ledger[chain[i]], i + 1  # prompt tokens of exactly messages[: i + 1]
        return 0, 0

    def _ledger_hit(self, messages: list[Message]) -> int:
        return self._ledger_match(messages)[0]

    def _learn_ratio(self, messages: list[Message], prompt_tokens: int) -> None:
        est = self._est_tokens(messages)
        if est > 0 and prompt_tokens > 0:
            r = (prompt_tokens - 4 * len(messages)) / max(est - 4 * len(messages), 1) * self.tokens_per_char
            self.tokens_per_char = 0.8 * self.tokens_per_char + 0.2 * max(min(r, 2.0), 0.05)

    # -- Backend API -------------------------------------------------------------
    def warm_target(self, messages: list[Message]) -> WarmTarget:
        return WarmTarget(self.name, self._est_tokens(messages), list(messages))

    def cached_len(self, target: WarmTarget) -> int:
        return self._ledger_hit(target.payload)

    def prompt_len(self, messages: list[Message]) -> tuple[int, int]:
        cached, k = self._ledger_match(messages)
        if k == 0:
            return self._est_tokens(messages), 0
        rest = self._est_tokens(messages[k:]) if k < len(messages) else 0
        return cached + rest, cached

    def warm(self, target: WarmTarget, should_stop: ShouldStop, time_budget_s: float | None = None) -> WarmReport:
        messages = target.payload
        start = self._ledger_hit(messages)
        if should_stop() or start >= target.n_tokens:
            return WarmReport(self.name, target.n_tokens, start, 0, 0.0, start >= target.n_tokens)
        body = {"model": self.model, "messages": messages, "max_tokens": 1, "temperature": 0, **self.warm_extra_body}
        t0 = time.perf_counter()
        r = self.client.post("/chat/completions", json=body)
        r.raise_for_status()
        usage = r.json().get("usage") or {}
        pt = int(usage.get("prompt_tokens") or target.n_tokens)
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        self._record(messages, pt)
        self._learn_ratio(messages, pt)
        self.reported["warm_requests"] += 1
        return WarmReport(self.name, pt, cached, max(pt - cached, 0), time.perf_counter() - t0, True)

    def generate(self, messages: list[Message], max_tokens: int, on_token: OnToken | None = None) -> GenerationResult:
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        t0 = time.perf_counter()
        ttft, parts, usage, finish = None, [], {}, "stop"
        with self.client.stream("POST", "/chat/completions", json=body) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content") or ""
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts.append(piece)
                        if on_token:
                            on_token(piece)
                    finish = ch.get("finish_reason") or finish
        total = time.perf_counter() - t0
        pt = int(usage.get("prompt_tokens") or self._est_tokens(messages))
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        self._record(messages, pt)
        self._learn_ratio(messages, pt)
        self.reported["prompt_tokens"] += pt
        self.reported["cached_tokens"] += cached
        return GenerationResult(
            self.name, "".join(parts), pt, cached, int(usage.get("completion_tokens") or len(parts)),
            ttft if ttft is not None else total, total, finish,
        )

    def stats(self) -> dict:
        return {"reported": dict(self.reported), "ledger_entries": len(self._ledger), "tokens_per_char": round(self.tokens_per_char, 4)}
