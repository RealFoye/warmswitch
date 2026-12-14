"""OpenAI-compatible serving with speculative, cancellable prefix warm-ups.

The ledger estimates cache residency from completed requests. Reported cache
hits and misses are authoritative for the request that produced them.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import httpx

from ..types import PROMPT_OPTIONS, GenerationResult, Message, WarmReport
from .base import Backend, OnDelta, OnToken, ShouldStop, WarmTarget


def _upstream_object(data: str | bytes) -> dict:
    """Reject error envelopes even when a proxy returns HTTP 200."""
    try:
        payload = json.loads(data)
    except (ValueError, UnicodeError) as exc:
        raise httpx.RemoteProtocolError("invalid upstream JSON") from exc
    if not isinstance(payload, dict) or payload.get("error") is not None:
        raise httpx.RemoteProtocolError("unexpected upstream response")
    choices = payload.get("choices")
    if choices is not None and (not isinstance(choices, list) or any(not isinstance(c, dict) for c in choices)):
        raise httpx.RemoteProtocolError("invalid upstream choices")
    usage = payload.get("usage")
    if usage is not None:
        if not isinstance(usage, dict):
            raise httpx.RemoteProtocolError("invalid upstream usage")
        for name in ("prompt_tokens", "completion_tokens"):
            if name in usage and (type(usage[name]) is not int or usage[name] < 0):
                raise httpx.RemoteProtocolError("invalid upstream token counts")
    return payload


def _chain(messages: list[Message], options: dict) -> list[str]:
    """Message-prefix keys within one rendered prompt configuration."""
    # Field order can change the rendered tool definitions and arguments.
    h = hashlib.sha256(json.dumps(options, ensure_ascii=False).encode())
    out = []
    for msg in messages:
        h.update(json.dumps(msg, ensure_ascii=False).encode())
        out.append(h.hexdigest())
    return out


def _merge_tool_calls(calls: dict[int, dict], fragments: list[dict]) -> None:
    for fragment in fragments:
        call = calls.setdefault(fragment["index"], {"function": {"name": "", "arguments": ""}})
        for key in ("id", "type"):
            if fragment.get(key):
                call[key] = fragment[key]
        function = fragment.get("function") or {}
        for key in ("name", "arguments"):
            if function.get(key):
                call["function"][key] += function[key]


class OpenAICompatBackend(Backend):
    supports_chat_options = True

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
        warm_client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ):
        super().__init__()
        self.name = name
        self.model = model or name
        self.bytes_per_token = bytes_per_token
        self.warm_extra_body = {"add_generation_prompt": False} if warm_extra_body is None else warm_extra_body
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        connection = dict(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)
        self._owns_client = client is None
        self.client = client if client is not None else httpx.Client(**connection)
        self._warm_client = warm_client_factory
        if self._warm_client is None and self._owns_client:
            self._warm_client = lambda: httpx.AsyncClient(**connection)
        # An injected synchronous transport may have custom routing or credentials.
        # Keep all traffic on the caller's configured transport(s).
        self.can_warm = self._warm_client is not None
        self.tokens_per_char = 0.25
        self._ledger: OrderedDict[str, int] = OrderedDict()
        if max_ledger < 0:
            raise ValueError("max_ledger must be nonnegative")
        self._max_ledger = max_ledger
        self._lock = threading.RLock()
        self._active_requests = 0
        self._epoch = 0
        self.reported = {"prompt_tokens": 0, "cached_tokens": 0, "warm_requests": 0, "warm_cancelled": 0}

    def _chars(self, messages: list[Message], options: dict) -> int:
        chars = len(json.dumps(options, ensure_ascii=False)) if options else 0
        for msg in messages:
            for key in ("content", "tool_calls", "tool_call_id", "reasoning_content"):
                if msg.get(key):
                    chars += len(json.dumps(msg[key], ensure_ascii=False))
        return chars

    def _record(self, messages: list[Message], options: dict, usage: dict, estimate: int) -> tuple[int, int]:
        pt = usage.get("prompt_tokens", estimate)
        details = usage.get("prompt_tokens_details")
        if details is not None and not isinstance(details, dict):
            raise httpx.RemoteProtocolError("invalid upstream token details")
        hit = (details or {}).get("cached_tokens")
        if hit is not None:
            if type(hit) is not int or hit < 0 or ("prompt_tokens" in usage and hit > pt):
                raise httpx.RemoteProtocolError("invalid upstream cache count")
            pt = max(pt, hit)  # A local estimate can undershoot an actual reported hit.
        chain = _chain(messages, options)
        with self._lock:
            if chain:
                if hit is not None:
                    for key in chain[:-1]:
                        if self._ledger.get(key, 0) > hit:
                            self._ledger.pop(key, None)
                self._ledger[chain[-1]] = pt
                self._ledger.move_to_end(chain[-1])
                while len(self._ledger) > self._max_ledger:
                    self._ledger.popitem(last=False)
            chars = self._chars(messages, options)
            if chars and "prompt_tokens" in usage:
                ratio = (pt - 4 * len(messages)) / chars
                self.tokens_per_char = 0.8 * self.tokens_per_char + 0.2 * max(min(ratio, 2.0), 0.05)
        return pt, int(hit or 0)

    def warm_target(self, messages: list[Message], *, prompt_options=None) -> WarmTarget:
        total, _ = self.prompt_len(messages, prompt_options=prompt_options)
        return WarmTarget(self.name, total, list(messages), {"prompt_options": prompt_options or {}})

    def cached_len(self, target: WarmTarget) -> int:
        return self.prompt_len(target.payload, prompt_options=target.meta.get("prompt_options"))[1]

    def prompt_len(self, messages: list[Message], *, prompt_options=None) -> tuple[int, int]:
        options = prompt_options or {}
        chain = _chain(messages, options)
        with self._lock:
            for i in reversed(range(len(chain))):
                if chain[i] in self._ledger:
                    cached = self._ledger[chain[i]]
                    rest = messages[i + 1:]
                    return cached + int(self._chars(rest, {}) * self.tokens_per_char) + 4 * len(rest), cached
            return int(self._chars(messages, options) * self.tokens_per_char) + 4 * len(messages), 0

    async def _post_warm(self, body: dict, stop: ShouldStop, deadline: float | None) -> httpx.Response | None:
        async with self._warm_client() as client:
            if stop() or (deadline is not None and time.monotonic() >= deadline):
                return None
            request = asyncio.create_task(client.post("/chat/completions", json=body))
            try:
                while not stop():
                    delay = 0.02 if deadline is None else min(0.02, deadline - time.monotonic())
                    if delay <= 0:
                        break
                    done, _ = await asyncio.wait({request}, timeout=delay)
                    if done:
                        return request.result()
                return None
            finally:
                if not request.done():
                    request.cancel()
                    with suppress(asyncio.CancelledError):
                        await request

    def warm(self, target: WarmTarget, should_stop: ShouldStop, time_budget_s: float | None = None) -> WarmReport:
        start = self.cached_len(target)
        t0 = time.monotonic()
        deadline = None if time_budget_s is None else t0 + time_budget_s
        with self._lock:
            epoch = self._epoch

        def stop() -> bool:
            with self._lock:
                return self._active_requests > 0 or self._epoch != epoch or should_stop()

        complete = start >= target.n_tokens
        if complete or not self.can_warm or stop() or target.max_new_tokens is not None:
            return WarmReport(self.name, target.n_tokens, start, 0, 0.0, complete)
        options = target.meta.get("prompt_options", {})
        body = {**self.warm_extra_body, **options, "model": self.model, "messages": target.payload,
                "max_tokens": 1, "temperature": 0, "stream": False}
        response = asyncio.run(self._post_warm(body, stop, deadline))
        elapsed = time.monotonic() - t0
        if response is None:
            with self._lock:
                self.reported["warm_cancelled"] += 1
            return WarmReport(self.name, target.n_tokens, start, 0, elapsed, False)
        response.raise_for_status()
        payload = _upstream_object(response.content)
        usage = payload.get("usage") or {}
        if not payload.get("choices") and "prompt_tokens" not in usage:
            raise httpx.RemoteProtocolError("missing upstream warm-up result")
        pt, cached = self._record(target.payload, options, usage, target.n_tokens)
        with self._lock:
            self.reported["warm_requests"] += 1
        return WarmReport(self.name, pt, cached, max(pt - cached, 0), elapsed, True)

    def generate(self, messages: list[Message], max_tokens: int, on_token: OnToken | None = None,
                 *, options: dict | None = None, on_delta: OnDelta | None = None) -> GenerationResult:
        with self._lock:
            self._epoch += 1
            self._active_requests += 1
        try:
            return self._stream(messages, max_tokens, options or {}, on_token, on_delta)
        finally:
            with self._lock:
                self._active_requests -= 1

    def _stream(self, messages, max_tokens, options, on_token, on_delta) -> GenerationResult:
        body = {**options, "model": self.model, "messages": messages, "max_tokens": max_tokens,
                "stream": True, "stream_options": {"include_usage": True}}
        t0 = time.perf_counter()
        ttft, finish = None, None
        parts, reasoning, refusals, calls, usage = [], [], [], {}, {}
        with self.client.stream("POST", "/chat/completions", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = _upstream_object(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece, fragments = delta.get("content"), delta.get("tool_calls")
                    if piece or fragments or delta.get("reasoning_content") or delta.get("refusal"):
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        if on_delta:
                            on_delta(delta)
                    if piece:
                        parts.append(piece)
                        if on_token:
                            on_token(piece)
                    if fragments:
                        _merge_tool_calls(calls, fragments)
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                    if delta.get("refusal"):
                        refusals.append(delta["refusal"])
                    finish = choice.get("finish_reason") or finish
        if finish is None:
            raise httpx.RemoteProtocolError("upstream stream ended without a finish reason")
        total = time.perf_counter() - t0
        prompt_options = {k: v for k, v in options.items() if k in PROMPT_OPTIONS}
        estimate, _ = self.prompt_len(messages, prompt_options=prompt_options)
        pt, cached = self._record(messages, prompt_options, usage, estimate)
        with self._lock:
            self.reported["prompt_tokens"] += pt
            self.reported["cached_tokens"] += cached
        return GenerationResult(self.name, "".join(parts), pt, cached, usage.get("completion_tokens", len(parts)),
                                ttft if ttft is not None else total, total, finish,
                                tool_calls=[calls[i] for i in sorted(calls)],
                                reasoning_content="".join(reasoning) or None, refusal="".join(refusals) or None)

    def stats(self) -> dict:
        with self._lock:
            return {"reported": dict(self.reported), "ledger_entries": len(self._ledger),
                    "tokens_per_char": round(self.tokens_per_char, 4), "can_warm": self.can_warm}

    def close(self) -> None:
        if self._owns_client:
            self.client.close()
