"""Find the part of a rendered conversation that will still be there next turn.

Warming a model only helps if the tokens we prefill now are a prefix of the
tokens the next real request will have. That is not the same as "the
conversation so far":

* the generation prompt (``<|im_start|>assistant``) at the end is not part of
  the next request in the same position;
* BPE merges can cross the boundary between the last message and whatever is
  appended next, so the last few tokens can change;
* some templates rewrite earlier turns when a new turn arrives (Qwen3 drops
  ``<think>`` blocks from assistant turns before the latest user message).

Rather than special-casing each template, :func:`stable_prefix` renders the
conversation once as-is and once with each of a few probe continuations
appended (a user turn, a tool result, ...), tokenizes all of them with the
target model's own tokenizer, and keeps the longest prefix common to all.
That prefix is, empirically, what the next turn will start with.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .templates import ChatTemplate
from .tokenization import Tokenizer
from .types import Message


def lcp(a: Sequence[int], b: Sequence[int]) -> int:
    """Length of the longest common prefix of two token sequences."""
    n = min(len(a), len(b))
    if n == 0:
        return 0
    x = np.asarray(a[:n], dtype=np.int64)
    y = np.asarray(b[:n], dtype=np.int64)
    diff = np.flatnonzero(x != y)
    return int(diff[0]) if diff.size else n


# Probe continuations by the role of the next turn. Their text is arbitrary;
# two probes per role catch BPE merges across the boundary.
PROBES: dict[str, tuple[tuple[Message, ...], ...]] = {
    "user": (
        ({"role": "user", "content": "⁣probe user turn"},),
        ({"role": "user", "content": "x"},),
    ),
    "tool": (
        ({"role": "tool", "content": "⁣probe tool result", "tool_call_id": "probe"},),
        ({"role": "tool", "content": "{", "tool_call_id": "probe"},),
    ),
}


def expected_next_roles(messages: list[Message]) -> tuple[str, ...]:
    """An assistant turn that calls tools is followed by tool results; any
    other turn may be followed by a user message or a tool result."""
    last = messages[-1] if messages else {}
    if last.get("role") == "assistant" and last.get("tool_calls"):
        return ("tool",)
    return ("tool", "user")


@dataclass
class ModelFormat:
    """How one model sees a conversation: its template plus its tokenizer."""

    template: ChatTemplate
    tokenizer: Tokenizer

    def encode(self, messages: list[Message], add_generation_prompt: bool) -> list[int]:
        return self.tokenizer.encode(self.template.render(messages, add_generation_prompt))


def stable_prefix(fmt: ModelFormat, messages: list[Message], next_roles: tuple[str, ...] | None = None) -> list[int]:
    """Token ids of ``messages`` (in ``fmt``) that survive the next turn.

    Being too optimistic here never produces wrong output (a request only
    reuses the tokens that actually match); it only wastes warm-up compute.
    So the probes follow the most likely next role rather than every role.
    """
    base = fmt.encode(messages, add_generation_prompt=False)
    n = len(base)
    ok = 0
    roles = next_roles or expected_next_roles(messages)
    for probe in (p for r in roles for p in PROBES[r]):
        try:
            ext = fmt.encode(list(messages) + list(probe), add_generation_prompt=True)
        except Exception:  # template refuses this role order: skip the probe
            continue
        ok += 1
        n = min(n, lcp(base, ext))
    return base[:n] if ok else []
