"""Routers say which model *should* serve a request, as scores per model.

warmswitch does not try to be a better router. Bring your own: anything with
``route(messages, session) -> {model: score}`` works. The scores are read as
expected quality, which only matters for the ``tradeoff`` decider policy.
"""

from __future__ import annotations

import re
from typing import Protocol

from .types import Message


class Router(Protocol):
    def route(self, messages: list[Message], session: str) -> dict[str, float]: ...


class FixedRouter:
    def __init__(self, model: str):
        self.model = model

    def route(self, messages: list[Message], session: str) -> dict[str, float]:
        return {self.model: 1.0}


class RuleRouter:
    """First matching rule wins. A rule is a dict with optional
    ``last_role`` (role of the last message), ``pattern`` (regex searched in
    the last message), ``min_messages``, and the target ``model``; ``scores``
    may give the quality of the other models for the tradeoff policy."""

    def __init__(self, rules: list[dict], default: str, scores: dict[str, float] | None = None):
        self.rules = [dict(r, _re=re.compile(r["pattern"], re.I) if r.get("pattern") else None) for r in rules]
        self.default = default
        self.base_scores = scores or {}

    def route(self, messages: list[Message], session: str) -> dict[str, float]:
        last = messages[-1] if messages else {}
        text = last.get("content") or ""
        text = text if isinstance(text, str) else str(text)
        choice = self.default
        for r in self.rules:
            if r.get("last_role") and last.get("role") != r["last_role"]:
                continue
            if r["_re"] is not None and not r["_re"].search(text):
                continue
            if len(messages) < r.get("min_messages", 0):
                continue
            choice = r["model"]
            break
        scores = dict(self.base_scores)
        scores[choice] = max(scores.values(), default=0.0) + 1.0
        return scores
