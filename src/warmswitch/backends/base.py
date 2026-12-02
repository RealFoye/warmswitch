"""The interface every model backend implements."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Callable

from ..costmodel import LatencyModel
from ..types import GenerationResult, Message, WarmReport

ShouldStop = Callable[[], bool]
OnToken = Callable[[str], None]
OnDelta = Callable[[dict], None]


@dataclass
class WarmTarget:
    """What to prefill on one backend so its next request hits the cache."""

    model: str
    n_tokens: int
    payload: Any = None  # token ids (local, sim) or messages (remote)
    meta: dict = field(default_factory=dict)
    max_new_tokens: int | None = None

    def end_position(self, cached: int) -> int:
        if self.max_new_tokens is None:
            return self.n_tokens
        return min(self.n_tokens, cached + self.max_new_tokens)


class Backend(abc.ABC):
    """A model endpoint with a prefix cache.

    ``cached_len`` and ``prompt_len`` must be cheap: the decider calls them for
    every candidate on every request.

    Backends opting into supports_chat_options accept the prompt_options keyword
    in warm_target and prompt_len, and options and on_delta in generate.
    Backends opting into supports_warm_token_limit apply target.end_position
    to the actual cached length when the job starts.
    """

    name: str
    bytes_per_token: int = 0
    supports_warm_token_limit = False
    supports_chat_options = False
    can_warm = True

    def __init__(self) -> None:
        self.latency = LatencyModel()

    # -- planning -----------------------------------------------------------
    @abc.abstractmethod
    def warm_target(self, messages: list[Message]) -> WarmTarget:
        """The prefix of ``messages`` that will survive the next turn."""

    @abc.abstractmethod
    def cached_len(self, target: WarmTarget) -> int:
        """How many tokens of ``target`` are already in this backend's cache."""

    @abc.abstractmethod
    def prompt_len(self, messages: list[Message]) -> tuple[int, int]:
        """(prompt tokens, of which cached) for serving ``messages`` now."""

    # -- doing ----------------------------------------------------------------
    @abc.abstractmethod
    def warm(self, target: WarmTarget, should_stop: ShouldStop, time_budget_s: float | None = None) -> WarmReport:
        """Prefill ``target``. Must check ``should_stop`` between chunks and keep
        partial progress, so a real request can cut a warm-up short."""

    @abc.abstractmethod
    def generate(self, messages: list[Message], max_tokens: int, on_token: OnToken | None = None) -> GenerationResult:
        """Serve a request. Must preempt any running warm-up on this backend."""

    def stats(self) -> dict:
        return {}

    def close(self) -> None:
        """Release resources owned by this backend."""
