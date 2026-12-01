"""Plain data types shared across warmswitch."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

Message = dict[str, Any]
"""An OpenAI-style chat message: ``{"role": ..., "content": ...}``."""

# What the gateway did for one request.
#   same    the router picked the model that served the previous step
#   warm    switched to a model whose cache already held most of the prompt
#   cold    switched to a model that had to prefill most of the prompt
#   mapped  switched after translating KV from the previous model (plugin)
#   hold    the router wanted a switch, the cost model kept the previous model
ACTIONS = ("same", "warm", "cold", "mapped", "hold")


@dataclass
class Option:
    """One candidate way to serve a request, as scored by the decider."""

    action: str
    model: str
    quality: float
    est_ttft_s: float
    prefill_tokens: int
    utility: float = 0.0
    note: str = ""


@dataclass
class Decision:
    action: str
    model: str
    requested_model: str
    prompt_tokens: int
    cached_tokens: int
    est_ttft_s: float
    options: list[Option] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GenerationResult:
    model: str
    text: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    ttft_s: float
    total_s: float
    finish_reason: str = "stop"


@dataclass
class WarmReport:
    """What one warm-up job did on a backend."""

    model: str
    target_tokens: int
    start_cached: int
    prefilled_tokens: int
    seconds: float
    completed: bool
