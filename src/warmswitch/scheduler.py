"""Decide what to warm while the agent is busy running tools.

Each candidate model ``m`` has ``d_m`` tokens left to prefill before its cache
covers the stable prefix. Prefilling them costs ``t_m`` seconds of that
backend's compute; if the router picks ``m`` next, the request is ``t_m``
seconds faster. So the expected latency saved per second of warm-up compute
is exactly ``P(next = m)``, and with chunked, preemptible prefill (partial
progress is kept) the fractional-knapsack answer applies: warm in order of
``P(next = m)``, skip models below ``min_probability`` (the price of a second
of otherwise idle compute), and stop when the next request arrives.

Memory is the other budget: a warm-up must not evict cache that is more
likely to be used than what it adds, so ``max_kv_fraction`` caps how much of a
backend's KV budget warm-ups may claim.
"""

from __future__ import annotations

from dataclasses import dataclass

from .backends.base import Backend, WarmTarget


@dataclass
class SchedulerConfig:
    mode: str = "predict"  # "predict", "all" (warm every model) or "off"
    min_probability: float = 0.15
    max_tokens_per_job: int = 1 << 20
    min_tokens: int = 16  # not worth a job below this
    max_kv_fraction: float = 0.9


@dataclass
class WarmJob:
    target: WarmTarget
    probability: float
    tokens_left: int
    est_seconds: float


class WarmScheduler:
    def __init__(self, config: SchedulerConfig | None = None):
        self.config = config or SchedulerConfig()

    def plan(self, messages, backends: dict[str, Backend], probs: dict[str, float]) -> list[WarmJob]:
        c = self.config
        if c.mode == "off":
            return []
        jobs = []
        for name, b in backends.items():
            p = probs.get(name, 0.0)
            if c.mode == "predict" and p < c.min_probability:
                continue
            target = b.warm_target(messages)
            left = target.n_tokens - b.cached_len(target)
            if left < c.min_tokens:
                continue
            if b.bytes_per_token and hasattr(b, "store"):
                if target.n_tokens * b.bytes_per_token > c.max_kv_fraction * b.store.budget_bytes:
                    continue
            left = min(left, c.max_tokens_per_job)
            est = b.latency.predict(left, target.n_tokens)
            jobs.append(WarmJob(target, p if c.mode == "predict" else 1.0, left, est))
        jobs.sort(key=lambda j: -j.probability)
        return jobs
