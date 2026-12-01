"""Latency estimates and the switch decision.

Prefill time is modelled per backend as

    t(n_new, ctx) = a + b * n_new + c * n_new * ctx / 1024

(``n_new`` tokens computed on top of ``ctx`` tokens of context; the last term
is attention). The coefficients are fitted online by recursive least squares
from every request and warm-up the backend serves, starting from a prior.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from .types import Decision, Option


class LatencyModel:
    def __init__(self, a: float = 0.02, b: float = 2e-4, c: float = 1e-5, forget: float = 0.98, prior_weight: float = 1e-2):
        self.theta = np.array([a, b, c], dtype=float)
        self.P = np.eye(3) / prior_weight
        self.forget = forget
        self.n_obs = 0
        self._lock = threading.Lock()

    @staticmethod
    def _x(n_new: int, ctx: int) -> np.ndarray:
        return np.array([1.0, float(n_new), float(n_new) * float(ctx) / 1024.0])

    def predict(self, n_new: int, ctx: int) -> float:
        if n_new <= 0:
            return max(float(self.theta[0]), 0.0)
        return max(float(self._x(n_new, ctx) @ self.theta), 0.0)

    def observe(self, n_new: int, ctx: int, seconds: float) -> None:
        if n_new <= 0 or seconds <= 0:
            return
        x = self._x(n_new, ctx)
        with self._lock:
            Px = self.P @ x
            k = Px / (self.forget + x @ Px)
            self.theta = self.theta + k * (seconds - x @ self.theta)
            self.P = (self.P - np.outer(k, Px)) / self.forget
            self.n_obs += 1


@dataclass
class DeciderConfig:
    # "honor": always serve the router's choice; the gateway only picks how
    #   (warm / cold / mapped). "tradeoff": may keep the previous model when the
    #   router's preference is too small to pay for a cold switch.
    policy: str = "honor"
    latency_weight: float = 0.1  # quality points one second of TTFT is worth
    compute_weight: float = 0.0  # quality points per 1k prefilled tokens
    mapped_quality_penalty: float = 1.0  # quality lost per unit of lost retention
    # A switch counts as warm when the target already had at least this share
    # of the history (everything up to the last assistant turn) cached.
    warm_hit_ratio: float = 0.95


class Decider:
    def __init__(self, config: DeciderConfig | None = None):
        self.config = config or DeciderConfig()

    def _utility(self, o: Option) -> float:
        c = self.config
        return o.quality - c.latency_weight * o.est_ttft_s - c.compute_weight * o.prefill_tokens / 1000.0

    def decide(
        self,
        *,
        requested: str,
        previous: str | None,
        scores: dict[str, float],
        prompt: dict[str, tuple[int, int]],
        latency: dict[str, LatencyModel],
        mapped: dict[str, tuple[float, float, int]] | None = None,
        history_coverage: float | None = None,
    ) -> Decision:
        """Pick how to serve this request.

        ``prompt[m]`` is (prompt tokens, cached tokens) on model ``m``;
        ``mapped[m]`` is (retention, mapping seconds, tokens still to prefill
        after mapping) when a KV mapper can bring the previous model's cache
        over to ``m``. ``history_coverage`` is the cached share of the
        requested model's history prefix; it only affects the warm/cold label.
        """
        c = self.config
        options: list[Option] = []

        def direct(model: str, action: str) -> Option:
            total, cached = prompt[model]
            new = total - cached
            return Option(action, model, scores.get(model, 0.0), latency[model].predict(new, total), new)

        if requested == previous or previous is None:
            options.append(direct(requested, "same"))
        else:
            total, cached = prompt[requested]
            cov = history_coverage if history_coverage is not None else (cached / total if total else 0.0)
            warm = cov >= c.warm_hit_ratio
            options.append(direct(requested, "warm" if warm else "cold"))
            if mapped and requested in mapped:
                retention, map_s, rest = mapped[requested]
                q = scores.get(requested, 0.0) - (1.0 - retention) * c.mapped_quality_penalty
                ttft = map_s + latency[requested].predict(rest, total)
                options.append(Option("mapped", requested, q, ttft, rest, note=f"retention={retention:.3f}"))
            if c.policy == "tradeoff" and previous in prompt:
                options.append(direct(previous, "hold"))

        for o in options:
            o.utility = self._utility(o)
        best = max(options, key=lambda o: o.utility)
        total, cached = prompt[best.model]
        if best.action == "mapped":
            cached = total - best.prefill_tokens
        reason = ", ".join(f"{o.action}:{o.model} u={o.utility:.3f}" for o in options)
        return Decision(best.action, best.model, requested, total, cached, best.est_ttft_s, options, reason)
