"""Which model will the router pick next?

Agent loops are repetitive: a planner step is usually followed by a few
executor steps, then the planner again. The predictor keeps decayed
transition counts ``previous model -> next model``, globally and per session,
and blends them with a symmetric prior (and, optionally, a distribution the
router itself provides).
"""

from __future__ import annotations

import math
import numbers
import threading
from collections import defaultdict


class TransitionPredictor:
    def __init__(self, models: list[str], prior: float = 1.0, session_weight: float = 2.0, decay: float = 0.97):
        self.models = list(models)
        self.prior = prior
        self.session_weight = session_weight
        self.decay = decay
        self._global: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._session: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self._lock = threading.Lock()

    def observe(self, session: str, previous: str | None, nxt: str) -> None:
        if previous is None:
            return
        with self._lock:
            for table in (self._global[previous], self._session[session][previous]):
                for k in list(table):
                    table[k] *= self.decay
                table[nxt] += 1.0

    def predict(self, session: str, current: str | None, hint: dict[str, float] | None = None, hint_weight: float = 0.5) -> dict[str, float]:
        with self._lock:
            g = self._global.get(current, {}) if current else {}
            s = self._session.get(session, {}).get(current, {}) if current else {}
            w = {m: self.prior + g.get(m, 0.0) + self.session_weight * s.get(m, 0.0) for m in self.models}
        z = sum(w.values())
        p = {m: v / z if z else 1.0 / len(w) for m, v in w.items()}
        if hint:
            # An external router may also score models not served by this gateway.
            # Ignore values that are not usable scores (strings, None, booleans, NaN, inf).
            scores = {m: v for m, v in hint.items()
                      if m in p and isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v) and v > 0}
            hz = sum(scores.values())
            if hz:
                p = {m: (1 - hint_weight) * p[m] + hint_weight * scores.get(m, 0.0) / hz for m in p}
        return p

    def forget(self, session: str) -> None:
        with self._lock:
            self._session.pop(session, None)
