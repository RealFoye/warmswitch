"""The gateway: route, decide how to switch, serve, then warm in the gap.

One call to :meth:`WarmSwitch.chat` is one step of an agent loop:

1. cancel this session's unfinished warm-ups (the gap is over);
2. ask the router which model should serve, unless the caller named one;
3. let the decider choose same / warm / cold / mapped / hold from the cache
   state of every backend;
4. serve the request;
5. predict the next model and queue warm-ups of the conversation *including
   the reply just produced*, to run while the client executes tools.

With ``background=True`` warm-ups run on worker threads in real time. With
``background=False`` nothing runs until :meth:`idle` is called with the length
of the gap, which makes tests and simulations deterministic.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field

from .backends.base import Backend, OnToken
from .costmodel import Decider
from .mapping import RetentionGate
from .predictor import TransitionPredictor
from .router import Router
from .scheduler import WarmJob, WarmScheduler
from .types import Decision, GenerationResult, Message, WarmReport


@dataclass
class ChatOutcome:
    result: GenerationResult
    decision: Decision
    warm_jobs: list[WarmJob]


@dataclass
class _Session:
    previous: str | None = None  # model that served the last step
    requested: str | None = None  # model the router asked for last step
    cancel: threading.Event = field(default_factory=threading.Event)
    pending: list[WarmJob] = field(default_factory=list)  # sync mode only
    spans: dict[str, list[int]] = field(default_factory=dict)  # model -> [start, end] of warmed tokens


class WarmSwitch:
    def __init__(
        self,
        backends: dict[str, Backend] | list[Backend],
        router: Router | None = None,
        decider: Decider | None = None,
        scheduler: WarmScheduler | None = None,
        predictor: TransitionPredictor | None = None,
        mapper: RetentionGate | None = None,
        background: bool = True,
        serial_warmup: bool = False,
        cancel_on_request: bool = True,
        default_max_tokens: int = 256,
    ):
        if isinstance(backends, list):
            backends = {b.name: b for b in backends}
        self.backends = backends
        self.router = router
        self.decider = decider or Decider()
        self.scheduler = scheduler or WarmScheduler()
        self.predictor = predictor or TransitionPredictor(list(backends))
        self.mapper = mapper
        self.background = background
        self.cancel_on_request = cancel_on_request
        self.default_max_tokens = default_max_tokens
        self._sessions: dict[str, _Session] = defaultdict(_Session)
        self._lock = threading.RLock()
        self._stats = {
            "requests": 0,
            "actions": defaultdict(int),
            "ttft_s": defaultdict(list),
            "warm_jobs": 0,
            "warm_prefilled_tokens": 0,
            "warm_used_tokens": 0,
            "warm_seconds": 0.0,
        }
        self._queues: dict[str, queue.Queue] = {}
        self._threads: list[threading.Thread] = []
        self._busy = 0
        self._busy_cv = threading.Condition()
        if background:
            keys = ["*"] if serial_warmup else list(backends)
            for k in keys:
                q: queue.Queue = queue.Queue()
                self._queues[k] = q
                t = threading.Thread(target=self._worker, args=(q,), daemon=True, name=f"warm-{k}")
                t.start()
                self._threads.append(t)

    # -- serving -----------------------------------------------------------------
    def chat(
        self,
        messages: list[Message],
        session: str = "default",
        model: str | None = None,
        max_tokens: int | None = None,
        on_token: OnToken | None = None,
        router_hint: dict[str, float] | None = None,
        auto_warm: bool = True,
    ) -> ChatOutcome:
        with self._lock:
            s = self._sessions[session]
            if self.cancel_on_request:
                s.cancel.set()
                s.pending = []
            previous = s.previous

        if model and model in self.backends:
            scores = {model: 1.0}
        elif self.router is not None:
            scores = self.router.route(messages, session)
        else:
            scores = {previous or next(iter(self.backends)): 1.0}
        requested = max(scores, key=scores.get)
        if requested not in self.backends:
            raise KeyError(f"router chose unknown model {requested!r}")

        prompt = {m: b.prompt_len(messages) for m, b in self.backends.items()}
        mapped = None
        if self.mapper is not None and previous and previous != requested:
            cand = self.mapper.candidate(self.backends[previous], self.backends[requested], messages)
            if cand is not None:
                mapped = {requested: cand}
        coverage = None
        if previous and previous != requested:
            last_a = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=None)
            if last_a is not None:
                b = self.backends[requested]
                t = b.warm_target(messages[: last_a + 1])
                coverage = b.cached_len(t) / t.n_tokens if t.n_tokens else 1.0
        decision = self.decider.decide(
            requested=requested,
            previous=previous,
            scores=scores,
            prompt=prompt,
            latency={m: b.latency for m, b in self.backends.items()},
            mapped=mapped,
            history_coverage=coverage,
        )
        backend = self.backends[decision.model]
        if decision.action == "mapped":
            self.mapper.mapper.apply(self.backends[previous], backend, messages)

        result = backend.generate(messages, max_tokens or self.default_max_tokens, on_token)
        backend.latency.observe(result.prompt_tokens - result.cached_tokens, result.prompt_tokens, result.ttft_s)

        with self._lock:
            st = self._stats
            st["requests"] += 1
            st["actions"][decision.action] += 1
            st["ttft_s"][decision.action].append(result.ttft_s)
            st["ttft_s"]["all"].append(result.ttft_s)
            if decision.action in ("warm", "cold", "mapped"):
                st["ttft_s"]["switch"].append(result.ttft_s)
            span = s.spans.pop(decision.model, None)
            if span:
                st["warm_used_tokens"] += max(0, min(result.cached_tokens, span[1]) - span[0])
            self.predictor.observe(session, s.requested, requested)
            s.previous, s.requested = decision.model, requested

        jobs: list[WarmJob] = []
        if auto_warm:
            reply: Message = {"role": "assistant", "content": result.text}
            jobs = self.schedule_warm(session, list(messages) + [reply], router_hint=router_hint)
        return ChatOutcome(result, decision, jobs)

    # -- warming -----------------------------------------------------------------
    def schedule_warm(self, session: str, messages: list[Message], router_hint: dict[str, float] | None = None) -> list[WarmJob]:
        """Plan and queue warm-ups of ``messages`` (a conversation ending with
        the assistant's latest reply). Called by :meth:`chat`; call it yourself
        if the reply the client keeps differs from what the model produced."""
        with self._lock:
            s = self._sessions[session]
            s.cancel.set()
            s.cancel = threading.Event()
            current = s.requested
        probs = self.predictor.predict(session, current, router_hint)
        jobs = self.scheduler.plan(messages, self.backends, probs)
        if self.background:
            for j in jobs:
                self._enqueue(session, j, s.cancel)
        else:
            with self._lock:
                s.pending = list(jobs)
        return jobs

    def _enqueue(self, session: str, job: WarmJob, cancel: threading.Event) -> None:
        q = self._queues.get("*") or self._queues[job.target.model]
        with self._busy_cv:
            self._busy += 1
        q.put((session, job, cancel))

    def _worker(self, q: queue.Queue) -> None:
        while True:
            item = q.get()
            if item is None:
                return
            session, job, cancel = item
            try:
                if not cancel.is_set():
                    self._run_job(session, job, cancel.is_set, None)
            except Exception:  # a failed warm-up must never break serving
                pass
            finally:
                with self._busy_cv:
                    self._busy -= 1
                    self._busy_cv.notify_all()

    def _run_job(self, session: str, job: WarmJob, should_stop, budget: float | None) -> WarmReport:
        b = self.backends[job.target.model]
        rep = b.warm(job.target, should_stop, budget)
        if rep.prefilled_tokens:
            b.latency.observe(rep.prefilled_tokens, rep.start_cached + rep.prefilled_tokens, rep.seconds)
        with self._lock:
            st = self._stats
            st["warm_jobs"] += 1
            st["warm_prefilled_tokens"] += rep.prefilled_tokens
            st["warm_seconds"] += rep.seconds
            s = self._sessions[session]
            span = s.spans.get(rep.model)
            if rep.prefilled_tokens:
                if span is None:
                    s.spans[rep.model] = [rep.start_cached, rep.start_cached + rep.prefilled_tokens]
                else:
                    span[1] = max(span[1], rep.start_cached + rep.prefilled_tokens)
        return rep

    def idle(self, session: str, seconds: float) -> list[WarmReport]:
        """Synchronous mode: spend a gap of ``seconds`` on this session's queued
        warm-ups, in priority order. A job that does not fit is cut short and
        keeps its partial progress."""
        with self._lock:
            jobs, self._sessions[session].pending = self._sessions[session].pending, []
        reports, left = [], seconds
        for j in jobs:
            if left <= 0:
                break
            rep = self._run_job(session, j, lambda: False, left)
            left -= rep.seconds
            reports.append(rep)
        return reports

    def wait_idle(self, timeout: float = 60.0) -> bool:
        """Block until all queued background warm-ups finished (tests, demos)."""
        end = time.monotonic() + timeout
        with self._busy_cv:
            while self._busy:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._busy_cv.wait(left)
        return True

    def end_session(self, session: str) -> None:
        with self._lock:
            s = self._sessions.pop(session, None)
            if s:
                s.cancel.set()
        self.predictor.forget(session)

    def stats(self) -> dict:
        with self._lock:
            st = self._stats
            ttft = {a: _summary(v) for a, v in st["ttft_s"].items()}
            out = {
                "requests": st["requests"],
                "actions": dict(st["actions"]),
                "ttft_s": ttft,
                "warm": {
                    "jobs": st["warm_jobs"],
                    "prefilled_tokens": st["warm_prefilled_tokens"],
                    "used_tokens": st["warm_used_tokens"],
                    "seconds": round(st["warm_seconds"], 4),
                },
            }
        out["backends"] = {m: b.stats() for m, b in self.backends.items()}
        return out

    def close(self) -> None:
        for s in self._sessions.values():
            s.cancel.set()
        for q in self._queues.values():
            q.put(None)


def _summary(xs: list[float]) -> dict:
    if not xs:
        return {}
    ys = sorted(xs)
    pick = lambda q: ys[min(len(ys) - 1, int(round(q * (len(ys) - 1))))]
    return {"n": len(ys), "mean": sum(ys) / len(ys), "p50": pick(0.5), "p95": pick(0.95)}
