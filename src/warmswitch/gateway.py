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
import statistics
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

from .backends.base import Backend, OnDelta, OnToken
from .costmodel import Decider
from .mapping import RetentionGate
from .predictor import TransitionPredictor
from .router import Router
from .scheduler import WarmJob, WarmScheduler
from .types import CHAT_OPTIONS, PROMPT_OPTIONS, ChatRequestError, Decision, GenerationResult, Message, WarmReport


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
    revision: int = 0

    def begin_warm(self) -> threading.Event:
        self.cancel.set()
        self.pending.clear()
        self.cancel = threading.Event()
        return self.cancel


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
            if len({b.name for b in backends}) != len(backends):
                raise ValueError("backend names must be unique")
            backends = {b.name: b for b in backends}
        if not backends:
            raise ValueError("at least one backend is required")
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
        self._closed = False
        self._stats = {
            "requests": 0,
            "actions": defaultdict(int),
            "ttft_s": defaultdict(list),
            "warm_jobs": 0,
            "warm_prefilled_tokens": 0,
            "warm_used_tokens": 0,
            "warm_seconds": 0.0,
            "warm_errors": 0,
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
        *,
        options: dict | None = None,
        on_delta: OnDelta | None = None,
        on_decision: Callable[[Decision], None] | None = None,
    ) -> ChatOutcome:
        options = options or {}
        unknown = options.keys() - CHAT_OPTIONS
        if unknown:
            raise ChatRequestError(f"unsupported chat options: {sorted(unknown)}")
        max_tokens = self.default_max_tokens if max_tokens is None else max_tokens
        if type(max_tokens) is not int or max_tokens < 1:
            raise ChatRequestError("max_tokens must be a positive integer")
        if model is not None and model not in self.backends:
            raise ChatRequestError(f"unknown model {model!r}")
        prompt_options = {k: v for k, v in options.items() if k in PROMPT_OPTIONS}
        with self._lock:
            if self._closed:
                raise RuntimeError("gateway is closed")
            s = self._sessions[session]
            s.revision += 1
            revision = s.revision
            if self.cancel_on_request:
                s.cancel.set()
                s.pending = []
            previous = s.previous

        if model is not None:
            scores = {model: 1.0}
        elif self.router is not None:
            scores = self.router.route(messages, session)
        else:
            scores = {previous or next(iter(self.backends)): 1.0}
        requested = max(scores, key=scores.get)
        if requested not in self.backends:
            raise KeyError(f"router chose unknown model {requested!r}")

        candidates = {requested: self.backends[requested]}
        if model is None and previous is not None and previous != requested:
            candidates[previous] = self.backends[previous]
        # Backends without chat options ignore sampling parameters, but tools and
        # response formats change the prompt, so those requests must not reach them.
        if prompt_options and not self.backends[requested].supports_chat_options:
            raise ChatRequestError(f"backend {requested!r} does not support {sorted(prompt_options)}")
        prompt = {
            m: b.prompt_len(messages, prompt_options=prompt_options) if prompt_options else b.prompt_len(messages)
            for m, b in candidates.items() if not prompt_options or b.supports_chat_options
        }
        mapped = None
        if self.mapper is not None and not prompt_options and previous and previous != requested:
            cand = self.mapper.candidate(self.backends[previous], self.backends[requested], messages)
            if cand is not None:
                mapped = {requested: cand}
        coverage = None
        if previous and previous != requested:
            last_a = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=None)
            if last_a is not None:
                b = self.backends[requested]
                history = messages[: last_a + 1]
                t = b.warm_target(history, prompt_options=prompt_options) if prompt_options else b.warm_target(history)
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
        if on_decision:
            on_decision(decision)
        if decision.action == "mapped":
            self.mapper.mapper.apply(self.backends[previous], backend, messages)

        if backend.supports_chat_options:
            result = backend.generate(messages, max_tokens, on_token, options=options, on_delta=on_delta)
        else:
            def emit(piece: str) -> None:
                if on_token:
                    on_token(piece)
                if on_delta:
                    on_delta({"content": piece})

            result = backend.generate(messages, max_tokens, emit if on_delta else on_token)
        backend.latency.observe(result.prompt_tokens - result.cached_tokens, result.prompt_tokens, result.ttft_s)

        with self._lock:
            st = self._stats
            st["requests"] += 1
            st["actions"][decision.action] += 1
            st["ttft_s"][decision.action].append(result.ttft_s)
            st["ttft_s"]["all"].append(result.ttft_s)
            if decision.action in ("warm", "cold", "mapped"):
                st["ttft_s"]["switch"].append(result.ttft_s)
            # A delayed response can still be delivered to its caller. Only the
            # newest request in a live session may change its routing history.
            if self._closed or self._sessions.get(session) is not s or s.revision != revision:
                return ChatOutcome(result, decision, [])
            span = s.spans.pop(decision.model, None)
            if span:
                st["warm_used_tokens"] += max(0, min(result.cached_tokens, span[1]) - span[0])
            self.predictor.observe(session, s.requested, requested)
            s.previous, s.requested = decision.model, requested
            cancel = s.begin_warm() if auto_warm else None

        jobs: list[WarmJob] = []
        if cancel is not None:
            try:
                jobs = self._plan_warm(session, s, requested, cancel, [*messages, result.assistant_message],
                                       router_hint, prompt_options)
            except Exception:
                # A speculative backend's template can reject a valid reply.
                # Preserve the foreground result and expose the failure in stats.
                with self._lock:
                    self._stats["warm_errors"] += 1
        return ChatOutcome(result, decision, jobs)

    # -- warming -----------------------------------------------------------------
    def schedule_warm(self, session: str, messages: list[Message], router_hint: dict[str, float] | None = None,
                      *, prompt_options: dict | None = None) -> list[WarmJob]:
        """Plan and queue warm-ups of ``messages`` (a conversation ending with
        the assistant's latest reply). Called by :meth:`chat`; call it yourself
        if the reply the client keeps differs from what the model produced."""
        with self._lock:
            if self._closed:
                return []
            s = self._sessions[session]
            cancel = s.begin_warm()
            current = s.requested
        return self._plan_warm(session, s, current, cancel, messages, router_hint, prompt_options)

    def _plan_warm(self, session, s, current, cancel, messages, router_hint, prompt_options) -> list[WarmJob]:
        probs = self.predictor.predict(session, current, router_hint)
        jobs = (self.scheduler.plan(messages, self.backends, probs, prompt_options=prompt_options)
                if prompt_options else self.scheduler.plan(messages, self.backends, probs))
        with self._lock:
            if cancel.is_set():
                return []
            if self.background:
                for j in jobs:
                    self._enqueue(s, j, cancel)
            else:
                s.pending = list(jobs)
        return jobs

    def _enqueue(self, session: _Session, job: WarmJob, cancel: threading.Event) -> None:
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
                with self._lock:
                    self._stats["warm_errors"] += 1
            finally:
                with self._busy_cv:
                    self._busy -= 1
                    self._busy_cv.notify_all()

    def _run_job(self, s: _Session, job: WarmJob, should_stop, budget: float | None) -> WarmReport:
        b = self.backends[job.target.model]
        rep = b.warm(job.target, should_stop, budget)
        if rep.prefilled_tokens:
            b.latency.observe(rep.prefilled_tokens, rep.start_cached + rep.prefilled_tokens, rep.seconds)
        with self._lock:
            st = self._stats
            st["warm_jobs"] += 1
            st["warm_prefilled_tokens"] += rep.prefilled_tokens
            st["warm_seconds"] += rep.seconds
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
            s = self._sessions.get(session)
            if s is None:
                return []
            cancel = s.cancel
            jobs, s.pending = s.pending, []
        reports, left = [], seconds
        for j in jobs:
            if left <= 0 or cancel.is_set():
                break
            rep = self._run_job(s, j, cancel.is_set, left)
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
                    "errors": st["warm_errors"],
                },
            }
        out["backends"] = {m: b.stats() for m, b in self.backends.items()}
        return out

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for s in self._sessions.values():
                s.cancel.set()
            for q in self._queues.values():
                q.put(None)
        for worker in self._threads:
            worker.join()
        for backend in self.backends.values():
            backend.close()


def _summary(xs: list[float]) -> dict:
    if not xs:
        return {}
    ys = sorted(xs)
    pick = lambda q: ys[min(len(ys) - 1, int(round(q * (len(ys) - 1))))]
    return {"n": len(ys), "mean": sum(ys) / len(ys), "p50": statistics.median(ys), "p95": pick(0.95)}
