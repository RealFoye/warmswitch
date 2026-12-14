import json

import httpx
import pytest

from warmswitch.backends.openai_compat import OpenAICompatBackend


class FakeServer:
    """Pretends to be vLLM with prefix caching: cached = tokens of the longest
    previously seen message prefix."""

    def __init__(self):
        self.requests = []
        self.seen: list[list] = []

    def tokens(self, msgs):
        return sum(len(json.dumps(m)) // 4 for m in msgs)

    def cached(self, msgs):
        best = 0
        for s in self.seen:
            k = 0
            while k < min(len(s), len(msgs)) and s[k] == msgs[k]:
                k += 1
            best = max(best, self.tokens(msgs[:k]))
        return best

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        msgs = body["messages"]
        usage = {"prompt_tokens": self.tokens(msgs), "completion_tokens": 2,
                 "prompt_tokens_details": {"cached_tokens": self.cached(msgs)}}
        self.seen.append(msgs)
        if body.get("stream"):
            chunks = [{"choices": [{"delta": {"content": "he"}}]}, {"choices": [{"delta": {"content": "llo"}, "finish_reason": "stop"}]},
                      {"choices": [], "usage": usage}]
            text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "h"}}], "usage": usage})


def make():
    srv = FakeServer()
    client = httpx.Client(base_url="http://fake/v1", transport=httpx.MockTransport(srv))
    return srv, OpenAICompatBackend("qwen", "http://fake/v1", model="Qwen/Qwen3-8B", client=client,
                                    warm_client_factory=lambda: httpx.AsyncClient(base_url="http://fake/v1", transport=httpx.MockTransport(srv)))


MSGS = [{"role": "system", "content": "s" * 400}, {"role": "user", "content": "go"}]


def test_generate_streams_and_reads_cached_tokens():
    srv, b = make()
    seen = []
    r = b.generate(MSGS, 4, on_token=seen.append)
    assert r.text == "hello" and seen == ["he", "llo"]
    assert srv.requests[0]["stream"] and srv.requests[0]["stream_options"] == {"include_usage": True}
    assert r.prompt_tokens == srv.tokens(MSGS) and r.cached_tokens == 0


def test_warm_request_shape_and_ledger():
    srv, b = make()
    conv = MSGS + [{"role": "assistant", "content": "plan"}]
    t = b.warm_target(conv)
    assert b.cached_len(t) == 0
    rep = b.warm(t, lambda: False)
    body = srv.requests[-1]
    assert body["max_tokens"] == 1 and body["add_generation_prompt"] is False and body["model"] == "Qwen/Qwen3-8B"
    assert rep.completed
    assert b.cached_len(t) == srv.tokens(conv)
    total, cached = b.prompt_len(conv + [{"role": "tool", "content": "r"}])
    assert cached == srv.tokens(conv) and total >= cached
    # Server-side ground truth: the next real request hits what was warmed.
    r = b.generate(conv + [{"role": "tool", "content": "r"}], 2)
    assert r.cached_tokens == srv.tokens(conv)


def test_warm_skipped_when_already_cached():
    srv, b = make()
    conv = MSGS + [{"role": "assistant", "content": "plan"}]
    b.warm(b.warm_target(conv), lambda: False)
    n = len(srv.requests)
    b.warm(b.warm_target(conv), lambda: False)
    assert len(srv.requests) == n


def test_remote_jobs_require_an_exact_backend_when_a_hard_cap_is_set():
    from warmswitch.scheduler import SchedulerConfig, WarmScheduler

    srv, b = make()
    plan = WarmScheduler(SchedulerConfig(mode="all", max_tokens_per_job=32)).plan
    assert plan(MSGS, {"qwen": b}, {}) == []
    assert not srv.requests


def test_warm_cancels_pending_http_request_and_does_not_claim_cache():
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    for trigger in ("stop", "deadline", "foreground"):
        started, aborted, stop = threading.Event(), threading.Event(), threading.Event()

        async def delayed(request):
            started.set()
            try:
                await asyncio.sleep(3)
                raise AssertionError("warm request ran beyond cancellation")
            except asyncio.CancelledError:
                aborted.set()
                raise

        srv = FakeServer()
        with httpx.Client(base_url="http://fake/v1", transport=httpx.MockTransport(srv)) as client:
            b = OpenAICompatBackend("m", "http://fake/v1", client=client,
                                    warm_client_factory=lambda: httpx.AsyncClient(
                                        base_url="http://fake/v1", transport=httpx.MockTransport(delayed)))
            target = b.warm_target(MSGS)
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(b.warm, target, stop.is_set, 0.15 if trigger == "deadline" else None)
                assert started.wait(2)
                if trigger == "foreground":
                    b.generate([{"role": "user", "content": "hi"}], 1)
                elif trigger == "stop":
                    stop.set()
                report = pending.result(timeout=2)
            assert aborted.is_set()
            assert not report.completed and report.prefilled_tokens == b.cached_len(target) == 0
            assert b.stats()["reported"]["warm_cancelled"] == 1


def test_sync_only_custom_client_keeps_warm_traffic_off_the_network():
    with httpx.Client(base_url="http://fake/v1", transport=httpx.MockTransport(FakeServer())) as client:
        b = OpenAICompatBackend("qwen", "http://fake/v1", client=client)
        assert not b.can_warm
        assert not b.warm(b.warm_target(MSGS), lambda: False).completed
        b.close()
        assert not client.is_closed


@pytest.mark.parametrize("reply", [
    {"error": {"message": "busy"}},
    {},
    {"usage": {"prompt_tokens": -1}},
    {"usage": {"prompt_tokens": 2, "prompt_tokens_details": {"cached_tokens": 9}}},
])
def test_failed_warm_response_does_not_populate_cache(reply):
    def serve(request):
        return httpx.Response(200, json=reply)

    transport = httpx.MockTransport(serve)
    with httpx.Client(base_url="http://fake/v1", transport=transport) as client:
        backend = OpenAICompatBackend("m", "http://fake/v1", client=client,
                                     warm_client_factory=lambda: httpx.AsyncClient(
                                         base_url="http://fake/v1", transport=transport))
        target = backend.warm_target(MSGS)
        with pytest.raises(httpx.RemoteProtocolError):
            backend.warm(target, lambda: False)
        assert backend.cached_len(target) == 0
        assert backend.stats()["reported"]["warm_requests"] == 0
