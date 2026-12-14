import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from warmswitch.cli import main  # noqa: E402
from warmswitch.config import build  # noqa: E402
from warmswitch.server import create_app  # noqa: E402

CONFIG = {
    "backends": [
        {"name": "planner", "type": "sim", "template": "chatml", "b": 4e-4},
        {"name": "executor", "type": "sim", "template": "llama3"},
    ],
    "router": {"type": "rules", "default": "planner", "rules": [{"last_role": "tool", "model": "executor"}]},
    "gateway": {"background": True},
}


@pytest.fixture
def client():
    gw = build(CONFIG)
    yield TestClient(create_app(gw))
    gw.close()


def test_models(client):
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["auto", "planner", "executor"]


def test_chat_non_stream(client):
    r = client.post("/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                    headers={"X-Session-Id": "s1"})
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert r.headers["x-warmswitch-model"] == "planner"
    assert body["warmswitch"]["action"] == "same"
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": body["choices"][0]["message"]["content"]},
            {"role": "tool", "content": "result"}]
    r2 = client.post("/v1/chat/completions", json={"model": "auto", "messages": msgs}, headers={"X-Session-Id": "s1"})
    assert r2.headers["x-warmswitch-requested"] == "executor"
    assert client.get("/warmswitch/stats").json()["requests"] == 2


def test_chat_stream(client):
    with client.stream("POST", "/v1/chat/completions", json={"model": "executor", "stream": True,
                       "messages": [{"role": "user", "content": "hi"}]}) as r:
        lines = [l for l in r.iter_lines() if l.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    last = json.loads(lines[-2][5:])
    assert last["warmswitch"]["model"] == "executor" and "usage" in last


def test_sim_backend_ignores_sampling_params(client):
    msgs = [{"role": "user", "content": "hi"}]
    r = client.post("/v1/chat/completions", json={"model": "planner", "messages": msgs, "temperature": 0.2,
                                                  "top_p": 0.9, "seed": 7, "stop": None})
    assert r.status_code == 200 and r.json()["model"] == "planner"
    with client.stream("POST", "/v1/chat/completions", json={"model": "auto", "stream": True, "temperature": 0,
                       "messages": msgs}) as r:
        assert r.status_code == 200
        lines = [l for l in r.iter_lines() if l.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
    r = client.post("/v1/chat/completions", json={"model": "planner", "messages": msgs, "tools": tools})
    assert r.status_code == 400 and "tools" in r.json()["detail"]


def test_unknown_model(client):
    r = client.post("/v1/chat/completions", json={"model": "nope", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 404


def test_cli_trace_and_replay(tmp_path, capsys):
    trace = tmp_path / "t.json"
    cfg = tmp_path / "c.json"
    assert main(["trace", "--steps", "6", "--out", str(trace)]) == 0
    cfg.write_text(json.dumps(dict(CONFIG, gateway={"background": False})))
    assert main(["replay", "--config", str(cfg), "--trace", str(trace), "--max-tokens", "2"]) == 0
    out = capsys.readouterr().out
    assert '"requests": 6' in out


@pytest.mark.parametrize("stream", [False, True])
def test_tool_calls_survive_gateway_and_warm_the_follow_up(stream):
    import httpx

    from warmswitch import FixedRouter, SchedulerConfig, WarmScheduler, WarmSwitch
    from warmswitch.backends.openai_compat import OpenAICompatBackend

    received = []
    first = {"index": 0, "type": "function", "id": "call_1", "function": {"name": "weather", "arguments": '{"city":'}}
    second = {"index": 1, "type": "function", "id": "call_2", "function": {"name": "time", "arguments": "{}"}}
    last = {"index": 0, "function": {"arguments": '"上海"}'}}
    deltas = [{"role": "assistant"}, {"reasoning_content": "Check both."},
              {"tool_calls": [first, second]}, {"tool_calls": [last]}]
    tools = [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
             for name in ("weather", "time")]

    def serve(request):
        body = json.loads(request.content)
        received.append(body)
        usage = {"prompt_tokens": 130, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 0}}
        if not body.get("stream"):
            return httpx.Response(200, json={"usage": usage})
        chunks = [{"choices": [{"index": 0, "delta": d}]} for d in deltas]
        chunks += [{"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                   {"choices": [], "usage": usage}]
        return httpx.Response(200, text="".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n")

    with httpx.Client(base_url="http://up/v1", transport=httpx.MockTransport(serve)) as upstream:
        backend = OpenAICompatBackend("executor", "http://up/v1", client=upstream,
                                      warm_client_factory=lambda: httpx.AsyncClient(
                                          base_url="http://up/v1", transport=httpx.MockTransport(serve)))
        gw = WarmSwitch([backend], router=FixedRouter("executor"), background=False,
                        scheduler=WarmScheduler(SchedulerConfig(mode="all", min_tokens=1)))
        msgs = [{"role": "user", "content": "What time is it and what is the weather?"}]
        options = {"tools": tools, "tool_choice": "required", "parallel_tool_calls": True}
        with TestClient(create_app(gw)) as client:
            r = client.post("/v1/chat/completions", json={"model": "auto", "messages": msgs, "stream": stream,
                            "stream_options": {"include_usage": True}, "temperature": 0, **options})
            assert r.status_code == 200 and r.headers["x-warmswitch-model"] == "executor"
            expected_calls = [{k: v for k, v in call.items() if k != "index"} for call in (first, second)]
            expected_calls[0]["function"] = {"name": "weather", "arguments": '{"city":"上海"}'}
            if stream:
                lines = [line[6:] for line in r.iter_lines() if line.startswith("data: ")]
                assert lines[-1] == "[DONE]"
                chunks = [json.loads(line) for line in lines[:-1]]
                assert all(c["model"] == "executor" for c in chunks)
                assert [c["choices"][0]["delta"] for c in chunks[:-2]] == deltas
                assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"
                assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == 20
            else:
                choice, = r.json()["choices"]
                assert choice["finish_reason"] == "tool_calls"
                assert choice["message"] == {"role": "assistant", "content": None, "tool_calls": expected_calls,
                                             "reasoning_content": "Check both."}
            assert received[0]["temperature"] == 0 and all(received[0][k] == v for k, v in options.items())
            report, = gw.idle("default", 5)
            assert report.completed
            warm = received[-1]
            assert warm["max_tokens"] == 1 and all(warm[k] == v for k, v in options.items())
            assert warm["messages"][-1]["tool_calls"] == expected_calls
            assert warm["messages"][-1]["reasoning_content"] == "Check both."
            nxt = [*warm["messages"], {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}]
            assert backend.prompt_len(nxt, prompt_options=options)[1] == 130
            assert backend.prompt_len(nxt, prompt_options={"tools": tools[:1]})[1] == 0
        gw.close()


@pytest.mark.parametrize("extra", [{"max_tokens": 0}, {"max_tokens": -1, "stream": True}, {"n": 2}, {"user": ["s"]}])
def test_invalid_request_returns_client_error(client, extra):
    r = client.post("/v1/chat/completions", json={"model": "planner", "messages": [{"role": "user", "content": "hi"}], **extra})
    assert r.status_code == 400


@pytest.fixture
def upstream_client():
    import httpx

    from warmswitch import WarmSwitch
    from warmswitch.backends.openai_compat import OpenAICompatBackend

    replies = []
    transport = httpx.MockTransport(lambda req: replies.pop(0))
    with httpx.Client(base_url="http://fake/v1", transport=transport) as upstream:
        gw = WarmSwitch([OpenAICompatBackend("m", "http://fake/v1", client=upstream)], background=False)
        with TestClient(create_app(gw), raise_server_exceptions=False) as client:
            def send(status, text, stream=True):
                replies.append(httpx.Response(status, text=text))
                return client.post("/v1/chat/completions", json={
                    "model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": stream,
                })
            yield send
        gw.close()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status, text, expected", [
    (429, "busy", 429),
    (503, "unavailable", 502),
    (200, "data: broken\n\n", 502),
    (200, 'data: {"choices":"oops"}\n\n', 502),
    (200, 'data: {"choices":[{"finish_reason":"stop"}],"usage":{"completion_tokens":"oops"}}\n\n', 502),
    (200, 'data: {"error":{"message":"internal details"}}\n\n', 502),
])
def test_upstream_failure_before_first_delta_returns_http_error(upstream_client, stream, status, text, expected):
    response = upstream_client(status, text, stream)
    assert response.status_code == expected
    assert "detail" in response.json() and "internal details" not in response.text


def test_stream_preserves_first_delta_and_reports_late_error(upstream_client):
    response = upstream_client(200, 'data: {"choices":[{"delta":{"content":"first"}}]}\n\ndata: broken\n\n')
    assert response.status_code == 200
    lines = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
    role, first, error = [json.loads(line) for line in lines[:-1]]
    assert role["choices"][0]["delta"] == {"role": "assistant"}
    assert first["choices"][0]["delta"] == {"content": "first"}
    assert "error" in error and lines[-1] == "[DONE]"


def test_stream_handles_completion_without_text(upstream_client):
    response = upstream_client(200, 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
    assert response.status_code == 200
    lines = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
    assert json.loads(lines[-2])["choices"][0]["finish_reason"] == "stop"
    assert lines[-1] == "[DONE]"


@pytest.mark.parametrize("extra", [
    {"stream": "false"}, {"n": True}, {"model": []}, {"user": []},
    {"stream_options": []}, {"stream": True, "stream_options": {"include_usage": "false"}},
])
def test_wrong_control_field_types_do_not_trigger_generation(client, extra):
    response = client.post("/v1/chat/completions", json={
        "model": "planner", "messages": [{"role": "user", "content": "hi"}], **extra,
    })
    assert response.status_code == 400
    assert client.get("/warmswitch/stats").json()["requests"] == 0


def test_replay_closes_gateway_on_invalid_trace(tmp_path, monkeypatch):
    gw = build(CONFIG)
    monkeypatch.setattr("warmswitch.config.build", lambda config: gw)
    bad = tmp_path / "bad.json"
    bad.write_text("invalid")
    try:
        with pytest.raises(json.JSONDecodeError):
            main(["replay", "--config", "sim", "--trace", str(bad)])
        assert all(not worker.is_alive() for worker in gw._threads)
    finally:
        gw.close()
