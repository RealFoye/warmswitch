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
