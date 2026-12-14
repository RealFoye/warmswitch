"""OpenAI-compatible HTTP front end.

``POST /v1/chat/completions`` with ``"model": "auto"`` lets the router pick;
any backend name forces that model (warm-ups still run for the others).
The session is taken from the ``X-Session-Id`` header, else the ``user``
field, else ``"default"``. The decision is returned in ``x-warmswitch-*``
headers and, for non-streaming calls, in a ``warmswitch`` field.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from .gateway import WarmSwitch
from .types import CHAT_OPTIONS, ChatRequestError

AUTO = {"auto", "warmswitch", "warmswitch/auto"}


def create_app(gw: WarmSwitch):
    app = FastAPI(title="warmswitch")

    def _session(req: Request, body: dict) -> str:
        user = body.get("user")
        if user is not None and not isinstance(user, str):
            raise HTTPException(400, "user must be a string")
        return req.headers.get("x-session-id") or user or "default"

    def _headers(o) -> dict[str, str]:
        d, r = o.decision, o.result
        return {
            "x-warmswitch-action": d.action,
            "x-warmswitch-model": d.model,
            "x-warmswitch-requested": d.requested_model,
            "x-warmswitch-cached-tokens": str(r.cached_tokens),
            "x-warmswitch-prompt-tokens": str(r.prompt_tokens),
            "x-warmswitch-ttft-ms": f"{r.ttft_s * 1000:.1f}",
        }

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        names = ["auto", *gw.backends]
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "warmswitch"} for n in names]}

    @app.get("/warmswitch/stats")
    def stats() -> dict[str, Any]:
        return gw.stats()

    @app.post("/warmswitch/sessions/{session}/end")
    def end(session: str) -> dict[str, str]:
        gw.end_session(session)
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        try:
            body = await req.json()
        except (ValueError, UnicodeError) as exc:
            raise HTTPException(400, "invalid JSON body") from exc
        if not isinstance(body, dict):
            raise HTTPException(400, "request body must be an object")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(400, "messages must be a non-empty list")
        if any(not isinstance(m, dict) or not isinstance(m.get("role"), str) for m in messages):
            raise HTTPException(400, "each message must be an object with a role")
        model = body.get("model")
        if model is not None and not isinstance(model, str):
            raise HTTPException(400, "model must be a string")
        model = model or "auto"
        if model not in AUTO and model not in gw.backends:
            raise HTTPException(404, f"unknown model {model!r}")
        if model in AUTO and gw.router is None:
            raise HTTPException(400, "no router configured; name a model")
        forced = None if model in AUTO else model
        session = _session(req, body)
        if body.get("stream") is not None and not isinstance(body["stream"], bool):
            raise HTTPException(400, "stream must be a boolean")
        max_tokens = body.get("max_tokens", body.get("max_completion_tokens"))
        control = {"model", "messages", "max_tokens", "max_completion_tokens", "user", "stream", "stream_options", "n"}
        unknown = body.keys() - CHAT_OPTIONS - control
        n = body.get("n", 1)
        if unknown or type(n) is not int or n != 1:
            raise HTTPException(400, f"unsupported fields {sorted(unknown)}" if unknown else "only n=1 is supported")
        options = {k: v for k, v in body.items() if k in CHAT_OPTIONS and v is not None}
        stream_options = body.get("stream_options")
        if stream_options is None:
            stream_options = {}
        if not isinstance(stream_options, dict):
            raise HTTPException(400, "stream_options must be an object")
        if stream_options.get("include_usage") is not None and not isinstance(stream_options["include_usage"], bool):
            raise HTTPException(400, "stream_options.include_usage must be a boolean")
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        def http_error(exc: Exception) -> HTTPException:
            if isinstance(exc, ChatRequestError):
                return HTTPException(400, str(exc))
            if isinstance(exc, httpx.HTTPStatusError) and 400 <= exc.response.status_code < 500:
                return HTTPException(exc.response.status_code, "upstream rejected the request")
            return HTTPException(502, "model backend failed to complete the request")

        if not body.get("stream"):
            try:
                o = await run_in_threadpool(gw.chat, messages, session, forced, max_tokens, options=options)
            except (ChatRequestError, httpx.HTTPError) as exc:
                raise http_error(exc) from exc
            r = o.result
            payload = {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": r.model,
                "choices": [{"index": 0, "message": r.assistant_message, "finish_reason": r.finish_reason}],
                "usage": {
                    "prompt_tokens": r.prompt_tokens,
                    "completion_tokens": r.completion_tokens,
                    "total_tokens": r.prompt_tokens + r.completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": r.cached_tokens},
                },
                "warmswitch": o.decision.to_dict(),
            }
            return JSONResponse(payload, headers=_headers(o))

        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def publish(kind, value):
            loop.call_soon_threadsafe(q.put_nowait, (kind, value))

        def run() -> None:
            try:
                o = gw.chat(messages, session, forced, max_tokens, options=options,
                            on_delta=lambda delta: publish("delta", delta),
                            on_decision=lambda decision: publish("decision", decision))
                publish("done", o)
            except Exception as exc:
                publish("err", exc)

        threading.Thread(target=run, daemon=True).start()
        kind, decision = await q.get()
        if kind == "err":
            raise http_error(decision)
        # The routing decision precedes the upstream request. Do not commit
        # HTTP 200 until there is a delta or a successful empty completion.
        first = await q.get()
        if first[0] == "err":
            raise http_error(first[1])

        async def events():
            def chunk(delta: dict, finish=None, extra=None) -> str:
                c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": decision.model,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                if extra:
                    c.update(extra)
                return "data: " + json.dumps(c, ensure_ascii=False) + "\n\n"

            yield chunk({"role": "assistant"})
            kind, val = first
            while True:
                if kind == "delta":
                    yield chunk(val)
                    kind, val = await q.get()
                elif kind == "err":
                    yield "data: " + json.dumps({"error": {"message": http_error(val).detail}}) + "\n\n"
                    break
                else:
                    r = val.result
                    usage = {"prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                             "total_tokens": r.prompt_tokens + r.completion_tokens,
                             "prompt_tokens_details": {"cached_tokens": r.cached_tokens}}
                    if stream_options.get("include_usage"):
                        yield chunk({}, r.finish_reason, {"warmswitch": val.decision.to_dict()})
                        yield chunk({}, extra={"choices": [], "usage": usage})
                    else:
                        yield chunk({}, r.finish_reason, {"usage": usage, "warmswitch": val.decision.to_dict()})
                    break
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream", headers={
            "x-warmswitch-model": decision.model, "x-warmswitch-action": decision.action,
            "x-warmswitch-requested": decision.requested_model,
        })

    return app
