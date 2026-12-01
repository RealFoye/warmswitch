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

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from .gateway import WarmSwitch

AUTO = {"auto", "warmswitch", "warmswitch/auto"}


def create_app(gw: WarmSwitch):
    app = FastAPI(title="warmswitch")

    def _session(req: Request, body: dict) -> str:
        return req.headers.get("x-session-id") or body.get("user") or "default"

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
        body = await req.json()
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(400, "messages must be a non-empty list")
        model = body.get("model") or "auto"
        if model not in AUTO and model not in gw.backends:
            raise HTTPException(404, f"unknown model {model!r}")
        if model in AUTO and gw.router is None:
            raise HTTPException(400, "no router configured; name a model")
        forced = None if model in AUTO else model
        session = _session(req, body)
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        if not body.get("stream"):
            o = await run_in_threadpool(gw.chat, messages, session, forced, max_tokens)
            r = o.result
            payload = {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": r.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": r.text}, "finish_reason": r.finish_reason}],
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

        def run() -> None:
            try:
                o = gw.chat(messages, session, forced, max_tokens, on_token=lambda t: loop.call_soon_threadsafe(q.put_nowait, ("tok", t)))
                loop.call_soon_threadsafe(q.put_nowait, ("done", o))
            except Exception as e:  # surfaced to the client as an error event
                loop.call_soon_threadsafe(q.put_nowait, ("err", str(e)))

        threading.Thread(target=run, daemon=True).start()

        async def events():
            def chunk(delta: dict, finish=None, extra=None) -> str:
                c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                if extra:
                    c.update(extra)
                return "data: " + json.dumps(c, ensure_ascii=False) + "\n\n"

            yield chunk({"role": "assistant"})
            while True:
                kind, val = await q.get()
                if kind == "tok":
                    yield chunk({"content": val})
                elif kind == "err":
                    yield "data: " + json.dumps({"error": {"message": val}}) + "\n\n"
                    break
                else:
                    r = val.result
                    usage = {"prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                             "total_tokens": r.prompt_tokens + r.completion_tokens,
                             "prompt_tokens_details": {"cached_tokens": r.cached_tokens}}
                    yield chunk({}, r.finish_reason, {"usage": usage, "warmswitch": val.decision.to_dict()})
                    break
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app
