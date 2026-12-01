"""Agent traces: a recorded loop of routed steps, and a replayer.

A trace is JSON::

    {"name": "...",
     "messages": [system, user, ...],          # the opening of the conversation
     "steps": [
        {"model": "planner",                    # what the router picked
         "assistant": "...",                    # what was said (kept verbatim)
         "tool_call": {"name": ..., "arguments": "..."},  # optional
         "tool": "...",                         # tool output appended after it
         "tool_seconds": 1.2},                  # how long the tool ran
        ...]}

Replaying sends each step's request to the gateway with the recorded model
forced, keeps the *recorded* assistant text in the history (so every policy
sees the same conversation, whatever the stand-in model generates), then waits
``tool_seconds`` — in real time in background mode, or by calling
:meth:`WarmSwitch.idle` in synchronous mode.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

from .gateway import WarmSwitch
from .synthetic import synthetic_corpus, text as _text, WORDS as _WORDS  # noqa: F401
from .types import Message


@dataclass
class StepRecord:
    index: int
    model: str
    action: str
    prompt_tokens: int
    cached_tokens: int
    ttft_s: float
    est_ttft_s: float


def load_trace(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def replay(gw: WarmSwitch, trace: dict, session: str = "replay", max_tokens: int = 8, time_scale: float = 1.0) -> list[StepRecord]:
    messages: list[Message] = [dict(m) for m in trace["messages"]]
    out = []
    for i, step in enumerate(trace["steps"]):
        o = gw.chat(messages, session=session, model=step["model"], max_tokens=max_tokens, auto_warm=False)
        r, d = o.result, o.decision
        out.append(StepRecord(i, d.model, d.action, r.prompt_tokens, r.cached_tokens, r.ttft_s, d.est_ttft_s))
        reply: Message = {"role": "assistant", "content": step["assistant"]}
        if step.get("tool_call"):
            call = step["tool_call"]
            reply["tool_calls"] = [{"id": f"call_{i}", "type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}]
        messages.append(reply)
        if step.get("tool") is not None:
            # Warm the conversation the client will actually send next.
            gw.schedule_warm(session, messages)
            messages.append({"role": "tool", "content": step["tool"], "tool_call_id": f"call_{i}"})
            gap = float(step.get("tool_seconds", 0.0)) * time_scale
            if gw.background:
                time.sleep(gap)
            else:
                gw.idle(session, gap)
    gw.end_session(session)
    return out


def synthetic_trace(
    steps: int = 24,
    seed: int = 0,
    system_words: int = 400,
    planner: str = "planner",
    executor: str = "executor",
    exec_run: tuple[int, int] = (1, 3),
    tool_seconds: tuple[float, float] = (0.8, 2.5),
    tool_words: tuple[int, int] = (40, 160),
    reviewer: str | None = None,
    review_prob: float = 0.35,
) -> dict:
    """A planner/executor coding-agent loop: the planner decides, the executor
    runs 1-3 tool steps, then control returns to the planner. With
    ``reviewer`` set, an executor step that applied a patch is followed by a
    review step on that model with probability ``review_prob``."""
    rng = random.Random(seed)
    tools = json.dumps(
        [
            {"name": "read_file", "parameters": {"path": "string"}},
            {"name": "run_tests", "parameters": {"selector": "string"}},
            {"name": "apply_patch", "parameters": {"diff": "string"}},
        ]
    )
    messages = [
        {"role": "system", "content": "You are a coding agent. Tools: " + tools + "\n" + _text(rng, system_words)},
        {"role": "user", "content": "Fix the failing loader tests. " + _text(rng, 40)},
    ]
    out, model, left = [], planner, 0
    for _ in range(steps):
        if model == reviewer:
            assistant = "Review: " + _text(rng, rng.randint(20, 40))
            call = {"name": "post_review", "arguments": json.dumps({"verdict": rng.choice(["approve", "changes"])})}
        elif model == planner:
            assistant = "<think>" + _text(rng, rng.randint(30, 60)) + "</think>\nPlan: " + _text(rng, rng.randint(15, 30))
            call = {"name": "update_plan", "arguments": json.dumps({"next": _text(rng, 6)})}
        else:
            assistant = ""
            call = {"name": rng.choice(["read_file", "run_tests", "apply_patch"]), "arguments": json.dumps({"arg": _text(rng, 6)})}
        out.append(
            {
                "model": model,
                "assistant": assistant,
                "tool_call": call,
                "tool": _text(rng, rng.randint(*tool_words)),
                "tool_seconds": round(rng.uniform(*tool_seconds), 2),
            }
        )
        if model == planner:
            model, left = executor, rng.randint(*exec_run)
        elif model == reviewer:
            model = planner
        else:
            left -= 1
            if reviewer and call["name"] == "apply_patch" and rng.random() < review_prob:
                model = reviewer
            elif left <= 0:
                model = planner
    return {"name": f"synthetic-coding-agent-seed{seed}", "messages": messages, "steps": out}

