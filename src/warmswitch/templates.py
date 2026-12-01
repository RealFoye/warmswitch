"""Chat templates: turn a list of messages into the exact text a model sees.

Prefix caching works on tokens, so what matters is the rendered text. Two
models looking at the same conversation see different text (different special
tokens, different tool formats), and some templates rewrite *earlier* turns
when a later turn is appended. :mod:`warmswitch.prefix` deals with that; this
module only renders.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

import jinja2

from .types import Message


class ChatTemplate(Protocol):
    name: str

    def render(self, messages: list[Message], add_generation_prompt: bool) -> str: ...


def _content(msg: Message) -> str:
    c = msg.get("content")
    if c is None:
        c = ""
    if isinstance(c, list):  # OpenAI content parts
        c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
    if msg.get("tool_calls"):
        calls = [
            {"name": t.get("function", {}).get("name"), "arguments": t.get("function", {}).get("arguments")}
            for t in msg["tool_calls"]
        ]
        c = (c + "\n" if c else "") + json.dumps(calls, ensure_ascii=False)
    return c


_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def _prepare(messages: list[Message], strip_reasoning: bool) -> list[dict[str, str]]:
    out = [{"role": m.get("role", "user"), "content": _content(m)} for m in messages]
    if strip_reasoning:
        # Like Qwen3: reasoning is kept only on assistant turns after the last
        # user message. Appending a new user turn therefore rewrites history.
        last_user = max((i for i, m in enumerate(out) if m["role"] == "user"), default=-1)
        for i, m in enumerate(out):
            if m["role"] == "assistant" and i < last_user:
                m["content"] = _THINK.sub("", m["content"])
    return out


class JinjaTemplate:
    def __init__(self, name: str, source: str, strip_reasoning: bool = False):
        self.name = name
        self.strip_reasoning = strip_reasoning
        env = jinja2.Environment(keep_trailing_newline=True, undefined=jinja2.StrictUndefined)
        self._tpl = env.from_string(source)

    def render(self, messages: list[Message], add_generation_prompt: bool) -> str:
        msgs = _prepare(messages, self.strip_reasoning)
        return self._tpl.render(messages=msgs, add_generation_prompt=add_generation_prompt)


CHATML = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

LLAMA3 = (
    "<|begin_of_text|>{% for m in messages %}<|start_header_id|>{{ 'ipython' if m.role == 'tool' else m.role }}"
    "<|end_header_id|>\n\n{{ m.content }}<|eot_id|>{% endfor %}"
    "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
)

BUILTIN = {
    "chatml": lambda: JinjaTemplate("chatml", CHATML),
    "llama3": lambda: JinjaTemplate("llama3", LLAMA3),
    # ChatML plus Qwen3-style removal of <think> blocks from older turns.
    "chatml-reasoning": lambda: JinjaTemplate("chatml-reasoning", CHATML, strip_reasoning=True),
}


def get_template(name: str) -> ChatTemplate:
    try:
        return BUILTIN[name]()
    except KeyError:
        raise ValueError(f"unknown template {name!r}; builtins: {sorted(BUILTIN)}") from None


class HFChatTemplate:
    """Uses a Hugging Face tokenizer's own chat template."""

    def __init__(self, tokenizer: Any, **kwargs: Any):
        self.tok = tokenizer
        self.name = getattr(tokenizer, "name_or_path", "hf")
        self.kwargs = kwargs

    def render(self, messages: list[Message], add_generation_prompt: bool) -> str:
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, **self.kwargs
        )
