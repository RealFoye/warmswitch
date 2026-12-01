import random

import pytest

from conftest import random_conversation
from warmswitch.prefix import ModelFormat, expected_next_roles, lcp, stable_prefix
from warmswitch.templates import get_template
from warmswitch.tokenization import ByteTokenizer


def test_lcp():
    assert lcp([1, 2, 3], [1, 2, 4]) == 2
    assert lcp([], [1]) == 0
    assert lcp([1, 2], [1, 2, 3]) == 2
    assert lcp([5], [6]) == 0


@pytest.mark.parametrize("template", ["chatml", "llama3", "chatml-reasoning"])
@pytest.mark.parametrize("tok", ["byte", "bpe"])
def test_stable_prefix_is_prefix_of_next_request(template, tok, bpe):
    """The invariant warm-ups rely on: what we prefill now is a prefix of the
    next request, whatever the tool returns."""
    fmt = ModelFormat(get_template(template), ByteTokenizer() if tok == "byte" else bpe)
    rng = random.Random(7)
    for trial in range(20):
        msgs = random_conversation(rng, turns=rng.randint(1, 5))
        sp = stable_prefix(fmt, msgs)
        nxt = msgs + [{"role": "tool", "content": rng.choice(["ok", "{", "x y z", "beta"]) + str(trial), "tool_call_id": "c"}]
        ids = fmt.encode(nxt, add_generation_prompt=True)
        assert ids[: len(sp)] == sp
        assert len(sp) > 0.8 * len(fmt.encode(msgs, False))  # and it is most of the conversation


def test_reasoning_template_needs_role_aware_probes():
    """Qwen3-style templates drop <think> from older turns when a *user* turn
    arrives, but not after a tool result. Probing for the wrong role would
    either warm too little or warm tokens that never match."""
    fmt = ModelFormat(get_template("chatml-reasoning"), ByteTokenizer())
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "<think>long reasoning</think>answer", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]},
    ]
    assert expected_next_roles(msgs) == ("tool",)
    after_tool = stable_prefix(fmt, msgs)
    after_user = stable_prefix(fmt, msgs, next_roles=("user",))
    assert len(after_tool) > len(after_user)
    # The user-probe prefix stops before the rewritten assistant turn.
    nxt = fmt.encode(msgs + [{"role": "user", "content": "more"}], True)
    assert nxt[: len(after_user)] == after_user
    assert nxt[: len(after_tool)] != after_tool


def test_bpe_boundary_is_excluded(bpe):
    fmt = ModelFormat(get_template("chatml"), bpe)
    msgs = [{"role": "user", "content": "the function returns"}, {"role": "assistant", "content": "retry timeout handler"}]
    base = fmt.encode(msgs, False)
    sp = stable_prefix(fmt, msgs)
    assert len(sp) <= len(base)
    for cont in ["request", "response status", "{"]:
        ids = fmt.encode(msgs + [{"role": "tool", "content": cont}], True)
        assert ids[: len(sp)] == sp
