import random

import pytest

from warmswitch.prefix import ModelFormat
from warmswitch.templates import get_template
from warmswitch.tokenization import BPETokenizer, ByteTokenizer
from warmswitch.synthetic import synthetic_corpus


@pytest.fixture(scope="session")
def bpe():
    return BPETokenizer(synthetic_corpus(), vocab_size=512)


@pytest.fixture
def chatml():
    return ModelFormat(get_template("chatml"), ByteTokenizer())


def random_conversation(rng: random.Random, turns: int = 6, tool_calls: bool = True):
    words = "alpha beta gamma delta tool result plan <think> </think> error ok".split()
    text = lambda n: " ".join(rng.choice(words) for _ in range(n))
    msgs = [{"role": "system", "content": text(20)}, {"role": "user", "content": text(8)}]
    for i in range(turns):
        a = {"role": "assistant", "content": "<think>" + text(5) + "</think>" + text(6)}
        if tool_calls:
            a["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
        msgs.append(a)
        if i < turns - 1:
            msgs.append({"role": "tool", "content": text(10), "tool_call_id": f"c{i}"})
    return msgs
