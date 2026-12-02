import threading
import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from warmswitch import SchedulerConfig, WarmScheduler, WarmSwitch  # noqa: E402
from warmswitch.backends.local import LocalBackend, random_model  # noqa: E402
from warmswitch.prefix import ModelFormat  # noqa: E402
from warmswitch.templates import get_template  # noqa: E402
from warmswitch.tokenization import ByteTokenizer  # noqa: E402


def backend(name="m", template="chatml", chunk=64, seed=0):
    return LocalBackend(name, random_model("tiny", 256, seed=seed), ModelFormat(get_template(template), ByteTokenizer()), chunk_size=chunk)


CONV = [
    {"role": "system", "content": "you are a careful agent " * 20},
    {"role": "user", "content": "fix the loader"},
    {"role": "assistant", "content": "reading file", "tool_calls": [{"function": {"name": "read_file", "arguments": "{}"}}]},
]


def test_cache_hit_is_exact():
    b = backend()
    b.generate(CONV[:2], 2)
    nxt = CONV + [{"role": "tool", "content": "def load(): ..."}]
    hit, n = b.first_token_logits(nxt, use_cache=True)
    full, _ = b.first_token_logits(nxt, use_cache=False)
    assert n > 100
    assert torch.allclose(hit, full, atol=1e-4)


def test_warm_then_serve_hits_cache_exactly():
    b = backend()
    target = b.warm_target(CONV)
    rep = b.warm(target, lambda: False)
    assert rep.completed and rep.prefilled_tokens == target.n_tokens
    nxt = CONV + [{"role": "tool", "content": "def load(): ..."}]
    r = b.generate(nxt, 1)
    assert r.cached_tokens == target.n_tokens
    hit, _ = b.first_token_logits(nxt, use_cache=True)
    full, _ = b.first_token_logits(nxt, use_cache=False)
    assert torch.allclose(hit, full, atol=1e-4)


def test_serving_preempts_warmup():
    b = backend(chunk=16)
    long = [{"role": "system", "content": "x" * 20000}, {"role": "user", "content": "go"}]
    target = b.warm_target(long)
    reports = []
    t = threading.Thread(target=lambda: reports.append(b.warm(target, lambda: False)))
    t.start()
    deadline = time.monotonic() + 10
    while b.prefilled["warm"] == 0 and time.monotonic() < deadline:  # wait until the warm-up is under way
        time.sleep(0.001)
    b.generate([{"role": "user", "content": "urgent"}], 1)
    t.join(30)
    assert reports and not reports[0].completed
    assert 0 < reports[0].prefilled_tokens < target.n_tokens
    # Partial progress was kept: a second warm-up starts where the first stopped.
    rep2 = b.warm(target, lambda: True)  # stop at once: only report where it starts
    assert rep2.start_cached == reports[0].start_cached + reports[0].prefilled_tokens


def test_gateway_background_warms_other_model():
    a, e = backend("a"), backend("e", template="llama3", seed=1)
    gw = WarmSwitch([a, e], scheduler=WarmScheduler(SchedulerConfig(mode="all")), background=True, serial_warmup=True)
    o = gw.chat(CONV[:2], model="a", max_tokens=2)
    assert {j.target.model for j in o.warm_jobs} == {"a", "e"} or {j.target.model for j in o.warm_jobs} == {"e"}
    assert gw.wait_idle(60)
    nxt = CONV[:2] + [{"role": "assistant", "content": o.result.text}, {"role": "tool", "content": "r"}]
    o2 = gw.chat(nxt, model="e", max_tokens=2)
    assert o2.decision.action == "warm"
    # Only the new tool turn and the generation header are left to prefill.
    new_turn = len(e.fmt.encode(nxt, True)) - len(e.fmt.encode(nxt[:-1], False))
    assert o2.result.prompt_tokens - o2.result.cached_tokens <= new_turn
    gw.close()


def test_local_warm_limit_smaller_than_a_chunk():
    b = backend(chunk=64)
    target = b.warm_target(CONV)
    target.max_new_tokens = 13
    for start in (0, 13):
        rep = b.warm(target, lambda: False)
        assert rep.start_cached == start and rep.prefilled_tokens == 13
        assert b.cached_len(target) == start + 13 and not rep.completed
