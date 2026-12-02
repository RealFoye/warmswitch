import pytest

from warmswitch import RetentionGate, SchedulerConfig, TableMapper, WarmScheduler, WarmSwitch
from warmswitch.backends.sim import SimBackend
from warmswitch.prefix import ModelFormat
from warmswitch.router import RuleRouter
from warmswitch.templates import get_template
from warmswitch.tokenization import ByteTokenizer
from warmswitch.trace import replay, synthetic_trace
from warmswitch.types import ChatRequestError


def make(mode="predict", **kw):
    a = SimBackend("planner", b=4e-4)
    b = SimBackend("executor", fmt=ModelFormat(get_template("llama3"), ByteTokenizer()), b=1e-4)
    return WarmSwitch([a, b], scheduler=WarmScheduler(SchedulerConfig(mode=mode)), background=False, **kw)


def switch_ttft(gw, trace):
    steps = replay(gw, trace, max_tokens=4)
    prev, out = None, []
    for s in steps:
        if prev and s.model != prev:
            out.append(s.ttft_s)
        prev = s.model
    return sum(out) / len(out), steps


def test_warmups_cut_switch_latency_in_simulation():
    trace = synthetic_trace(20, seed=3)
    cold, _ = switch_ttft(make("off"), trace)
    gw = make("predict")
    warm, steps = switch_ttft(gw, trace)
    assert warm < 0.5 * cold
    st = gw.stats()
    assert st["warm"]["used_tokens"] > 0.8 * st["warm"]["prefilled_tokens"]
    assert st["actions"].get("cold", 0) <= 1  # only the very first switch, if any


def test_short_gap_keeps_partial_progress():
    gw = make("predict")
    msgs = [{"role": "system", "content": "s" * 3000}, {"role": "user", "content": "go"}]
    gw.chat(msgs, model="planner", max_tokens=2)
    reps = gw.idle("default", 0.08)  # room for about two chunks
    assert reps and not reps[-1].completed and reps[-1].prefilled_tokens > 0
    o = gw.chat(msgs + [{"role": "assistant", "content": "ok"}, {"role": "tool", "content": "r"}], model="executor", max_tokens=2)
    assert o.result.cached_tokens >= reps[-1].prefilled_tokens


def test_new_request_cancels_pending_warmups():
    gw = make("predict")
    msgs = [{"role": "system", "content": "s" * 2000}, {"role": "user", "content": "go"}]
    o = gw.chat(msgs, model="planner", max_tokens=2)
    assert o.warm_jobs
    gw.chat(msgs + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "again"}], model="planner", max_tokens=2, auto_warm=False)
    assert gw.idle("default", 10.0) == []


def test_router_and_rules():
    router = RuleRouter([{"last_role": "tool", "model": "executor"}], default="planner")
    gw = make("predict", router=router)
    o = gw.chat([{"role": "user", "content": "hi"}])
    assert o.decision.requested_model == "planner"
    o = gw.chat([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}, {"role": "tool", "content": "r"}])
    assert o.decision.requested_model == "executor"


def test_mapped_switch_through_gate():
    a = SimBackend("a", b=1e-4)
    b = SimBackend("b", b=1e-3)
    mapper = TableMapper({("a", "b"): 0.99})
    gw = WarmSwitch([a, b], scheduler=WarmScheduler(SchedulerConfig(mode="off")), mapper=RetentionGate(mapper, 0.97), background=False)
    msgs = [{"role": "system", "content": "s" * 4000}, {"role": "user", "content": "go"}]
    gw.chat(msgs, model="a", max_tokens=2)
    o = gw.chat(msgs, model="b", max_tokens=2)
    assert o.decision.action == "mapped" and mapper.applied == [("a", "b")]
    assert o.result.cached_tokens > 3000
    # Below the retention gate the mapper is never consulted.
    mapper2 = TableMapper({("a", "b"): 0.80})
    gw2 = WarmSwitch([SimBackend("a"), SimBackend("b")], mapper=RetentionGate(mapper2, 0.97), background=False)
    gw2.chat(msgs, model="a", max_tokens=2)
    assert gw2.chat(msgs, model="b", max_tokens=2).decision.action == "cold"


def test_background_mode_with_sim():
    gw = WarmSwitch([SimBackend("p"), SimBackend("e")], background=True)
    msgs = [{"role": "system", "content": "s" * 1500}, {"role": "user", "content": "go"}]
    gw.chat(msgs, model="p", max_tokens=2)
    assert gw.wait_idle(10)
    assert gw.stats()["warm"]["prefilled_tokens"] > 0
    gw.close()


def test_explicit_model_cannot_be_held_by_tradeoff():
    from warmswitch import Decider, DeciderConfig

    gw = make("off", decider=Decider(DeciderConfig(policy="tradeoff", latency_weight=100)))
    msgs = [{"role": "user", "content": "hello" * 1000}]
    gw.chat(msgs, model="planner", max_tokens=1)
    out = gw.chat(msgs, model="executor", max_tokens=1)
    assert out.result.model == "executor" and out.decision.action == "cold"


def test_job_limit_is_enforced_after_eviction_and_on_resume():
    gw = WarmSwitch([SimBackend("m")], background=False,
                    scheduler=WarmScheduler(SchedulerConfig(mode="all", max_tokens_per_job=32)))
    msgs = [{"role": "assistant", "content": "text" * 300}]
    for expected in (0, 32):
        job, = gw.schedule_warm("s", msgs)
        rep, = gw.idle("s", 5)
        assert job.tokens_left == rep.prefilled_tokens == 32
        assert rep.start_cached == expected and not rep.completed
    gw.schedule_warm("s", msgs)
    gw.backends["m"].store.clear()
    rep, = gw.idle("s", 5)
    assert rep.start_cached == 0 and rep.prefilled_tokens == 32


def test_delayed_reply_cannot_replace_new_session_state():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    gw = make("all")
    started, finish = threading.Event(), threading.Event()

    def pause(_):
        started.set()
        assert finish.wait(5)

    msgs = [{"role": "user", "content": "old request"}]
    with ThreadPoolExecutor(1) as pool:
        old = pool.submit(gw.chat, msgs, session="s", model="planner", on_token=pause)
        try:
            assert started.wait(3)
            gw.end_session("s")
            gw.chat([{"role": "user", "content": "new request"}], session="s", model="executor")
        finally:
            finish.set()
        assert old.result().warm_jobs == []
    assert gw.chat(msgs, session="s", auto_warm=False).result.model == "executor"
    gw.close()


def test_speculative_template_failure_preserves_served_reply(monkeypatch):
    gw = make("all")

    def reject(messages):
        raise ValueError("unsupported role in template")

    monkeypatch.setattr(gw.backends["executor"], "warm_target", reject)
    out = gw.chat([{"role": "user", "content": "hello"}], model="planner")
    assert out.result.text == "ok" and out.warm_jobs == []
    assert gw.stats()["warm"]["errors"] == 1


def test_sim_ignores_sampling_options_but_rejects_prompt_options():
    gw = make("off")
    msgs = [{"role": "user", "content": "hi"}]
    sampling = {"temperature": 0.7, "top_p": 0.9, "seed": 1, "stop": ["x"], "presence_penalty": 0.1}
    o = gw.chat(msgs, model="planner", max_tokens=2, options=sampling)
    assert o.result.model == "planner" and o.decision.action == "same"
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
    with pytest.raises(ChatRequestError, match="tools"):
        gw.chat(msgs, model="planner", max_tokens=2, options={"tools": tools, "temperature": 0})
    with pytest.raises(ChatRequestError, match="response_format"):
        gw.chat(msgs, model="planner", max_tokens=2, options={"response_format": {"type": "json_object"}})
