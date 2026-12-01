from warmswitch import RetentionGate, SchedulerConfig, TableMapper, WarmScheduler, WarmSwitch
from warmswitch.backends.sim import SimBackend
from warmswitch.prefix import ModelFormat
from warmswitch.router import RuleRouter
from warmswitch.templates import get_template
from warmswitch.tokenization import ByteTokenizer
from warmswitch.trace import replay, synthetic_trace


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
