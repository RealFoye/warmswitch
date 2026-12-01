from warmswitch.backends.sim import SimBackend
from warmswitch.predictor import TransitionPredictor
from warmswitch.scheduler import SchedulerConfig, WarmScheduler

MSGS = [{"role": "system", "content": "s" * 500}, {"role": "user", "content": "u" * 200},
        {"role": "assistant", "content": "a", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}]


def test_predictor_learns_alternation():
    p = TransitionPredictor(["planner", "executor", "reviewer"])
    prev = None
    for m in ["planner", "executor"] * 20:
        p.observe("s", prev, m)
        prev = m
    probs = p.predict("s", "planner")
    assert probs["executor"] > 0.8
    assert probs["reviewer"] < 0.1
    # An unseen session still benefits from global counts.
    assert p.predict("other", "planner")["executor"] > 0.5


def test_predictor_hint_mixing():
    p = TransitionPredictor(["a", "b"])
    probs = p.predict("s", None, hint={"a": 3.0, "b": 1.0}, hint_weight=1.0)
    assert abs(probs["a"] - 0.75) < 1e-9


def test_scheduler_orders_by_probability_and_skips_unlikely():
    bs = {n: SimBackend(n) for n in ["a", "b", "c"]}
    jobs = WarmScheduler(SchedulerConfig(min_probability=0.15)).plan(MSGS, bs, {"a": 0.2, "b": 0.7, "c": 0.1})
    assert [j.target.model for j in jobs] == ["b", "a"]
    assert all(j.tokens_left > 0 for j in jobs)
    assert len(WarmScheduler(SchedulerConfig(mode="all")).plan(MSGS, bs, {})) == 3
    assert WarmScheduler(SchedulerConfig(mode="off")).plan(MSGS, bs, {"a": 1.0}) == []


def test_scheduler_skips_already_warm_and_oversized():
    b = SimBackend("a", kv_budget_bytes=10**9)
    t = b.warm_target(MSGS)
    b.warm(t, lambda: False)
    assert WarmScheduler().plan(MSGS, {"a": b}, {"a": 1.0}) == []
    small = SimBackend("s", bytes_per_token=1024, kv_budget_bytes=100 * 1024)
    assert WarmScheduler().plan(MSGS, {"s": small}, {"s": 1.0}) == []
