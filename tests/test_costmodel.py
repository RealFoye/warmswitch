import random

from warmswitch.costmodel import Decider, DeciderConfig, LatencyModel


def test_latency_model_learns_coefficients():
    a, b, c = 0.03, 3e-4, 2e-5
    lm = LatencyModel()
    rng = random.Random(0)
    for _ in range(400):
        n, ctx = rng.randint(10, 3000), rng.randint(100, 8000)
        lm.observe(n, ctx + n, a + b * n + c * n * (ctx + n) / 1024)
    for n, ctx in [(100, 1000), (2000, 6000)]:
        truth = a + b * n + c * n * ctx / 1024
        assert abs(lm.predict(n, ctx) - truth) / truth < 0.05


def _lat(b):
    lm = LatencyModel(a=0.0, b=b, c=0.0)
    return lm


def test_honor_policy_always_serves_router_choice():
    d = Decider().decide(
        requested="big", previous="small", scores={"big": 1.0, "small": 0.99},
        prompt={"big": (4000, 0), "small": (4000, 3990)}, latency={"big": _lat(1e-3), "small": _lat(1e-4)},
    )
    assert d.model == "big" and d.action == "cold"


def test_switch_with_warm_cache_is_labelled_warm():
    d = Decider().decide(
        requested="big", previous="small", scores={"big": 1.0},
        prompt={"big": (4000, 3950), "small": (4000, 3990)}, latency={"big": _lat(1e-3), "small": _lat(1e-4)},
    )
    assert d.action == "warm" and d.cached_tokens == 3950


def test_tradeoff_policy_holds_when_gain_is_small_and_switch_is_cold():
    dec = Decider(DeciderConfig(policy="tradeoff", latency_weight=0.1))  # 4 s cold prefill costs 0.4
    args = dict(requested="big", previous="small", prompt={"big": (4000, 0), "small": (4000, 3990)},
                latency={"big": _lat(1e-3), "small": _lat(1e-4)})
    held = dec.decide(scores={"big": 1.0, "small": 0.9}, **args)
    assert held.action == "hold" and held.model == "small"
    switched = dec.decide(scores={"big": 1.0, "small": 0.0}, **args)
    assert switched.action == "cold" and switched.model == "big"


def test_mapped_option_used_when_cheaper_and_retained():
    dec = Decider(DeciderConfig(latency_weight=1.0))
    common = dict(requested="b", previous="a", scores={"b": 1.0}, prompt={"a": (4000, 3990), "b": (4000, 0)},
                  latency={"a": _lat(1e-4), "b": _lat(1e-3)})
    d = dec.decide(mapped={"b": (0.99, 0.05, 10)}, **common)
    assert d.action == "mapped" and d.cached_tokens == 3990
    # Same mapping with poor retention loses to the cold prefill.
    d = Decider(DeciderConfig(latency_weight=1.0, mapped_quality_penalty=100)).decide(mapped={"b": (0.9, 0.05, 10)}, **common)
    assert d.action == "cold"
