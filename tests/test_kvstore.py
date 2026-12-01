from warmswitch.kvstore import PrefixStore


def test_longest_prefix_lookup():
    s = PrefixStore(10**6, 1)
    s.insert([1, 2, 3], "a", "serve")
    s.insert([1, 2, 9, 9], "b", "serve")
    e, n = s.lookup([1, 2, 9, 9, 5])
    assert e.payload == "b" and n == 4
    e, n = s.lookup([1, 2, 3, 4])
    assert e.payload == "a" and n == 3
    assert s.lookup([7])[0] is None


def test_covered_entries_are_dropped():
    s = PrefixStore(10**6, 1)
    s.insert([1, 2], "a", "warm")
    s.insert([1, 2, 3], "b", "warm")
    assert len(s) == 1


def test_lru_eviction_and_unused_warm_accounting():
    s = PrefixStore(budget_bytes=10, bytes_per_token=1)
    s.insert([1] * 4, "a", "warm")
    s.insert([2] * 4, "b", "serve")
    s.lookup([2] * 4, hit=True)
    s.insert([3] * 4, "c", "serve")  # 12 bytes > 10: evict LRU ("a")
    assert s.lookup([1] * 4, touch=False)[0] is None
    assert s.evicted_warm_unused_tokens == 4
    assert s.used_bytes <= 10
