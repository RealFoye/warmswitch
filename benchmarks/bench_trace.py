"""Replay a routed planner/executor agent trace on two CPU models and compare
switch latency with and without warm-ups.

    python benchmarks/bench_trace.py --seeds 0 1 2 --out benchmarks/results

The two models are Llama-architecture transformers with *random weights*
(stand-in weights; this environment cannot download checkpoints). Latency
depends on shapes and token counts, not on weight values, so the timings are
real measurements for models of these sizes; the generated text is noise and
the replay keeps the trace's recorded replies in the history instead.

They deliberately differ in everything that makes cross-model cache reuse
hard: size, tokenizer (separate BPE vocabularies) and chat template (ChatML with
Qwen3-style reasoning stripping vs. Llama-3 headers).

Policies:
A third model ("reviewer", rarely picked) shows what the predictor is for:
"all" spends compute warming it in every gap, "predict" learns not to.

  cold     no warm-ups. Each model keeps its own prefix cache from its last
           turn, so a switch prefills only what happened since then.
  all      warm every model in every tool gap (ShadowPrefill-style).
  predict  warmswitch default: warm in order of P(next model), skip
           models below min_probability.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from warmswitch import SchedulerConfig, WarmScheduler, WarmSwitch  # noqa: E402
from warmswitch.backends.local import LocalBackend, random_model  # noqa: E402
from warmswitch.prefix import ModelFormat  # noqa: E402
from warmswitch.templates import get_template  # noqa: E402
from warmswitch.tokenization import BPETokenizer  # noqa: E402
from warmswitch.synthetic import synthetic_corpus  # noqa: E402
from warmswitch.trace import replay, synthetic_trace  # noqa: E402

POLICIES = {"cold": "off", "all": "all", "predict": "predict"}


def build_models(planner_preset: str, executor_preset: str, reviewer_preset: str | None):
    corpus = synthetic_corpus()
    tok_p = BPETokenizer(corpus, vocab_size=2048)
    tok_e = BPETokenizer(corpus, vocab_size=320)
    models = [
        ("planner", random_model(planner_preset, tok_p.vocab_size, seed=1), ModelFormat(get_template("chatml-reasoning"), tok_p)),
        ("executor", random_model(executor_preset, tok_e.vocab_size, seed=2), ModelFormat(get_template("llama3"), tok_e)),
    ]
    if reviewer_preset:
        tok_r = BPETokenizer(corpus, vocab_size=448)
        models.append(("reviewer", random_model(reviewer_preset, tok_r.vocab_size, seed=3), ModelFormat(get_template("chatml"), tok_r)))
    return models


def run_policy(models, policy: str, trace: dict, chunk: int, max_tokens: int, time_scale: float):
    backends = [LocalBackend(n, m, f, chunk_size=chunk) for n, m, f in models]
    for b in backends:  # allocator / kernel warm-up, then forget it
        b.generate([{"role": "user", "content": "hello " * 50}], 2)
        b.store.clear()
        b.prefilled["serve"] = 0
    gw = WarmSwitch(
        backends,
        scheduler=WarmScheduler(SchedulerConfig(mode=POLICIES[policy])),
        background=True,
        serial_warmup=True,  # both models share the same CPU cores
    )
    t0 = time.perf_counter()
    steps = replay(gw, trace, session=f"bench-{policy}", max_tokens=max_tokens, time_scale=time_scale)
    gw.wait_idle(120)
    wall = time.perf_counter() - t0
    st = gw.stats()
    gw.close()
    return steps, st, wall


def summarize(steps, st) -> dict:
    def stat(xs):
        xs = sorted(xs)
        if not xs:
            return None
        return {"n": len(xs), "mean_ms": 1000 * statistics.fmean(xs), "p50_ms": 1000 * statistics.median(xs),
                "p95_ms": 1000 * xs[min(len(xs) - 1, round(0.95 * (len(xs) - 1)))]}

    prev, switch, same = None, [], []
    for s in steps:
        (switch if prev is not None and s.model != prev else same).append(s)
        prev = s.model
    serve_prefill = sum(b["prefilled_tokens"]["serve"] for b in st["backends"].values())
    return {
        "switch_ttft": stat([s.ttft_s for s in switch]),
        "same_ttft": stat([s.ttft_s for s in same]),
        "all_ttft": stat([s.ttft_s for s in steps]),
        "switch_uncached_tokens": statistics.fmean([s.prompt_tokens - s.cached_tokens for s in switch]) if switch else 0,
        "serve_prefill_tokens": serve_prefill,
        "warm_prefill_tokens": st["warm"]["prefilled_tokens"],
        "warm_used_tokens": st["warm"]["used_tokens"],
        "warm_seconds": st["warm"]["seconds"],
        "actions": st["actions"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--planner", default="base")
    ap.add_argument("--executor", default="small")
    ap.add_argument("--reviewer", default="base", help="third model; pass '' for a two-model run")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="benchmarks/results")
    ap.add_argument("--table-only", action="store_true", help="re-render the table from <out>/bench_trace.json")
    a = ap.parse_args()
    if a.steps < 2:
        ap.error("at least two steps are needed to measure a model switch")
    if a.table_only:
        res = json.loads((Path(a.out) / "bench_trace.json").read_text())
        (Path(a.out) / "bench_trace.md").write_text(table(res))
        print(table(res))
        return
    if a.threads:
        torch.set_num_threads(a.threads)

    models = build_models(a.planner, a.executor, a.reviewer or None)
    results = {"config": vars(a), "env": {"python": platform.python_version(), "torch": torch.__version__,
               "transformers": version("transformers"), "tokenizers": version("tokenizers"),
               "threads": torch.get_num_threads(), "machine": platform.machine(), "os": platform.system()}, "runs": []}
    for seed in a.seeds:
        trace = synthetic_trace(a.steps, seed=seed, reviewer="reviewer" if a.reviewer else None)
        for policy in POLICIES:
            steps, st, wall = run_policy(models, policy, trace, a.chunk, a.max_tokens, a.time_scale)
            summ = summarize(steps, st)
            summ.update(seed=seed, policy=policy, wall_s=wall, steps=[s.__dict__ for s in steps])
            results["runs"].append(summ)
            print(f"seed={seed} {policy:8s} switch mean {summ['switch_ttft']['mean_ms']:8.1f} ms  p95 {summ['switch_ttft']['p95_ms']:8.1f}"
                  f"  same mean {summ['same_ttft']['mean_ms']:7.1f}  warm tok {summ['warm_prefill_tokens']:6d} used {summ['warm_used_tokens']:6d}", flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench_trace.json").write_text(json.dumps(results, indent=1))
    (out / "bench_trace.md").write_text(table(results))
    print(table(results))


def _switch_steps(steps: list[dict]) -> tuple[list[dict], list[dict]]:
    prev, switch, same = None, [], []
    for s in steps:
        (switch if prev is not None and s["model"] != prev else same).append(s)
        prev = s["model"]
    return switch, same


def table(results: dict) -> str:
    """Pools the steps of all seeds per policy, so percentiles are over all
    switch steps rather than averages of per-seed percentiles."""
    rows = ["| policy | switch TTFT p50 (ms) | switch TTFT mean (ms) | switch TTFT max (ms) | same-model TTFT mean (ms) | warm-up tokens | of which used | total prefill tokens |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for policy in POLICIES:
        runs = [r for r in results["runs"] if r["policy"] == policy]
        sw, sm = [], []
        for r in runs:
            a, b = _switch_steps(r["steps"])
            sw += [1000 * s["ttft_s"] for s in a]
            sm += [1000 * s["ttft_s"] for s in b]
        sw.sort()
        warm = statistics.fmean(r["warm_prefill_tokens"] for r in runs)
        used = statistics.fmean(r["warm_used_tokens"] for r in runs)
        serve = statistics.fmean(r["serve_prefill_tokens"] for r in runs)
        rows.append(f"| {policy} | {statistics.median(sw):.0f} | {statistics.fmean(sw):.0f} | {sw[-1]:.0f} | {statistics.fmean(sm):.0f} | "
                    f"{warm:.0f} | {used:.0f} | {warm + serve:.0f} |")
    seeds = sorted({r["seed"] for r in results["runs"]})
    return ("\n".join(rows) + f"\n\nSwitch steps pooled over seeds {seeds} ({results['config']['steps']} steps per trace); "
            f"token counts are means per trace; CPU, {results['env']['threads']} threads.\n")


if __name__ == "__main__":
    main()
