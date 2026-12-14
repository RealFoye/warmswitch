# warmswitch

**English** | [简体中文](README.zh-CN.md)

An OpenAI-compatible gateway for agents that route each step to a different
model. While your agent is busy running a tool, warmswitch prefills the
conversation into the models the router is likely to pick next, so a switch
lands on a warm prefix cache instead of recomputing everything that happened
since that model last ran. Each backend computes its own keys and values using its own model weights.

```
 step t: planner answers ──► agent runs tool (1–3 s of idle accelerators) ──► step t+1: router picks executor
                              │                                                     │
                              └─ warmswitch prefills the conversation into           └─ executor's prefix cache already
                                 executor (and anyone else likely next)                holds everything but the tool output
```

## Try the simulator first

From the repository root, use Python 3.10+ in a virtual environment. After installation the demo runs offline, without a model, API key or GPU.

```bash
python -m pip install -e .
warmswitch trace --steps 6 --seed 0 --out demo.json
warmswitch replay --config examples/sim.json --trace demo.json
```

Look for `executor warm` on step 1. The final summary should show six requests, three warm switches and zero warm-up errors. These times come from a formula, not a hardware benchmark.

## Why

Per-step routing is now common in agent stacks: a large model plans, a small
one executes tool calls, a third reviews. Each switch to a model that has not
seen the latest turns pays a prefill of everything since it last ran, which is
the part of time-to-first-token that grows with the conversation.

There are two ways to avoid that:

* **Translate KV across models.** A model-pair-specific mapper can transfer cache state. Its accuracy depends on the mapping.
* **Prefill other models in idle time.** ShadowPrefill reports an 8.5–21.4% reduction in switch-call latency across its evaluated workloads. [ShadowPrefill paper](https://arxiv.org/abs/2611.13176)

warmswitch implements speculative prefill at the gateway. It predicts which backend to warm during a tool call and lets the caller or router select the model for the next request.

## How it works

**1. Stable prefixes across templates.** Warming only helps if the tokens we
prefill now are a prefix of the next request in *that model's* tokens. That is
not simply "the conversation so far": the generation prompt is not in the
same place next turn, BPE merges cross the boundary with whatever is appended,
and some templates rewrite history (Qwen3 drops `<think>` blocks from earlier
assistant turns when a user turn arrives, but not after a tool result).
Instead of special-casing templates, `stable_prefix` renders the conversation
with probe continuations of the expected next role (a tool result after an
assistant turn with `tool_calls`, otherwise tool or user), tokenizes them with
the target's own tokenizer and keeps the common prefix. Being optimistic is
safe: a request only reuses tokens that actually match, so a wrong guess wastes
warm-up compute, never correctness. (`src/warmswitch/prefix.py`)

**2. What to warm.** If model *m* has *d* tokens left to prefill, warming
costs `t(d)` seconds of its compute and, if the router picks *m* next, saves
the same `t(d)` seconds of latency. The expected saving per second of warm-up
is therefore exactly `P(next = m)`. With chunked, preemptible prefill that
keeps partial progress, this is a fractional knapsack: warm in order of
`P(next = m)`, skip models below a price (`min_probability`), stop when the
next request arrives. `P(next = m)` comes from decayed transition counts
(global and per session) plus an optional distribution from your router.
(`scheduler.py`, `predictor.py`)

**3. Preemption.** The local backend checks for foreground work between prefill chunks and keeps completed chunks. The remote backend closes its warm-up HTTP request when a foreground request reaches that backend, its session cancels it, or its time budget expires. The upstream engine controls how quickly it releases compute after disconnect. Cancelled requests add no entries to the gateway cache ledger.

`scheduler.max_tokens_per_job` limits the number of new tokens a local or simulated job can compute, including after cache eviction. By default no per-job token cap is set. Setting a hard cap skips speculative jobs on remote endpoints, whose tokenizer and cache are opaque.

**4. The switch decision.** For every request the decider scores the options
from each backend's cache state and an online latency model
`t = a + b·n + c·n·ctx/1024`, fitted by recursive least squares from every
request and warm-up:

| action | meaning |
|---|---|
| `same` | the router picked the model that served the last step |
| `warm` | switch; the target already had ≥ 95 % of the history (up to the last assistant turn) cached |
| `cold` | switch; the target has to prefill part of the history as well as the new turn |
| `mapped` | switch after a KV mapper translated the previous model's cache (plug-in, gated on measured retention) |
| `hold` | `tradeoff` policy only: the router's preference is too small to pay for a cold switch, keep the previous model |

The default `honor` policy always serves the router's choice and only decides
how. (`costmodel.py`, `mapping.py`)

**5. Backends.**

* `OpenAICompatBackend` for vLLM (`--enable-prefix-caching`) and SGLang. A
  warm-up is a `max_tokens=1` request ending at the last assistant turn with
  `add_generation_prompt: false`. The gateway keeps a ledger of what it sent
  and corrects it from `usage.prompt_tokens_details.cached_tokens` (vLLM:
  `--enable-prompt-tokens-details`).
* `LocalBackend`: a transformers model with its own prefix KV store, chunked
  prefill and preemption. The CPU demo runs on it.
* `SimBackend`: a latency formula instead of a model, for tests and
  simulations.

## Results

Replaying a routed coding-agent trace (planner → executor ×1–3 → planner,
occasionally a reviewer after a patch; tool calls take 0.8–2.5 s) on CPU,
three trace seeds × 24 steps, background warm-ups in real time. `cold` = no
warm-ups (each model still keeps its own cache from its last turn), `all` =
warm every model in every gap, `predict` = the warmswitch default:

| policy | switch TTFT p50 (ms) | switch TTFT mean (ms) | switch TTFT max (ms) | same-model TTFT mean (ms) | warm-up tokens | of which used | total prefill tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold | 287 | 410 | 4751 | 154 | 0 | 0 | 24878 |
| all | 89 | 117 | 486 | 165 | 23454 | 16751 | 31581 |
| predict | 99 | 192 | 3841 | 130 | 17358 | 14599 | 27636 |

Across 52 switches, predictive warming reduced median time to first token from **287 ms to 99 ms** with 11% more prefilled tokens. Warming every model used 27% more tokens than the cold baseline and reduced the slowest switch to 486 ms. These measurements used four CPU threads on macOS arm64 with PyTorch 2.5.1 and Transformers 5.5.1. Token counts are means per trace and exclude the initial kernel warm-up.

* **Switch TTFT** is the time to first token on steps where the model differs
  from the previous step. **Same-model TTFT** checks that warm-ups do not slow
  the other steps down.
* **Warm-up tokens** is extra prefill compute; **of which used** counts the
  estimated overlap between warmed positions and later cache hits in the same session.
* The three models are Llama-architecture transformers with **random weights**
  (stand-in weights; this environment could not download checkpoints) of
  about 24M, 3M and 24M parameters, with different tokenizers (three BPE
  vocabularies) and different chat templates (ChatML with Qwen3-style
  reasoning stripping, Llama 3, ChatML). Latency depends on shapes and token
  counts, not on weight values, so the timings are real measurements for
  models of these sizes on this CPU. The generated text is noise; the replay
  keeps the trace's recorded replies in the history so every policy sees the
  same conversation.
* On a GPU with real 8B–70B models the absolute numbers will be very
  different, and with several models sharing one GPU, warm-ups compete with
  decoding of other sessions. Treat these numbers as a demonstration of the
  mechanism, not a prediction. Reproduce with
  `python benchmarks/bench_trace.py --threads 4`; raw per-step data is in
  `benchmarks/results/`.

The local Llama tests compare first-token logits after a cache hit with a full recomputation to a numerical tolerance. The local backend requires a full-length key/value cache for every layer.

## Quickstart

```bash
pip install -e ".[server]"          # gateway only (vLLM / SGLang backends)
pip install -e ".[all]"             # + local transformers backend for the CPU demo
```

In front of two vLLM servers:

```bash
vllm serve Qwen/Qwen3-32B --port 8001 --enable-prefix-caching --enable-prompt-tokens-details
vllm serve Qwen/Qwen3-4B  --port 8002 --enable-prefix-caching --enable-prompt-tokens-details
warmswitch serve --config examples/vllm.json --port 8080
```

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -H 'X-Session-Id: task-42' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Fix the loader tests"}]}' -D -
# x-warmswitch-action: same | warm | cold | mapped | hold
# x-warmswitch-cached-tokens: ...
```

`"model": "auto"` lets the configured router choose; naming a backend forces
it (warm-ups still run for the others). Use one session id per agent run.
`GET /warmswitch/stats` shows decisions, TTFT and warm-up accounting.

In process:

```python
from warmswitch import WarmSwitch
from warmswitch.backends.openai_compat import OpenAICompatBackend

gw = WarmSwitch([
    OpenAICompatBackend("planner", "http://localhost:8001/v1", model="Qwen/Qwen3-32B"),
    OpenAICompatBackend("executor", "http://localhost:8002/v1", model="Qwen/Qwen3-4B"),
])
messages = [{"role": "user", "content": "Fix the loader tests"}]
try:
    out = gw.chat(messages, session="task-42", model="planner")
    print(out.decision.action, out.result.cached_tokens, out.result.ttft_s)
finally:
    gw.close()
```

For the in-process simulation, or to replay on local CPU models with `.[all]` installed:

```bash
python examples/quickstart.py                              # simulated backends, instant
warmswitch trace --steps 24 --out trace.json               # synthetic agent trace
warmswitch replay --config examples/local-cpu.json --trace trace.json
python benchmarks/bench_trace.py --threads 4               # the table above
```

## Chat API

The remote backend forwards tool definitions, tool choice, parallel tool calls, response format and common sampling parameters. Both streaming and non-streaming clients receive tool-call IDs, names and arguments. Send the returned assistant message and matching tool results on the next turn. Streaming chunks identify the serving model. Set `stream_options.include_usage` for a final usage-only chunk. The gateway supports one completion per request. The local and simulated backends ignore sampling parameters (`temperature`, `top_p`, `seed`, `stop`, penalties, `logit_bias`) and reject tools, tool choice and response format with a 400.

Before the first content or tool delta, upstream 4xx rejections keep their HTTP status; upstream 5xx and protocol errors return 502. After streaming starts, failures arrive as an SSE error followed by `[DONE]`.

When embedding a custom synchronous `httpx.Client`, also pass `warm_client_factory`, a callable that creates an `httpx.AsyncClient` using the same endpoint, credentials and transport settings. Supplying only the synchronous client enables serving only. The default backend config sets up both clients. Call `gw.close()` when the gateway is finished.

## Limitations

* The vLLM/SGLang backend has been tested against a mock server that mimics
  their `usage` fields, not against a live vLLM, because this project was
  built without GPU access. `warm_extra_body` lets you adjust the warm-up
  request if your server version rejects `add_generation_prompt`.
* For remote backends the cache state is the gateway's estimate; the server
  can evict without telling it. Each response's `cached_tokens` corrects the
  estimate.
* Warm-ups spend accelerator time. On dedicated per-model GPUs that time is
  otherwise idle during tool calls; on a shared GPU it competes with other
  sessions, which is what `min_probability` is for.
* The prediction is a transition model. Routers that expose their own
  distribution over the next model can pass it as `router_hint`.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

## License

Apache-2.0
