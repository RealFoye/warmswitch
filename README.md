# warmswitch

**English** | [简体中文](README.zh-CN.md)

An OpenAI-compatible gateway for agents that route each step to a different
model. While your agent is busy running a tool, warmswitch prefills the
conversation into the models the router is likely to pick next, so a switch
lands on a warm prefix cache instead of recomputing everything that happened
since that model last ran. The cached KV is the target model's own, so the
output is exactly what a cold run would produce.

```
 step t: planner answers ──► agent runs tool (1–3 s of idle accelerators) ──► step t+1: router picks executor
                              │                                                     │
                              └─ warmswitch prefills the conversation into           └─ executor's prefix cache already
                                 executor (and anyone else likely next)                holds everything but the tool output
```

## Why

Per-step routing is now common in agent stacks: a large model plans, a small
one executes tool calls, a third reviews. Each switch to a model that has not
seen the latest turns pays a prefill of everything since it last ran, which is
the part of time-to-first-token that grows with the conversation.

There are two ways to avoid that:

* **Translate KV across models.** Map the previous model's cache into the next
  model's space (DroidSpeak, C2C, ridge mappings between same-family sizes,
  vLLM semantic-router's cross-model KV epic). Fast, but lossy, and only for
  model pairs someone has trained a mapping for. This is a crowded area with
  several open implementations.
* **Prefill the other models in idle time.** ShadowPrefill (arXiv 2611.13176,
  Nov 2026) shows that prefilling the models the router did *not* choose,
  during the agent's tool calls, cuts switch latency by 8.5–21.4 % with no
  accuracy cost. The paper has no public code.

warmswitch is an open implementation of the second idea as a drop-in gateway,
plus the parts a deployment needs around it: deciding *what* to warm, making
sure the warmed tokens are really a prefix of the next request across
different chat templates and tokenizers, getting out of the way the moment a
real request arrives, and choosing per request between not switching, a warm
switch, a cold switch and (through a plug-in) a mapped switch.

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

**3. Preemption.** Warm-ups run in chunks (128–256 tokens). A real request
on the same backend takes the lock at the next chunk boundary, and a new
request in a session cancels that session's remaining warm-ups. Whatever was
prefilled stays in the cache. (`backends/local.py`, `gateway.py`)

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
| cold | 398 | 586 | 7152 | 211 | 0 | 0 | 25744 |
| all | 177 | 196 | 493 | 201 | 23454 | 16751 | 32447 |
| predict | 182 | 315 | 6919 | 200 | 17358 | 14599 | 28502 |

52 switch steps over the three traces. With `predict`, the median switch gets
**54 % faster (398 → 182 ms)** for 11 % more total prefill compute. Warming
every model in every gap (`all`) is about as fast in the median and also
covers the one rare reviewer switch (worst case 0.5 s instead of 6.9 s), but
costs 26 % more compute. `predict` had learned by step 22 of trace 0 that the
reviewer rarely comes next and skipped it, so that switch was cold. That is the
trade-off `min_probability` sets.

* **Switch TTFT** is the time to first token on steps where the model differs
  from the previous step. **Same-model TTFT** checks that warm-ups do not slow
  the other steps down.
* **Warm-up tokens** is extra prefill compute; **of which used** counts the
  warmed tokens a later request on that model actually read from cache.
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
  `python benchmarks/bench_trace.py`; raw per-step data is in
  `benchmarks/results/`.

Cache hits are exact: `tests/test_local_backend.py` checks that the
first-token logits after a warm-up hit equal those of a full recompute.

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
curl -s localhost:8080/v1/chat/completions -H 'X-Session-Id: task-42' \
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
out = gw.chat(messages, session="task-42", model="planner")
print(out.decision.action, out.result.cached_tokens, out.result.ttft_s)
```

Without a GPU:

```bash
python examples/quickstart.py                              # simulated backends, instant
warmswitch trace --steps 24 --out trace.json               # synthetic agent trace
warmswitch replay --config examples/local-cpu.json --trace trace.json
python benchmarks/bench_trace.py                           # the table above
```

## Relation to other work

| | what moves between models | exact | needs a trained mapping | open code |
|---|---|---|---|---|
| DroidSpeak, C2C, ridge/learned KV mappings, vllm-cross-model-kv | translated KV | no | yes, per model pair | several |
| vLLM semantic-router cross-model KV epic (#2976), vLLM RFC #70410 | translated KV, inside vLLM's router | no | yes | in progress |
| ShadowPrefill (arXiv 2611.13176) | nothing; non-chosen models prefill in idle time | yes | no | no |
| **warmswitch** | nothing; predicted models prefill in idle time, mapping as an optional gated plug-in | yes | no | this repo |

warmswitch does not implement a KV mapping. `mapping.py` defines where one
plugs in and gates it on the retention you measured for that model pair.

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
