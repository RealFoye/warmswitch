# Changelog

All notable changes to warmswitch are listed here. Dates are in UTC+8.

## Unreleased

### Fixed

- **Streaming errors keep their HTTP status.** The server now waits for the first content or tool delta (or a successful empty completion) before sending response headers. An upstream failure before that point returns the same status as a non-streaming request: upstream 4xx keeps its status, upstream 5xx and protocol errors return 502. Failures after streaming starts still arrive as an SSE error followed by `[DONE]`.
- **Invalid upstream responses no longer count as cache hits.** The OpenAI-compatible backend rejects malformed JSON, error envelopes returned with HTTP 200, malformed `choices`, negative or non-integer token counts, and cached counts larger than the prompt. Failed or empty warm-ups do not enter the cache ledger.
- **Router hints keep the probability mass intact.** Hints are normalized over positive, finite, numeric scores for models this gateway serves. Scores for unknown models, strings, `None`, booleans, NaN and infinity are ignored instead of diluting probabilities or raising `TypeError`. With `prior=0` and no history, every model starts with equal probability instead of zero.
- **Malformed control fields return 400 before any generation.** This covers `stream` (must be a boolean), `n` (must be the integer 1), `model`, `user`, `stream_options` and `stream_options.include_usage`.
- **`warmswitch replay` always closes the gateway**, including when the trace file cannot be loaded, so worker threads do not linger.

### Documentation

- Both READMEs start with a three-command offline simulation that needs no model, API key or GPU, and say what output to expect.
- The Python example defines `messages` and closes the gateway.
- Both READMEs document when streaming errors return an HTTP status and when they arrive as SSE events.

### Verification

All 84 tests pass on macOS arm64 (Python 3.12, PyTorch 2.5.1, Transformers 5.5.1); CI runs the suite on Ubuntu with Python 3.10 and 3.12. The README simulation was checked from a clean install on Python 3.10. Remote error handling is tested against in-memory HTTP transports; live vLLM/SGLang behavior, replica affinity and production latency are not yet verified.

## 0.1.0 — 2026-12-02

First public version.

- OpenAI-compatible gateway (`warmswitch serve`) that routes each agent step to a model and, while the agent runs tools, prefills the conversation into the models most likely to be picked next.
- Prompt alignment across chat templates and tokenizers, a prefix store, an online latency model, a switch decider (same / warm / cold / mapped / hold), a next-model predictor and a warm-up scheduler.
- Backends: OpenAI-compatible servers with prefix caching (vLLM, SGLang), local Hugging Face / PyTorch models, and a simulator.
- Tool definitions, tool choice, parallel tool calls, response format and sampling parameters are forwarded to remote backends; tool calls, reasoning content and refusals are returned in streaming and non-streaming responses.
- Remote warm-ups are cancelled when a foreground request reaches the same backend, the session moves on, or the time budget expires.
- Local and simulated backends ignore sampling parameters and reject tools, tool choice and response format with 400.
- JSON config, CLI (`serve`, `trace`, `replay`), a KV-mapper plug-in point, a CPU trace-replay benchmark and bilingual READMEs.
