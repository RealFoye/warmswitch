# warmswitch review · 2026-12-14

Base: `8aa60d7c753479a3d13c6402a681c270a01a4577`. Tested on a clean Linux copy with Python 3.12, CPU-only PyTorch 2.7.1 and Transformers 4.57.6. No live model service or GPU was used.

## Findings and changes

| Area | Reproduced before | Change and regression coverage |
|---|---|---|
| Streaming HTTP | A 429 or 503 before generation still returned 200 and an assistant role. | `server.py` waits for the first delta or successful empty completion before sending headers. Early failures map to the same status as non-streaming requests. The first delta is delivered once; later failures keep the SSE error and terminator. See `tests/test_server_cli.py`. |
| Remote cache and usage | A 200 response carrying an error was counted as a completed warm-up. Malformed upstream JSON and invalid usage could surface as HTTP 500. | `backends/openai_compat.py` validates the response envelope, choices and counts before recording cache state. Empty or failed warm-ups cannot populate the ledger. See `tests/test_openai_backend.py` and `tests/test_server_cli.py`. |
| Prediction | Hints for unavailable models or all-zero weights cut total probability to 0.5. With zero prior and no observations all models got zero. | `predictor.py` normalizes only positive finite weights for available models, ignores unusable hints and starts uniformly when there is no evidence. See `tests/test_predictor_scheduler.py`. |
| Client controls | A string `"false"` enabled streaming, `n: true` passed as one, and empty arrays silently selected defaults. | `server.py` rejects malformed control fields with HTTP 400 before scheduling work. See `tests/test_server_cli.py`. |
| Replay teardown | Invalid trace JSON left the gateway's worker threads alive. | `cli.py` closes the gateway in `finally`, including load and replay failures. See `tests/test_server_cli.py`. |
| First run | The gateway setup appeared before the lightweight demo. The Python snippet referenced an undefined message list. | Both READMEs now start with a verified six-step simulation, explain what to expect and document the streaming error boundary. The Python snippet supplies messages and closes the gateway. |

## Validation

- Original suite: **57 passed**. With the 27 new regression and control cases against the original sources: **22 failed, 62 passed**. With fixes: **84 passed**, no skips. Run `pytest -q` with the development extras.
- Installed CLI: `warmswitch trace --steps 6 --seed 0 --out demo.json`, then `warmswitch replay --config examples/sim.json --trace demo.json`: 6 requests, 3 same, 3 warm, 0 warm-up errors. `python examples/quickstart.py` also ran successfully.
- CPU smoke test: two synthetic steps via `examples/local-cpu.json` with `--max-tokens 2 --time-scale 0`. This was a startup and replay check, not a latency benchmark.
- Loopback-only `warmswitch serve` using the simulator: models, JSON and SSE responses, invalid-stream 400, stats and session end all passed; the server exited cleanly.
- Remote error tests used in-memory HTTP transports. Replica affinity, live vLLM/SGLang behavior and production performance remain unverified.

## Next priorities

1. **Function:** expose the requested model, serving replica (if the deployment reports it), estimated cache and measured hit count together before changing routing policy.
2. **Presentation:** show a short before/after trace with an explicit simulation or hardware label instead of extending the wide results table.
3. **Onboarding:** exercise the documented no-GPU replay as a lightweight CI smoke test separately from the optional CPU stack.
