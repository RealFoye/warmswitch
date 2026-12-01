"""Minimal in-process use of warmswitch with two simulated backends.

    python examples/quickstart.py

Swap SimBackend for OpenAICompatBackend("planner", "http://localhost:8001/v1",
model="Qwen/Qwen3-32B") to put it in front of real vLLM / SGLang servers.
"""

from warmswitch import SimBackend, WarmSwitch, get_template
from warmswitch.prefix import ModelFormat
from warmswitch.tokenization import ByteTokenizer

planner = SimBackend("planner", b=4e-4)  # bigger model: slower prefill
executor = SimBackend("executor", ModelFormat(get_template("llama3"), ByteTokenizer()), b=1e-4)
gw = WarmSwitch([planner, executor], background=False)  # synchronous: we call idle() ourselves

messages = [
    {"role": "system", "content": "You are a coding agent. " * 100},
    {"role": "user", "content": "Fix the failing loader tests."},
]
for step, model in enumerate(["planner", "executor", "executor", "planner", "executor"]):
    out = gw.chat(messages, session="demo", model=model, max_tokens=16)
    d, r = out.decision, out.result
    print(f"step {step}: {d.action:5s} on {d.model:8s} cached {r.cached_tokens:5d}/{r.prompt_tokens:5d}  "
          f"ttft {r.ttft_s * 1000:6.1f} ms (simulated)  warm-ups queued: {[j.target.model for j in out.warm_jobs]}")
    messages += [
        {"role": "assistant", "content": r.text},
        {"role": "tool", "content": "test output " * 30, "tool_call_id": f"call_{step}"},
    ]
    gw.idle("demo", seconds=1.5)  # the agent runs its tool; warm-ups use the gap

print(gw.stats()["warm"])
