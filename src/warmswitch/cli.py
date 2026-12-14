"""Command line: ``warmswitch serve``, ``warmswitch replay``, ``warmswitch trace``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="warmswitch")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the OpenAI-compatible gateway")
    s.add_argument("--config", required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)

    r = sub.add_parser("replay", help="replay an agent trace through a gateway config")
    r.add_argument("--config", required=True)
    r.add_argument("--trace", required=True)
    r.add_argument("--max-tokens", type=int, default=8)
    r.add_argument("--time-scale", type=float, default=1.0)

    t = sub.add_parser("trace", help="write a synthetic planner/executor agent trace")
    t.add_argument("--steps", type=int, default=24)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="-")

    a = p.parse_args(argv)
    if a.cmd == "serve":
        import uvicorn

        from .config import build
        from .server import create_app

        gw = build(a.config)
        try:
            uvicorn.run(create_app(gw), host=a.host, port=a.port)
        finally:
            gw.close()
        return 0
    if a.cmd == "replay":
        from .config import build
        from .trace import load_trace, replay

        gw = build(a.config)
        try:
            steps = replay(gw, load_trace(a.trace), max_tokens=a.max_tokens, time_scale=a.time_scale)
            for st in steps:
                print(f"{st.index:3d} {st.model:12s} {st.action:6s} prompt={st.prompt_tokens:6d} cached={st.cached_tokens:6d} ttft={st.ttft_s*1000:8.1f}ms")
            print(json.dumps(gw.stats(), indent=2, default=str))
        finally:
            gw.close()
        return 0
    if a.cmd == "trace":
        from .trace import synthetic_trace

        text = json.dumps(synthetic_trace(a.steps, a.seed), ensure_ascii=False, indent=1)
        if a.out == "-":
            sys.stdout.write(text + "\n")
        else:
            Path(a.out).write_text(text, encoding="utf-8")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
