"""Deterministic filler text for synthetic traces and the demo tokenizers."""

from __future__ import annotations

import json
import random

WORDS = (
    "the function returns a list of parsed records and raises ValueError when the input is empty "
    "we need to update the config loader so that it accepts environment overrides then rerun the tests "
    "file src/app/loader.py line error assertion expected actual fixture module import path cache "
    "retry timeout handler request response status json schema field optional default migration "
    "patch diff hunk commit branch review comment refactor rename variable docstring type hint"
).split()


def text(rng: random.Random, n_words: int) -> str:
    lines, line = [], []
    for _ in range(n_words):
        line.append(rng.choice(WORDS))
        if len(line) >= rng.randint(8, 14):
            lines.append(" ".join(line))
            line = []
    if line:
        lines.append(" ".join(line))
    return "\n".join(lines)


def synthetic_corpus(n: int = 200, seed: int = 1234) -> list[str]:
    """Text to train the demo's BPE tokenizers on (same vocabulary as traces)."""
    rng = random.Random(seed)
    specials = ["<|im_start|>", "<|im_end|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<think>", "</think>"]
    out = [text(rng, 80) for _ in range(n)]
    out += [" ".join(rng.choice(specials) + rng.choice(WORDS) for _ in range(30)) for _ in range(n // 4)]
    out.append(json.dumps({"tool": "read_file", "args": "path", "name": "run_tests", "parameters": {"diff": "string"}}))
    return out
