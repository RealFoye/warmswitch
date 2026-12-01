"""Build a gateway from a JSON config. See ``examples/*.json``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .backends.base import Backend
from .costmodel import Decider, DeciderConfig
from .gateway import WarmSwitch
from .predictor import TransitionPredictor
from .prefix import ModelFormat
from .router import FixedRouter, RuleRouter
from .scheduler import SchedulerConfig, WarmScheduler
from .templates import HFChatTemplate, get_template
from .tokenization import BPETokenizer, ByteTokenizer, HFTokenizer


def make_tokenizer(spec: Any, corpus: list[str] | None = None):
    if spec in (None, "byte"):
        return ByteTokenizer()
    if isinstance(spec, dict) and spec.get("type") == "bpe":
        from .synthetic import synthetic_corpus

        return BPETokenizer(corpus or synthetic_corpus(), vocab_size=spec.get("vocab_size", 2048))
    raise ValueError(f"unknown tokenizer spec {spec!r}")


def make_backend(spec: dict) -> Backend:
    kind = spec.get("type", "openai")
    name = spec["name"]
    if kind == "openai":
        from .backends.openai_compat import OpenAICompatBackend

        return OpenAICompatBackend(
            name,
            spec["base_url"],
            model=spec.get("model"),
            api_key=spec.get("api_key"),
            warm_extra_body=spec.get("warm_extra_body"),
            timeout=spec.get("timeout", 120.0),
        )
    if kind == "sim":
        from .backends.sim import SimBackend

        fmt = ModelFormat(get_template(spec.get("template", "chatml")), make_tokenizer(spec.get("tokenizer")))
        keys = ("a", "b", "c", "decode_s", "chunk_size", "bytes_per_token", "kv_budget_bytes", "realtime")
        return SimBackend(name, fmt, **{k: spec[k] for k in keys if k in spec})
    if kind == "local":
        from .backends.local import LocalBackend, random_model

        if spec.get("hf_path"):
            from transformers import AutoModelForCausalLM, AutoTokenizer

            hf_tok = AutoTokenizer.from_pretrained(spec["hf_path"])
            model = AutoModelForCausalLM.from_pretrained(spec["hf_path"]).eval()
            fmt = ModelFormat(HFChatTemplate(hf_tok), HFTokenizer(hf_tok))
        else:
            tok = make_tokenizer(spec.get("tokenizer"))
            fmt = ModelFormat(get_template(spec.get("template", "chatml")), tok)
            model = random_model(spec.get("preset", "small"), tok.vocab_size, seed=spec.get("seed", 0))
        return LocalBackend(
            name, model, fmt, kv_budget_bytes=spec.get("kv_budget_bytes", 2 << 30), chunk_size=spec.get("chunk_size", 256)
        )
    raise ValueError(f"unknown backend type {kind!r}")


def make_router(spec: dict | None, models: list[str]):
    if not spec:
        return None
    if spec.get("type") == "fixed":
        return FixedRouter(spec["model"])
    if spec.get("type") == "rules":
        return RuleRouter(spec.get("rules", []), spec.get("default", models[0]), spec.get("scores"))
    raise ValueError(f"unknown router type {spec.get('type')!r}")


def build(config: dict | str | Path) -> WarmSwitch:
    if not isinstance(config, dict):
        config = json.loads(Path(config).read_text(encoding="utf-8"))
    backends = [make_backend(b) for b in config["backends"]]
    names = [b.name for b in backends]
    g = config.get("gateway", {})
    return WarmSwitch(
        backends,
        router=make_router(config.get("router"), names),
        decider=Decider(DeciderConfig(**config.get("decider", {}))),
        scheduler=WarmScheduler(SchedulerConfig(**config.get("scheduler", {}))),
        predictor=TransitionPredictor(names, **config.get("predictor", {})),
        background=g.get("background", True),
        serial_warmup=g.get("serial_warmup", False),
        cancel_on_request=g.get("cancel_on_request", True),
        default_max_tokens=g.get("default_max_tokens", 256),
    )
