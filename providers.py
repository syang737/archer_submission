"""Minimal stdlib-only LLM clients with a common tool-calling interface.

Providers:
  anthropic  - Anthropic Messages API
  openai     - any OpenAI-compatible /chat/completions endpoint
               (OpenAI, Gemini's OpenAI endpoint, DeepSeek, OpenRouter, vLLM, ...)
  oracle     - returns the gold SQL (evaluator sanity check, no API calls)
"""
from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


USAGE_KEYS = ("in", "out", "cache_write", "cache_read")


def cost(usage: dict, cfg: dict) -> float:
    """USD. `in` excludes cached tokens. Cache price defaults: write 1.25x input, read 0.1x input."""
    pin = cfg.get("price_in", 0)
    return (usage.get("in", 0) * pin + usage.get("out", 0) * cfg.get("price_out", 0)
            + usage.get("cache_write", 0) * cfg.get("price_cache_write", 1.25 * pin)
            + usage.get("cache_read", 0) * cfg.get("price_cache_read", 0.1 * pin)) / 1e6


@dataclass
class Turn:
    text: str
    tool_calls: list[dict]          # [{"id", "name", "args"}]
    usage: dict = field(default_factory=dict)


def _post(url: str, headers: dict, body: dict, timeout: float = 600, retries: int = 6) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:2000]
            if e.code in (408, 409, 429, 500, 502, 503, 504, 529) and attempt < retries:
                wait = float(e.headers.get("retry-after") or 0) or min(2 ** attempt, 60) + random.random()
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {e.code} from {url}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < retries:
                time.sleep(min(2 ** attempt, 60) + random.random())
                continue
            raise RuntimeError(f"network error calling {url}: {e}") from None
    raise RuntimeError("unreachable")


def _parts(user) -> list[str]:
    return [user] if isinstance(user, str) else list(user)


class Anthropic:
    """`user` may be a list of strings: every part but the last gets a cache breakpoint (put the
    prefix shared across questions there). Top-level auto-caching also covers the tool-loop tail."""
    def __init__(self, model, max_tokens=8000, base_url=None, api_key_env="ANTHROPIC_API_KEY", extra=None,
                 cache=True, **_):
        self.model, self.max_tokens, self.extra, self.cache = model, max_tokens, extra or {}, cache
        self.url = (base_url or "https://api.anthropic.com").rstrip("/") + "/v1/messages"
        # ARCHER_ANTHROPIC_API_KEY takes precedence so the benchmark key can live alongside
        # (and not hijack) the ANTHROPIC_API_KEY that Claude Code itself would pick up.
        key = os.environ.get("ARCHER_" + api_key_env) or os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"set ARCHER_{api_key_env} or {api_key_env}")
        self.headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}

    def start(self, system: str, user):
        parts = _parts(user)
        content = [{"type": "text", "text": t} for t in parts]
        if self.cache:
            for block in content[:-1][-3:]:  # max 4 breakpoints incl. the automatic one
                block["cache_control"] = {"type": "ephemeral"}
        return {"system": system, "messages": [{"role": "user", "content": content}]}

    def step(self, state, tools=None) -> Turn:
        body = {"model": self.model, "max_tokens": self.max_tokens, "system": state["system"],
                "messages": state["messages"], **self.extra}
        if self.cache:
            body.setdefault("cache_control", {"type": "ephemeral"})
        if tools:
            body["tools"] = [{"name": t["name"], "description": t["description"],
                              "input_schema": t["parameters"]} for t in tools]
        r = _post(self.url, self.headers, body)
        state["messages"].append({"role": "assistant", "content": r["content"]})
        text = "".join(b.get("text", "") for b in r["content"] if b["type"] == "text")
        calls = [{"id": b["id"], "name": b["name"], "args": b["input"]} for b in r["content"] if b["type"] == "tool_use"]
        u = r.get("usage", {})
        return Turn(text, calls, {"in": u.get("input_tokens", 0), "out": u.get("output_tokens", 0),
                                  "cache_write": u.get("cache_creation_input_tokens") or 0,
                                  "cache_read": u.get("cache_read_input_tokens") or 0})

    def add_tool_results(self, state, calls, results, note=None):
        content = [{"type": "tool_result", "tool_use_id": c["id"], "content": res} for c, res in zip(calls, results)]
        if note:
            content.append({"type": "text", "text": note})
        state["messages"].append({"role": "user", "content": content})

    def add_user(self, state, text):
        state["messages"].append({"role": "user", "content": text})


class OpenAICompat:
    def __init__(self, model, max_tokens=8000, base_url=None, api_key_env="OPENAI_API_KEY",
                 max_tokens_param="max_completion_tokens", extra=None, **_):
        self.model, self.max_tokens, self.extra, self.mtp = model, max_tokens, extra or {}, max_tokens_param
        self.url = (base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"set {api_key_env}")
        self.headers = {"authorization": f"Bearer {key}"}

    def start(self, system, user):
        return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(_parts(user))}]}

    def step(self, state, tools=None) -> Turn:
        body = {"model": self.model, "messages": state["messages"], **self.extra}
        if self.mtp:
            body[self.mtp] = self.max_tokens
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        r = _post(self.url, self.headers, body)
        msg = r["choices"][0]["message"]
        state["messages"].append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls") and v is not None})
        calls = []
        for tc in msg.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"id": tc["id"], "name": tc["function"]["name"], "args": args})
        u = r.get("usage") or {}
        return Turn(msg.get("content") or "", calls, {"in": u.get("prompt_tokens", 0), "out": u.get("completion_tokens", 0)})

    def add_tool_results(self, state, calls, results, note=None):
        for c, res in zip(calls, results):
            state["messages"].append({"role": "tool", "tool_call_id": c["id"], "content": res})
        if note:
            state["messages"].append({"role": "user", "content": note})

    def add_user(self, state, text):
        state["messages"].append({"role": "user", "content": text})


class Oracle:
    """Answers with the gold SQL. Should score 100% EX; anything less is an evaluator bug."""
    def __init__(self, **_):
        pass


PROVIDERS = {"anthropic": Anthropic, "openai": OpenAICompat, "oracle": Oracle}


def build(cfg: dict):
    cfg = dict(cfg)
    return PROVIDERS[cfg.pop("provider")](**cfg)
