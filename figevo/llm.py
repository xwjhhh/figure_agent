"""Model clients. Internal message format follows the Anthropic Messages API:

    {"role": "user"|"assistant", "content": [block, ...]}
    blocks: {"type":"text","text"} | {"type":"image","source":{base64 png}}
            | {"type":"tool_use","id","name","input"}
            | {"type":"tool_result","tool_use_id","content":[blocks],"is_error"}

``OpenAICompatClient`` converts to/from the chat-completions format, so open
models served by vLLM, SGLang, DashScope, etc. can be used as backbones.
Only ``requests`` is needed.
"""

from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass, field

import requests

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


@dataclass
class LLMResponse:
    blocks: list
    stop_reason: str = ""
    usage: dict = field(default_factory=lambda: {"input": 0, "output": 0})


def image_block(png: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.b64encode(png).decode()}}


def text_block(text: str) -> dict:
    return {"type": "text", "text": text}


class LLMClient:
    model: str = "?"

    def chat(self, system: str, messages: list, tools: list) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError


def _post(url: str, headers: dict, body: dict, timeout: float, retries: int = 5) -> dict:
    delay = 2.0
    for attempt in range(retries):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"request failed after {retries} attempts: {exc}") from exc
        else:
            if r.status_code == 200:
                return r.json()
            if r.status_code not in RETRY_STATUS or attempt == retries - 1:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
        time.sleep(delay)
        delay = min(delay * 2, 60.0)
    raise RuntimeError("unreachable")


class AnthropicClient(LLMClient):
    def __init__(self, model: str, api_key: str | None = None,
                 base_url: str = "https://api.anthropic.com", max_tokens: int = 8192,
                 temperature: float | None = None, timeout: float = 600.0):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.url = base_url.rstrip("/") + "/v1/messages"
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, system: str, messages: list, tools: list) -> LLMResponse:
        body = {"model": self.model, "max_tokens": self.max_tokens, "system": system,
                "messages": messages,
                "tools": [{"name": t["name"], "description": t["description"],
                           "input_schema": t["schema"]} for t in tools]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        data = _post(self.url, headers, body, self.timeout)
        blocks = [b for b in data.get("content", []) if b.get("type") in ("text", "tool_use")]
        u = data.get("usage", {})
        return LLMResponse(blocks, data.get("stop_reason", ""),
                           {"input": int(u.get("input_tokens", 0)), "output": int(u.get("output_tokens", 0))})


class OpenAICompatClient(LLMClient):
    def __init__(self, model: str, api_key: str | None = None,
                 base_url: str = "https://api.openai.com/v1", max_tokens: int = 8192,
                 temperature: float | None = None, timeout: float = 600.0,
                 max_tokens_field: str = "max_tokens"):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens_field = max_tokens_field

    @staticmethod
    def _convert(system: str, messages: list) -> list:
        out = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant":
                text = "".join(b["text"] for b in m["content"] if b["type"] == "text")
                calls = [{"id": b["id"], "type": "function",
                          "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                         for b in m["content"] if b["type"] == "tool_use"]
                msg = {"role": "assistant", "content": text or None}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
                continue
            parts, pending_images = [], []
            for b in m["content"]:
                if b["type"] == "tool_result":
                    txt = "\n".join(c["text"] for c in b["content"] if c["type"] == "text")
                    if b.get("is_error"):
                        txt = "ERROR: " + txt
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": txt or "(ok)"})
                    pending_images += [c for c in b["content"] if c["type"] == "image"]
                elif b["type"] == "text":
                    parts.append({"type": "text", "text": b["text"]})
                elif b["type"] == "image":
                    parts.append(_oa_image(b))
            if pending_images:
                parts = [{"type": "text", "text": "Images returned by the tool calls above:"}] + \
                        [_oa_image(b) for b in pending_images] + parts
            if parts:
                out.append({"role": "user", "content": parts})
        return out

    def chat(self, system: str, messages: list, tools: list) -> LLMResponse:
        body = {"model": self.model, "messages": self._convert(system, messages),
                "tools": [{"type": "function", "function": {
                    "name": t["name"], "description": t["description"], "parameters": t["schema"]}}
                    for t in tools],
                self.max_tokens_field: self.max_tokens}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        data = _post(self.url, headers, body, self.timeout)
        msg = data["choices"][0]["message"]
        blocks = []
        if msg.get("content"):
            blocks.append(text_block(msg["content"]))
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {"__unparseable_arguments__": c["function"]["arguments"]}
            blocks.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"], "input": args})
        u = data.get("usage") or {}
        return LLMResponse(blocks, data["choices"][0].get("finish_reason", ""),
                           {"input": int(u.get("prompt_tokens", 0)), "output": int(u.get("completion_tokens", 0))})


def _oa_image(b: dict) -> dict:
    src = b["source"]
    return {"type": "image_url", "image_url": {"url": f"data:{src['media_type']};base64,{src['data']}"}}


class MockClient(LLMClient):
    """Replays a scripted list of responses; each item is a list of blocks or a
    callable(messages) -> list of blocks. Used for offline tests."""

    def __init__(self, script: list, model: str = "mock"):
        self.script = list(script)
        self.model = model
        self.calls = 0

    def chat(self, system: str, messages: list, tools: list) -> LLMResponse:
        if not self.script:
            return LLMResponse([text_block("(mock script exhausted)")], "end_turn")
        item = self.script.pop(0)
        blocks = item(messages) if callable(item) else item
        self.calls += 1
        out = []
        for i, b in enumerate(blocks):
            if b["type"] == "tool_use" and "id" not in b:
                b = {**b, "id": f"toolu_mock_{self.calls}_{i}"}
            out.append(b)
        return LLMResponse(out, "tool_use" if any(b["type"] == "tool_use" for b in out) else "end_turn")


def make_client(provider: str, model: str, base_url: str | None = None,
                api_key_env: str | None = None, temperature: float | None = None,
                max_tokens: int = 8192) -> LLMClient:
    key = os.environ.get(api_key_env) if api_key_env else None
    if provider == "anthropic":
        return AnthropicClient(model, key, base_url or "https://api.anthropic.com",
                               max_tokens=max_tokens, temperature=temperature)
    if provider == "openai":
        return OpenAICompatClient(model, key, base_url or "https://api.openai.com/v1",
                                  max_tokens=max_tokens, temperature=temperature)
    raise ValueError(f"unknown provider '{provider}' (use anthropic | openai)")


class FunctionClient(LLMClient):
    """Answers with fn(system, messages, tools) -> list of blocks. For offline tests
    with oracle stand-ins that read the structured parts of the prompt."""

    def __init__(self, fn, model: str = "function"):
        self.fn = fn
        self.model = model
        self.calls = 0

    def chat(self, system: str, messages: list, tools: list) -> LLMResponse:
        self.calls += 1
        blocks = self.fn(system, messages, tools)
        out = []
        for i, b in enumerate(blocks):
            if b["type"] == "tool_use" and "id" not in b:
                b = {**b, "id": f"toolu_fn_{self.calls}_{i}"}
            out.append(b)
        return LLMResponse(out, "tool_use" if any(b["type"] == "tool_use" for b in out) else "end_turn")


def prompt_text(messages: list) -> str:
    """All text of the first user message (helper for test stand-ins)."""
    return "\n".join(b.get("text", "") for b in messages[0]["content"] if b.get("type") == "text")


def client_from_spec(spec: str | None, temperature: float | None = None) -> LLMClient | None:
    """"provider:model" or "provider:model@base_url", e.g.
    anthropic:claude-opus-4-1   openai:gpt-4o   openai:Qwen2.5-VL-72B@http://localhost:8000/v1
    An optional "#ENV_NAME" suffix names the environment variable that holds the key."""
    if not spec:
        return None
    key_env = None
    if "#" in spec:
        spec, key_env = spec.rsplit("#", 1)
    provider, rest = spec.split(":", 1)
    model, base = (rest.split("@", 1) + [None])[:2] if "@" in rest else (rest, None)
    return make_client(provider, model, base, key_env, temperature)
