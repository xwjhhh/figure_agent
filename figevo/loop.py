"""The agent main loop shared by the planner and the editor.

    while not done:
        response = model(context)
        if response has tool calls: run them, append results
        else: done

Stop conditions: a tool returns finish=True, max turns, token budget, the model
ends without a tool call, a call is repeated identically too many times, or the
user cancels.
Tool inputs are validated against their JSON schema; errors go back to the model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from threading import Event
from typing import Any, Callable

from jsonschema import Draft202012Validator

from .llm import LLMClient, text_block


@dataclass
class ToolOutput:
    content: list                  # blocks (text / image)
    is_error: bool = False
    finish: bool = False
    payload: Any = None


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    fn: Callable[[dict], ToolOutput]

    def __post_init__(self):
        self._validator = Draft202012Validator(self.schema)

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "schema": self.schema}

    def run(self, args: dict) -> ToolOutput:
        errors = sorted(self._validator.iter_errors(args), key=lambda e: list(e.path))
        if errors:
            msg = "; ".join(f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}" for e in errors[:5])
            return ToolOutput([text_block(f"Invalid arguments for {self.name}: {msg}")], is_error=True)
        try:
            return self.fn(args)
        except Exception as exc:  # tool bugs must not kill the loop
            return ToolOutput([text_block(f"{self.name} failed: {type(exc).__name__}: {exc}")], is_error=True)


@dataclass
class LoopResult:
    messages: list
    stop: str
    turns: int
    usage: dict = field(default_factory=lambda: {"input": 0, "output": 0})
    payloads: list = field(default_factory=list)
    final_text: str = ""


def keep_latest_images(messages: list, keep: int = 1) -> list:
    """Context compaction: replace all but the newest ``keep`` images with a note."""
    seen = 0
    out = []
    for m in reversed(messages):
        blocks = []
        for b in m["content"]:
            if b["type"] == "image":
                seen += 1
                blocks.append(b if seen <= keep else text_block("[older render omitted]"))
            elif b["type"] == "tool_result":
                inner = []
                for c in b["content"]:
                    if c["type"] == "image":
                        seen += 1
                        inner.append(c if seen <= keep else text_block("[older render omitted]"))
                    else:
                        inner.append(c)
                blocks.append({**b, "content": inner})
            else:
                blocks.append(b)
        out.append({"role": m["role"], "content": blocks})
    return list(reversed(out))


def run_tool_loop(client: LLMClient, system: str, messages: list, tools: list[Tool],
                  max_turns: int, token_budget: int, require_finish_tool: bool = False,
                  compact: Callable[[list], list] | None = None, repeat_warn: int = 3,
                  repeat_stop: int = 5, log: Callable[[dict], None] | None = None,
                  *, cancel: Event | None = None) -> LoopResult:
    """Run until a stop condition, retaining completed tool results on interruption."""
    if max_turns < 0 or token_budget < 0:
        raise ValueError("max_turns and token_budget must be non-negative")

    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    usage = {"input": 0, "output": 0}
    payloads: list = []
    last_sig, repeats, nudges = None, 0, 0
    turns = 0
    final_text = ""

    def result(stop: str) -> LoopResult:
        return LoopResult(messages, stop, turns, usage, payloads, final_text)

    def interrupted() -> bool:
        return cancel is not None and cancel.is_set()

    def tool_result(call: dict, out: ToolOutput) -> dict:
        return {"type": "tool_result", "tool_use_id": call["id"],
                "is_error": out.is_error, "content": out.content}

    try:
        while True:
            if interrupted():
                return result("interrupted")
            if usage["input"] + usage["output"] >= token_budget:
                return result("token_budget")
            if turns >= max_turns:
                return result("max_turns")

            ctx = compact(messages) if compact else messages
            if interrupted():
                return result("interrupted")
            resp = client.chat(system, ctx, specs)
            turns += 1
            usage["input"] += resp.usage.get("input", 0)
            usage["output"] += resp.usage.get("output", 0)
            messages.append({"role": "assistant", "content": resp.blocks})
            calls = [b for b in resp.blocks if b["type"] == "tool_use"]
            final_text = "".join(b["text"] for b in resp.blocks if b["type"] == "text")
            results, finished, batch_stop = [], False, None
            try:
                if log:
                    log({"turn": turns, "calls": [{"name": c["name"], "input": c["input"]} for c in calls],
                         "text": final_text[:2000], "usage": resp.usage})
                for call in calls:
                    if interrupted():
                        batch_stop = "interrupted"
                        break
                    name = call["name"]
                    sig = json.dumps([name, call["input"]], sort_keys=True)
                    repeats = repeats + 1 if sig == last_sig else 1
                    last_sig = sig
                    if name not in by_name:
                        out = ToolOutput([text_block(f"Unknown tool '{name}'.")], is_error=True)
                    elif repeats >= repeat_stop:
                        out = ToolOutput([text_block("Stopped: identical call repeated too many times.")],
                                         is_error=True)
                        results.append(tool_result(call, out))
                        batch_stop = "repeat_stop"
                        break
                    elif repeats >= repeat_warn:
                        out = ToolOutput([text_block("This exact call was already made several times with "
                                                     "the same result. Change your approach or finish.")],
                                         is_error=True)
                    else:
                        out = by_name[name].run(call["input"])
                    if out.payload is not None:
                        payloads.append({"tool": name, "payload": out.payload})
                    results.append(tool_result(call, out))
                    finished = finished or out.finish
            finally:
                if calls:
                    for call in calls[len(results):]:
                        results.append(tool_result(call, ToolOutput(
                            [text_block("Tool call did not complete: the loop stopped.")], is_error=True)))
                    messages.append({"role": "user", "content": results})

            if interrupted():
                return result("interrupted")
            if batch_stop is not None:
                return result(batch_stop)
            if finished:
                return result("finish_tool")
            if not calls:
                if not require_finish_tool or nudges >= 2:
                    return result("model_ended")
                nudges += 1
                names = ", ".join(sorted(by_name))
                messages.append({"role": "user", "content": [text_block(
                    f"You must finish by calling one of the tools ({names}).")]})
    except KeyboardInterrupt:
        return result("interrupted")
