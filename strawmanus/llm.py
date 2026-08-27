"""LLM layer: Anthropic client + the tool schemas the agent loop exposes.

Two models by design (Strawberry meters credits; Manus burns a full planner call
per step). The planner drives the loop; the worker handles cheap, high-volume DOM
chores — selector resolution and extraction.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

from .config import Config


class LLMUnavailable(RuntimeError):
    pass


# ----------------------------------------------------------------- tool schemas
def _s(**props: Any) -> dict:
    return {"type": "object", "properties": props}


BROWSER_TOOLS: list[dict] = [
    # ---- Manus's 12, names and parameters preserved -------------------------
    {"name": "browser_view",
     "description": "View content of the current browser page. Returns indexed "
                    "interactive elements for the visible viewport plus a markdown "
                    "rendering of the whole page. Set screenshot=true only when the "
                    "DOM is genuinely ambiguous (canvas, map, image).",
     "input_schema": _s(screenshot={"type": "boolean",
                                    "description": "Attach a viewport screenshot."})},
    {"name": "browser_navigate",
     "description": "Navigate browser to specified URL.",
     "input_schema": {**_s(url={"type": "string",
                                "description": "Complete URL to visit. Must include "
                                               "protocol prefix."}),
                      "required": ["url"]}},
    {"name": "browser_restart",
     "description": "Restart browser and navigate to specified URL. Use when browser "
                    "state needs to be reset.",
     "input_schema": {**_s(url={"type": "string"}), "required": ["url"]}},
    {"name": "browser_click",
     "description": "Click on elements in the current browser page. Prefer index; use "
                    "coordinates when the element is not in the indexed list.",
     "input_schema": _s(index={"type": "integer", "description": "Index number of the "
                                                                "element to click"},
                        coordinate_x={"type": "number"},
                        coordinate_y={"type": "number"})},
    {"name": "browser_input",
     "description": "Overwrite text in editable elements on the current browser page.",
     "input_schema": {**_s(text={"type": "string", "description": "Complete text to write"},
                           press_enter={"type": "boolean",
                                        "description": "Press Enter after input"},
                           index={"type": "integer"},
                           coordinate_x={"type": "number"},
                           coordinate_y={"type": "number"}),
                      "required": ["text", "press_enter"]}},
    {"name": "browser_move_mouse",
     "description": "Move cursor to specified position on the current browser page. "
                    "Useful to reveal hover menus.",
     "input_schema": {**_s(coordinate_x={"type": "number"}, coordinate_y={"type": "number"}),
                      "required": ["coordinate_x", "coordinate_y"]}},
    {"name": "browser_press_key",
     "description": "Simulate key press in the current browser page. Supports key "
                    "combinations (e.g., Control+Enter).",
     "input_schema": {**_s(key={"type": "string"}), "required": ["key"]}},
    {"name": "browser_select_option",
     "description": "Select a specified option from a dropdown list element.",
     "input_schema": {**_s(index={"type": "integer"},
                           option={"type": "integer",
                                   "description": "Option number to select, starting from 0"}),
                      "required": ["index", "option"]}},
    {"name": "browser_scroll_up",
     "description": "Scroll up the current browser page.",
     "input_schema": _s(to_top={"type": "boolean", "description": "Jump to page top"})},
    {"name": "browser_scroll_down",
     "description": "Scroll down the current browser page.",
     "input_schema": _s(to_bottom={"type": "boolean", "description": "Jump to page bottom"})},
    {"name": "browser_console_exec",
     "description": "Execute JavaScript code in browser console. The escape hatch when "
                    "normal DOM interaction fails.",
     "input_schema": {**_s(javascript={"type": "string"}), "required": ["javascript"]}},
    {"name": "browser_console_view",
     "description": "View browser console output for logs and errors.",
     "input_schema": _s(max_lines={"type": "integer"})},

    # ---- the 5 additions ----------------------------------------------------
    {"name": "browser_find",
     "description": "Resolve a natural-language element description to an index. "
                    "Answers from a self-healing selector cache when possible, so it is "
                    "much cheaper than re-reading the page. Use it on pages you have "
                    "visited before.",
     "input_schema": {**_s(description={"type": "string",
                                        "description": "e.g. 'the new email button'"}),
                      "required": ["description"]}},
    {"name": "browser_wait_for",
     "description": "Wait for a described condition or load state instead of guessing "
                    "at sleeps.",
     "input_schema": _s(description={"type": "string",
                                     "description": "e.g. 'the results table to load'"},
                        state={"type": "string",
                               "enum": ["load", "domcontentloaded", "networkidle"]},
                        timeout={"type": "integer"})},
    {"name": "browser_extract",
     "description": "Extract structured, typed data from the current page. The source "
                    "URL is recorded in the citation ledger automatically. Returns null "
                    "for anything not actually on the page.",
     "input_schema": {**_s(description={"type": "string"},
                           schema={"type": "object",
                                   "description": "Desired JSON shape"}),
                      "required": ["description"]}},
    {"name": "browser_tabs",
     "description": "List, open, switch or close tabs.",
     "input_schema": {**_s(action={"type": "string",
                                   "enum": ["list", "open", "switch", "close"]},
                           index={"type": "integer"}, url={"type": "string"}),
                      "required": ["action"]}},
    {"name": "browser_takeover",
     "description": "Hand control to the human for a sensitive or blocked step (2FA, "
                    "captcha, payment, login). Blocks until they say they are done.",
     "input_schema": {**_s(reason={"type": "string"}), "required": ["reason"]}},
]

AGENT_TOOLS: list[dict] = BROWSER_TOOLS + [
    {"name": "plan_update",
     "description": "Rewrite the todo list. Call this after finishing a step so progress "
                    "stays visible.",
     "input_schema": {**_s(steps={"type": "array",
                                  "items": {"type": "object",
                                            "properties": {"text": {"type": "string"},
                                                           "done": {"type": "boolean"}}}}),
                      "required": ["steps"]}},
    {"name": "note_fact",
     "description": "Record one fact with the URL you actually read it from. A fact with "
                    "no source cannot appear in the final report, so record as you go. "
                    "Search-engine result pages are rejected as sources.",
     "input_schema": {**_s(key={"type": "string", "description": "e.g. 'Linear:pricing:pro'"},
                           value={"type": ["string", "number", "boolean", "null"]},
                           source_url={"type": "string"},
                           entity={"type": "string"}),
                      "required": ["key", "value", "source_url"]}},
    {"name": "message_notify_user",
     "description": "Send a progress update to the user. No reply expected.",
     "input_schema": {**_s(text={"type": "string"}), "required": ["text"]}},
    {"name": "idle",
     "description": "Terminal state. Call this exactly once, when the task is complete, "
                    "with the final markdown deliverable and an honest autonomy rating.",
     "input_schema": {**_s(summary={"type": "string",
                                    "description": "Final markdown deliverable"},
                           autonomy={"type": "integer",
                                     "description": "1-10, how autonomously you finished"},
                           blockers={"type": "array", "items": {"type": "string"}}),
                      "required": ["summary"]}},
]


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    by_model: dict[str, int] = field(default_factory=dict)

    def add(self, model: str, usage: Any) -> None:
        self.calls += 1
        self.by_model[model] = self.by_model.get(model, 0) + 1
        self.input_tokens += getattr(usage, "input_tokens", 0) or 0
        self.output_tokens += getattr(usage, "output_tokens", 0) or 0

    def __str__(self) -> str:
        return (f"{self.calls} llm calls "
                f"({self.input_tokens} in / {self.output_tokens} out) "
                f"{self.by_model}")


class LLM:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.usage = Usage()
        self._client = None

    @property
    def client(self):
        if self._client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise LLMUnavailable(
                    "ANTHROPIC_API_KEY is not set. export it, or run with "
                    "--dry-run to exercise the browser layer without a model.")
            try:
                from anthropic import AsyncAnthropic
            except ImportError as exc:  # pragma: no cover
                raise LLMUnavailable("pip install anthropic") from exc
            self._client = AsyncAnthropic()
        return self._client

    # -------------------------------------------------------------- small calls
    async def complete(self, system: str, user: str, model: Optional[str] = None,
                       max_tokens: int = 1024) -> str:
        model = model or self.cfg.worker_model
        resp = await self.client.messages.create(
            model=model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
        )
        self.usage.add(model, resp.usage)
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    # --------------------------------------------------------------- loop calls
    async def step(self, system: str, messages: list[dict],
                   tools: list[dict] | None = None,
                   model: Optional[str] = None) -> Any:
        model = model or self.cfg.planner_model
        resp = await self.client.messages.create(
            model=model,
            max_tokens=self.cfg.max_tokens_out,
            system=system,
            messages=messages,
            tools=tools if tools is not None else AGENT_TOOLS,
        )
        self.usage.add(model, resp.usage)
        return resp

    def worker_fn(self):
        """A plain (system, user) -> str callable for selectors.py / extraction."""
        async def _fn(system: str, user: str) -> str:
            return await self.complete(system, user, model=self.cfg.worker_model)
        return _fn
