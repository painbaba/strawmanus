"""The action layer: Manus's 12 browser tools, verbatim names, plus 5 additions.

Manus's tool set is kept name-for-name because it is genuinely well designed and
LLMs generalize to it: index-based addressing with a coordinate fallback for when
"element detection is not perfect", a JS console escape hatch, and separate
scroll/view primitives.

The 5 additions carry Strawberry/Dendrite's wins into that shape:
    browser_find       - natural-language selector, cache-first
    browser_wait_for   - semantic wait instead of sleep loops
    browser_extract    - typed extraction that records its source URL
    browser_tabs       - multi-tab work
    browser_takeover   - human takes the wheel (2FA, captcha, payment)
"""
from __future__ import annotations

import asyncio
import json
import re
from collections import deque
from typing import Any, Awaitable, Callable, Optional

from playwright.async_api import Page

from ..config import Config
from .guard import Guard, Risk, redact
from .observe import Element, Observation, observe
from .selectors import SelectorResolver
from .session import BrowserSession

LLMFn = Callable[[str, str], Awaitable[str]]


class ActionError(RuntimeError):
    pass


class BrowserTools:
    """One instance per companion (tab lane). Holds the last snapshot."""

    def __init__(
        self,
        session: BrowserSession,
        cfg: Config,
        resolver: SelectorResolver,
        guard: Guard,
        llm: LLMFn | None = None,
        ledger: Any | None = None,
    ):
        self.s = session
        self.cfg = cfg
        self.resolver = resolver
        self.guard = guard
        self.llm = llm
        self.ledger = ledger
        self.last_obs: Optional[Observation] = None
        self.console: deque[str] = deque(maxlen=500)
        self._wired: set[int] = set()
        self.blocked: list[dict] = []

    # ------------------------------------------------------------------ plumbing
    @property
    def page(self) -> Page:
        if self.s.page is None:
            raise ActionError("no active page")
        self._wire(self.s.page)
        return self.s.page

    def _wire(self, page: Page) -> None:
        if id(page) in self._wired:
            return
        self._wired.add(id(page))
        page.on("console", lambda m: self.console.append(f"[{m.type}] {m.text}"[:500]))
        page.on("pageerror", lambda e: self.console.append(f"[pageerror] {e}"[:500]))

    async def snapshot(self, screenshot: bool = False, note: str = "") -> Observation:
        obs = await observe(
            self.page,
            max_interactive=self.cfg.max_interactive,
            screenshot=screenshot,
            tabs=await self.s.tabs(),
            note=note,
        )
        self.last_obs = obs
        return obs

    async def _element(self, index: int) -> tuple[Element | None, str]:
        """Resolve a snapshot index to (element, selector)."""
        if self.last_obs is None:
            await self.snapshot()
        el = self.last_obs.by_index(index) if self.last_obs else None
        return el, f'[data-sm-id="{index}"]'

    def _gate(self, action: str, args: dict, el: Element | None) -> tuple[bool, str]:
        text = (el.text if el else "") or args.get("_hint", "")
        approved, verdict = self.guard.check(action, args, text, self.page.url)
        if not approved:
            self.blocked.append({"action": action, "reason": verdict.reason,
                                 "preview": verdict.preview})
        return approved, verdict.reason

    # =========================================================== Manus's 12 ====
    async def browser_view(self, screenshot: bool = False) -> Observation:
        """View content of the current browser page."""
        return await self.snapshot(screenshot=screenshot)

    async def browser_navigate(self, url: str) -> Observation:
        """Navigate browser to specified URL. Must include protocol prefix."""
        if not re.match(r"^[a-z]+://", url):
            url = "https://" + url
        try:
            await self.page.goto(url, wait_until="domcontentloaded",
                                 timeout=self.cfg.step_timeout_ms)
        except Exception as exc:
            return await self.snapshot(note=f"navigate warning: {exc}")
        return await self.snapshot(note=f"navigated to {url}")

    async def browser_restart(self, url: str | None = None) -> Observation:
        """Restart browser (reset state) and navigate to specified URL."""
        await self.s.restart(url)
        self._wired.clear()
        self.console.clear()
        return await self.snapshot(note="browser restarted")

    async def browser_click(
        self,
        index: int | None = None,
        coordinate_x: float | None = None,
        coordinate_y: float | None = None,
    ) -> Observation:
        """Click an element by index, or by viewport coordinates as a fallback."""
        el, selector = (None, "")
        if index is not None:
            el, selector = await self._element(index)
        ok, reason = self._gate("browser_click",
                                {"index": index, "coordinate_x": coordinate_x}, el)
        if not ok:
            return await self.snapshot(note=f"BLOCKED by safety gate: {reason}")

        try:
            if index is not None:
                loc = self.page.locator(selector).first
                await loc.scroll_into_view_if_needed(timeout=4000)
                await loc.click(timeout=self.cfg.step_timeout_ms)
            elif coordinate_x is not None and coordinate_y is not None:
                await self.page.mouse.click(coordinate_x, coordinate_y)
            else:
                raise ActionError("browser_click needs index or coordinate_x/coordinate_y")
        except Exception as exc:
            # Manus's own doctrine: detection is imperfect — fall back to coords.
            if index is not None and el is not None:
                try:
                    await self.page.mouse.click(el.x, el.y)
                    await self._settle()
                    return await self.snapshot(
                        note=f"index click failed ({type(exc).__name__}); "
                             f"coordinate fallback at ({el.x},{el.y}) succeeded")
                except Exception as exc2:
                    return await self.snapshot(
                        screenshot=self.cfg.screenshot_on_failure,
                        note=f"click failed: {exc2}")
            return await self.snapshot(screenshot=self.cfg.screenshot_on_failure,
                                       note=f"click failed: {exc}")
        await self._settle()
        target = el.text[:60] if el else f"({coordinate_x},{coordinate_y})"
        return await self.snapshot(note=f"clicked {target!r}")

    async def browser_input(
        self,
        text: str,
        press_enter: bool = False,
        index: int | None = None,
        coordinate_x: float | None = None,
        coordinate_y: float | None = None,
    ) -> Observation:
        """Overwrite text in an editable element (index or coordinates)."""
        el, selector = (None, "")
        if index is not None:
            el, selector = await self._element(index)
        ok, reason = self._gate("browser_input",
                                {"press_enter": press_enter, "index": index}, el)
        if not ok:
            return await self.snapshot(note=f"BLOCKED by safety gate: {reason}")

        shown = redact(text, (el.text if el else "") + (el.type if el else ""))
        try:
            if index is not None:
                loc = self.page.locator(selector).first
                await loc.scroll_into_view_if_needed(timeout=4000)
                await loc.fill("")
                await loc.type(text, delay=12)
            else:
                if coordinate_x is None or coordinate_y is None:
                    raise ActionError("browser_input needs index or coordinates")
                await self.page.mouse.click(coordinate_x, coordinate_y)
                await self.page.keyboard.press("Control+A")
                await self.page.keyboard.type(text, delay=12)
            if press_enter:
                await self.page.keyboard.press("Enter")
                await self._settle()
        except Exception as exc:
            return await self.snapshot(screenshot=self.cfg.screenshot_on_failure,
                                       note=f"input failed: {exc}")
        return await self.snapshot(
            note=f"typed {shown!r} into {(el.text[:40] if el else 'coords')!r}"
                 + (" + Enter" if press_enter else ""))

    async def browser_move_mouse(self, coordinate_x: float,
                                 coordinate_y: float) -> Observation:
        """Move cursor to a position (reveals hover menus)."""
        await self.page.mouse.move(coordinate_x, coordinate_y)
        await asyncio.sleep(0.4)
        return await self.snapshot(note=f"moved mouse to ({coordinate_x},{coordinate_y})")

    async def browser_press_key(self, key: str) -> Observation:
        """Simulate a key press. Supports combinations, e.g. Control+Enter."""
        hint = ""
        if self.last_obs:
            hint = self.last_obs.title
        ok, reason = self._gate("browser_press_key", {"key": key, "_hint": hint}, None)
        if not ok:
            return await self.snapshot(note=f"BLOCKED by safety gate: {reason}")
        await self.page.keyboard.press(key)
        await self._settle()
        return await self.snapshot(note=f"pressed {key}")

    async def browser_select_option(self, index: int, option: int) -> Observation:
        """Select an option (0-based) from a dropdown element."""
        el, selector = await self._element(index)
        ok, reason = self._gate("browser_select_option", {"index": index}, el)
        if not ok:
            return await self.snapshot(note=f"BLOCKED by safety gate: {reason}")
        try:
            await self.page.locator(selector).first.select_option(index=option)
        except Exception as exc:
            return await self.snapshot(note=f"select_option failed: {exc}")
        await self._settle()
        label = el.options[option] if el and 0 <= option < len(el.options) else str(option)
        return await self.snapshot(note=f"selected option {option} ({label!r})")

    async def browser_scroll_up(self, to_top: bool = False) -> Observation:
        if to_top:
            await self.page.evaluate("window.scrollTo(0, 0)")
        else:
            await self.page.mouse.wheel(0, -int(await self._vh() * 0.85))
        await asyncio.sleep(0.35)
        return await self.snapshot(note="scrolled up" + (" to top" if to_top else ""))

    async def browser_scroll_down(self, to_bottom: bool = False) -> Observation:
        if to_bottom:
            await self.page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        else:
            await self.page.mouse.wheel(0, int(await self._vh() * 0.85))
        await asyncio.sleep(0.35)
        return await self.snapshot(note="scrolled down" + (" to bottom" if to_bottom else ""))

    async def browser_console_exec(self, javascript: str) -> dict:
        """Execute JS in the page. The escape hatch when DOM interaction fails."""
        ok, reason = self._gate("browser_console_exec", {"javascript": javascript}, None)
        if not ok:
            return {"blocked": True, "reason": reason}
        # Playwright wants an expression; callers naturally write either an expression
        # or a statement body with `return`. Sniffing for the word "return" gets this
        # wrong in both directions — an IIFE containing it would be wrapped again and
        # its value discarded — so evaluate as an expression and only fall back to a
        # function body if the engine itself says that was not valid syntax.
        try:
            return {"result": _truncate(await self.page.evaluate(javascript))}
        except Exception as exc:
            if "SyntaxError" not in type(exc).__name__ and "SyntaxError" not in str(exc):
                return {"error": str(exc)[:500]}
        try:
            wrapped = f"(() => {{ {javascript} }})()"
            return {"result": _truncate(await self.page.evaluate(wrapped))}
        except Exception as exc:
            return {"error": str(exc)[:500]}

    async def browser_console_view(self, max_lines: int = 100) -> dict:
        """View browser console output."""
        lines = list(self.console)[-max_lines:]
        return {"lines": lines, "count": len(lines)}

    # ==================================================== the 5 additions =====
    async def browser_find(self, description: str) -> dict:
        """Resolve a natural-language description to an element index (cache-first)."""
        obs = self.last_obs or await self.snapshot()
        res = await self.resolver.resolve(self.page, description, obs)
        if not res.ok:
            return {"found": False, "error": res.error, "source": res.source}
        el = obs.by_index(res.index) if res.index is not None else None
        return {
            "found": True,
            "index": res.index,
            "selector": res.selector,
            "coordinate_x": res.x, "coordinate_y": res.y,
            "text": el.text[:80] if el else "",
            "source": res.source,          # cache | healed | llm
            "llm_calls": res.llm_calls,
        }

    async def browser_wait_for(
        self,
        description: str | None = None,
        state: str | None = None,
        timeout: int = 15_000,
    ) -> Observation:
        """Semantic wait. state: load|networkidle|selector-ish; or a description."""
        try:
            if state in ("load", "domcontentloaded", "networkidle"):
                await self.page.wait_for_load_state(state, timeout=timeout)
            elif description:
                # try a text-based wait first; fall back to network idle
                try:
                    await self.page.get_by_text(
                        re.compile(re.escape(description.strip()[:40]), re.I)
                    ).first.wait_for(timeout=timeout)
                except Exception:
                    await self.page.wait_for_load_state("networkidle", timeout=timeout)
            else:
                await self.page.wait_for_load_state("networkidle", timeout=timeout)
        except Exception as exc:
            return await self.snapshot(note=f"wait_for timed out: {type(exc).__name__}")
        return await self.snapshot(note=f"wait satisfied ({description or state})")

    async def browser_extract(self, description: str,
                              schema: dict | None = None) -> dict:
        """Typed structured extraction from the current page, with source recorded."""
        obs = self.last_obs or await self.snapshot()
        if self.llm is None:
            return {"error": "no LLM configured for extraction"}
        shape = json.dumps(schema) if schema else '{"value": <the answer>}'
        system = ("Extract exactly what is asked from the page content. Reply with ONLY "
                  "JSON matching the requested shape. Use null for anything not present "
                  "on the page. Never invent values.")
        user = (f"URL: {obs.url}\nTitle: {obs.title}\n\nPage content:\n"
                f"{obs.markdown[:self.cfg.max_markdown_chars]}\n\n"
                f"Extract: {description}\nJSON shape: {shape}")
        raw = await self.llm(system, user)
        data = _parse_json(raw)
        if self.ledger is not None and data:
            self.ledger.record(description, data, obs.url, obs.title)
        return {"data": data, "source_url": obs.url, "source_title": obs.title}

    async def browser_tabs(self, action: str = "list", index: int | None = None,
                           url: str | None = None) -> dict:
        """Multi-tab control: list | open | switch | close."""
        if action == "open":
            await self.s.open_tab(url)
            self.last_obs = None
        elif action == "switch":
            if index is None:
                return {"error": "switch needs index"}
            await self.s.switch_tab(index)
            self.last_obs = None
        elif action == "close":
            if index is None:
                return {"error": "close needs index"}
            await self.s.close_tab(index)
            self.last_obs = None
        return {"tabs": await self.s.tabs()}

    async def browser_takeover(self, reason: str) -> dict:
        """Hand the wheel to the human (2FA, captcha, payment, anything sensitive)."""
        print(f"\n  🖐  takeover requested: {reason}")
        print(f"      page: {self.page.url}")
        print("      Do it in the browser window, then press Enter here.")
        try:
            await asyncio.get_event_loop().run_in_executor(None, input, "      ready> ")
        except Exception:
            pass
        obs = await self.snapshot(note=f"resumed after human takeover ({reason})")
        return {"resumed": True, "url": obs.url, "title": obs.title}

    # ------------------------------------------------------------------ helpers
    async def _settle(self) -> None:
        try:
            await self.page.wait_for_load_state("domcontentloaded", timeout=6000)
        except Exception:
            pass
        await asyncio.sleep(0.25)

    async def _vh(self) -> int:
        try:
            return int(await self.page.evaluate("window.innerHeight"))
        except Exception:
            return 800


def _truncate(value: Any, limit: int = 4000) -> Any:
    try:
        s = json.dumps(value)
    except Exception:
        s = str(value)
    return s[:limit] + ("...[truncated]" if len(s) > limit else "")


def _parse_json(raw: str) -> Any:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"[\{\[].*[\}\]]", raw, re.S)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return {"raw": raw[:1000]}
