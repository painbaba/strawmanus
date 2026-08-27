"""Browser session management.

Strawberry's key structural advantage over Manus is that it runs in the user's
*real* browser, so logged-in state ("even behind login walls") just works and no
credentials are ever handled by the agent. Manus, by contrast, runs in a
disposable sandbox and re-authenticates from zero every run.

We support four modes:
  attach  - connect over CDP to a Chrome the user already launched with
            --remote-debugging-port=9222 (their live browser, their tabs)
  cloned  - persistent Chrome profile owned by strawmanus (default; real cookies
            after a one-time `strawmanus auth`, but never fights a live window)
  real    - the user's actual Chrome profile dir (Chrome must be closed)
  fresh   - clean context, optionally seeded with a saved storage_state
            (Dendrite's `dendrite auth --url ...` pattern) for cron/headless runs
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    async_playwright,
)

from ..config import Config, real_chrome_profile_dir


class SessionError(RuntimeError):
    pass


class BrowserSession:
    """Owns the Playwright lifecycle, the context, and the active tab."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._pw: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self.context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None

    # ------------------------------------------------------------------ start
    async def start(self, storage_state: Path | None = None) -> "BrowserSession":
        self.cfg.ensure_dirs()
        self._pw = await async_playwright().start()
        mode = self.cfg.profile

        if mode == "attach":
            await self._attach()
        elif mode == "fresh":
            await self._fresh(storage_state)
        else:  # cloned | real
            await self._persistent(mode)

        if self.context is None:
            raise SessionError(f"could not establish a browser context (mode={mode})")

        self.context.set_default_timeout(self.cfg.step_timeout_ms)
        pages = self.context.pages
        self.page = pages[0] if pages else await self.context.new_page()
        return self

    async def _attach(self) -> None:
        try:
            self._browser = await self._pw.chromium.connect_over_cdp(self.cfg.cdp_url)
        except Exception as exc:  # pragma: no cover - depends on live Chrome
            raise SessionError(
                f"No Chrome listening on {self.cfg.cdp_url}. Start one with:\n"
                f'  chrome.exe --remote-debugging-port=9222 '
                f'--user-data-dir="{self.cfg.user_data_dir}"\n'
                f"...or use --profile cloned. ({exc})"
            ) from exc
        self.context = (
            self._browser.contexts[0]
            if self._browser.contexts
            else await self._browser.new_context()
        )

    async def _persistent(self, mode: str) -> None:
        if mode == "real":
            src = real_chrome_profile_dir()
            if src is None:
                raise SessionError("could not locate a real Chrome profile directory")
            user_data_dir = src
        else:
            user_data_dir = self.cfg.user_data_dir

        try:
            self.context = await self._pw.chromium.launch_persistent_context(
                str(user_data_dir),
                channel=self.cfg.channel,
                headless=self.cfg.headless,
                args=["--disable-blink-features=AutomationControlled"],
                viewport=None if not self.cfg.headless else {"width": 1440, "height": 900},
            )
        except Exception as exc:
            hint = (
                " Chrome is probably already running against this profile — close it, "
                "or use --profile attach."
                if mode == "real"
                else ""
            )
            raise SessionError(f"failed to launch persistent Chrome: {exc}.{hint}") from exc

    async def _fresh(self, storage_state: Path | None) -> None:
        self._browser = await self._pw.chromium.launch(
            channel=self.cfg.channel, headless=self.cfg.headless
        )
        kwargs: dict = {"viewport": {"width": 1440, "height": 900}}
        if storage_state and Path(storage_state).exists():
            kwargs["storage_state"] = str(storage_state)
        self.context = await self._browser.new_context(**kwargs)

    # ------------------------------------------------------------------- tabs
    async def tabs(self) -> list[dict]:
        assert self.context
        out = []
        for i, p in enumerate(self.context.pages):
            try:
                title = await p.title()
            except Exception:
                title = "<closed>"
            out.append({"index": i, "url": p.url, "title": title,
                        "active": p is self.page})
        return out

    async def open_tab(self, url: str | None = None) -> Page:
        assert self.context
        page = await self.context.new_page()
        if url:
            await page.goto(url, wait_until="domcontentloaded")
        self.page = page
        return page

    async def switch_tab(self, index: int) -> Page:
        assert self.context
        pages = self.context.pages
        if not 0 <= index < len(pages):
            raise SessionError(f"no tab at index {index} (have {len(pages)})")
        self.page = pages[index]
        await self.page.bring_to_front()
        return self.page

    async def close_tab(self, index: int) -> None:
        assert self.context
        pages = self.context.pages
        if not 0 <= index < len(pages):
            raise SessionError(f"no tab at index {index}")
        victim = pages[index]
        await victim.close()
        remaining = self.context.pages
        if self.page is victim:
            self.page = remaining[0] if remaining else await self.context.new_page()

    # ---------------------------------------------------------------- restart
    async def restart(self, url: str | None = None) -> Page:
        """Manus's browser_restart: reset browser state, then navigate."""
        assert self.context
        try:
            await self.context.clear_cookies()
        except Exception:
            pass
        for p in list(self.context.pages)[1:]:
            try:
                await p.close()
            except Exception:
                pass
        self.page = self.context.pages[0] if self.context.pages else await self.context.new_page()
        if url:
            await self.page.goto(url, wait_until="domcontentloaded")
        return self.page

    # ------------------------------------------------------------------- auth
    async def save_storage_state(self, domain: str) -> Path:
        """Dendrite-style out-of-band auth: human logs in once, cookies persist."""
        assert self.context
        self.cfg.storage_dir.mkdir(parents=True, exist_ok=True)
        safe = domain.replace("/", "_").replace(":", "_")
        path = self.cfg.storage_dir / f"{safe}.json"
        await self.context.storage_state(path=str(path))
        return path

    def storage_state_for(self, domain: str) -> Path:
        safe = domain.replace("/", "_").replace(":", "_")
        return self.cfg.storage_dir / f"{safe}.json"

    # ------------------------------------------------------------------ close
    async def detach(self) -> None:
        """Drop the Playwright connection and leave the Chrome process running.

        Only meaningful in `attach` mode, where the browser belongs to the user: a
        turn-by-turn driver connects, acts, and disconnects many times, and closing
        the browser each time would throw away the logged-in session.
        """
        if self._pw:
            await self._pw.stop()
        self._pw = None
        self._browser = None
        self.context = None

    async def close(self) -> None:
        try:
            if self.context and self.cfg.profile in ("cloned", "real"):
                await self.context.close()
            elif self._browser:
                await self._browser.close()
        except Exception:
            pass
        if self._pw:
            await self._pw.stop()

    def wipe_cloned_profile(self) -> None:
        if self.cfg.user_data_dir.exists():
            shutil.rmtree(self.cfg.user_data_dir, ignore_errors=True)
