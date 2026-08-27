"""Olymp Trade adapter.

The honest problem this solves: nobody can hard-code selectors for this site. It is
a heavily-obfuscated SPA whose class names change between deploys, and its chart is
a `<canvas>`, so there is no DOM to read prices out of.

So the adapter is *discovery-based* rather than hard-coded. Each control is named by
what a human would call it, resolved through the self-healing selector cache, and
confirmed once by the human during `calibrate`. After that, reading state and
placing a trade cost zero model calls for element resolution, and a site redeploy
re-heals instead of silently clicking the wrong thing.

Two safety properties are structural, not advisory:

  * `detect_mode()` returns "real" when it cannot prove the account is a demo.
    An unrecognised DOM therefore fails *closed* — it can never quietly trade real
    money because a label moved.
  * Settlement is computed from the balance delta, not from a "you won!" banner,
    so a misread toast cannot inflate the journal that gates live trading.
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

# Logical control name -> how a human would describe it. These are the cache keys.
CONTROLS: dict[str, str] = {
    "balance":      "the account balance amount in the top bar",
    "account_type": "the account type indicator showing Demo or Real account",
    "asset":        "the currently selected asset or currency pair name",
    "payout":       "the payout percentage shown on the trade panel",
    "amount_input": "the trade amount or investment input field",
    "expiry":       "the expiry time or duration control on the trade panel",
    "up_button":    "the green Up / Higher / Buy button that opens an upward trade",
    "down_button":  "the red Down / Lower / Sell button that opens a downward trade",
    "current_price": "the current price of the selected asset",
}

# Text that proves a demo account. Anything not matching is treated as real.
DEMO_MARKERS = ("demo", "practice", "training", "virtual", "sandbox")
REAL_MARKERS = ("real", "live", "standard", "vip")

TRADE_URL = "https://olymptrade.com/platform"

# Numeric readouts scraped in one pass for `probe`.
_PROBE_JS = r"""
(() => {
  const out = [];
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const seen = new Set();
  let node;
  while ((node = walk.nextNode())) {
    const t = (node.textContent || '').trim();
    if (!t || t.length > 40) continue;
    if (!/[0-9]/.test(t)) continue;
    const el = node.parentElement;
    if (!el) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) continue;
    const key = t + '@' + Math.round(r.x) + ',' + Math.round(r.y);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({text: t, tag: el.tagName.toLowerCase(),
              cls: (el.className || '').toString().slice(0, 60),
              x: Math.round(r.x + r.width / 2), y: Math.round(r.y + r.height / 2)});
    if (out.length >= 120) break;
  }
  return out;
})()
"""


def parse_number(text: str) -> Optional[float]:
    """Pull a number out of '$1,234.56', '10 000,50', '82%', '+82'."""
    if not text:
        return None
    t = text.replace(" ", " ").strip()
    t = re.sub(r"[^0-9.,\-]", "", t)
    if not t or t in ("-", ".", ","):
        return None
    # 1.234,56 (European) vs 1,234.56 (US)
    if "," in t and "." in t:
        t = t.replace(".", "").replace(",", ".") if t.rfind(",") > t.rfind(".") \
            else t.replace(",", "")
    elif "," in t:
        frac = t.split(",")[-1]
        t = t.replace(",", "." if len(frac) in (1, 2) else "")
    try:
        return float(t)
    except ValueError:
        return None


def parse_payout(text: str) -> Optional[float]:
    """'82%' or '+82%' -> 0.82. Returns a fraction, never a percentage."""
    n = parse_number(text)
    if n is None:
        return None
    return n / 100.0 if n > 1.5 else n


@dataclass
class MarketView:
    """Everything needed to reason about one trade, gathered in a single call."""
    ok: bool = True
    mode: str = "real"                 # fail-safe default
    mode_evidence: str = ""
    asset: str = ""
    balance: Optional[float] = None
    payout_pct: Optional[float] = None
    current_price: Optional[str] = None
    expiry_label: str = ""
    server_time: str = ""
    url: str = ""
    screenshot: Optional[str] = None   # base64 PNG of the chart region
    missing: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def render(self) -> str:
        from . import ev
        lines = [
            f"account      {self.mode.upper()}  ({self.mode_evidence or 'no evidence'})",
            f"asset        {self.asset or '?'}",
            f"balance      {self.balance if self.balance is not None else '?'}",
            f"payout       {f'{self.payout_pct * 100:.0f}%' if self.payout_pct else '?'}",
            f"price        {self.current_price or '?'}",
            f"expiry       {self.expiry_label or '?'}",
            f"clock        {self.server_time or '?'}",
        ]
        if self.payout_pct:
            b = ev.breakeven_winrate(self.payout_pct)
            lines.append(f"break-even   {b * 100:.1f}% hit rate required to not lose money")
        if self.missing:
            lines.append(f"UNREAD       {', '.join(self.missing)} — run `trade calibrate`")
        for w in self.warnings:
            lines.append(f"WARNING      {w}")
        return "\n".join(lines)


class OlympAdapter:
    """Thin, cache-first wrapper over BrowserTools for one trading platform."""

    def __init__(self, tools: Any, *, url: str = TRADE_URL):
        self.tools = tools
        self.url = url
        self._resolved: dict[str, int] = {}
        self.last_click_t: Optional[float] = None

    # ------------------------------------------------------------------ plumbing
    async def open(self) -> str:
        obs = await self.tools.browser_navigate(self.url)
        return obs.render(max_md=2000)

    async def _find(self, control: str) -> tuple[Optional[int], str]:
        """Resolve one logical control to an element index, cache-first."""
        desc = CONTROLS.get(control, control)
        out = await self.tools.browser_find(desc)
        if out.get("found") and out.get("index") is not None:
            self._resolved[control] = int(out["index"])
            return int(out["index"]), str(out.get("source", "?"))
        return None, str(out.get("source", "miss"))

    async def _text(self, control: str) -> tuple[str, str]:
        """Read the current value of a control. Returns (text, source).

        This reads the *live* DOM rather than the snapshot. `browser_find` reuses one
        snapshot for a whole call, and a snapshot is a point-in-time copy — so a value
        that changes mid-call (a stake debit arriving over the websocket) could never
        be observed, and trade verification would report "nothing happened" for a trade
        that had in fact opened. Freshness is the whole requirement here.
        """
        idx, source = await self._find(control)
        if idx is None:
            return "", source
        # Evaluate against the page directly rather than through
        # `browser_console_exec`: that tool JSON-encodes its result for the model, so
        # a balance of "Đ10,251.57" comes back as '"\\u011010,251.57"' and the escape
        # digits get parsed as part of the number. Values a trade is sized on must not
        # pass through a display encoder.
        live = ""
        try:
            raw = await self.tools.s.page.evaluate(
                """(id) => { const e = document.querySelector(`[data-sm-id="${id}"]`);
                             if (!e) return "";
                             return (e.value || e.textContent || "").trim(); }""", idx)
            live = str(raw or "").strip()
        except Exception:
            live = ""
        if live:
            return live, source
        # Fall back to the snapshot copy only if the element has since detached.
        el, _ = await self.tools._element(idx)
        if el is None:
            return "", source
        pair = ((el.value, el.text) if el.tag in ("input", "textarea")
                else (el.text, el.value))
        return (pair[0] or pair[1] or "").strip(), source

    # --------------------------------------------------------------- observation
    async def detect_mode(self) -> tuple[str, str]:
        """Demo or real. Fails closed: anything unproven is treated as real."""
        text, _ = await self._text("account_type")
        low = text.lower()
        if any(m in low for m in DEMO_MARKERS):
            return "demo", f"account indicator reads {text!r}"
        if any(m in low for m in REAL_MARKERS):
            return "real", f"account indicator reads {text!r}"

        # Fall back to a page-wide scan before giving up.
        res = await self.tools.browser_console_exec(
            "(document.body.innerText||'').slice(0, 4000).toLowerCase()")
        body = str(res.get("result") or "")
        hits = [m for m in DEMO_MARKERS if m in body]
        if hits and not any(m in body for m in ("real account", "live account")):
            return "demo", f"page text contains {hits[0]!r} and no real-account marker"
        return "real", ("could not prove this is a demo account — treating it as REAL, "
                        "which blocks trading until calibration succeeds")

    async def market_view(self, *, screenshot: bool = True) -> MarketView:
        """One call, everything needed to reason. This is the main read path."""
        view = MarketView(url=self.tools.s.page.url if self.tools.s.page else "")
        await self.tools.snapshot()

        view.mode, view.mode_evidence = await self.detect_mode()

        balance_text, _ = await self._text("balance")
        view.balance = parse_number(balance_text)
        if view.balance is None:
            view.missing.append("balance")

        payout_text, _ = await self._text("payout")
        view.payout_pct = parse_payout(payout_text)
        if view.payout_pct is None:
            view.missing.append("payout")

        view.asset, _ = await self._text("asset")
        if not view.asset:
            view.missing.append("asset")

        price_text, _ = await self._text("current_price")
        view.current_price = price_text or await self._price_from_title()

        view.expiry_label, _ = await self._text("expiry")

        res = await self.tools.browser_console_exec("new Date().toISOString()")
        view.server_time = str(res.get("result") or "")

        if screenshot:
            obs = await self.tools.snapshot(screenshot=True,
                                            note="chart read for trade reasoning")
            view.screenshot = obs.screenshot_b64

        if view.mode == "real":
            view.warnings.append("this is a REAL-money account")
        if view.payout_pct and view.payout_pct < 0.7:
            view.warnings.append(f"payout {view.payout_pct * 100:.0f}% is poor — "
                                 f"break-even hit rate is high")
        view.ok = not view.missing
        return view

    async def _price_from_title(self) -> Optional[str]:
        """Read the live price out of the tab title.

        Olymp Trade draws its chart on a `<canvas>`, so the current price exists in no
        DOM node and cannot be bound to a selector like the other controls. The title
        is the one text-addressable copy the page keeps up to date:
        `▲ 6105.1512 Asia Composite Index | Trading platform ...`
        """
        try:
            title = await self.tools.s.page.title()
        except Exception:
            return None
        m = re.search(r"([▲▼]?)\s*(\d[\d,]*\.\d+)", title)
        if not m:
            return None
        arrow = {"▲": " (last tick up)", "▼": " (last tick down)"}.get(m.group(1), "")
        return m.group(2) + arrow

    async def probe(self) -> list[dict]:
        """Dump candidate numeric readouts. Used to calibrate an unfamiliar DOM."""
        res = await self.tools.browser_console_exec(_PROBE_JS)
        out = res.get("result")
        return out if isinstance(out, list) else []

    # ------------------------------------------------------------------- writing
    async def set_amount(self, stake: float) -> tuple[bool, str]:
        idx, source = await self._find("amount_input")
        if idx is None:
            return False, f"could not resolve the amount field ({source})"
        obs = await self.tools.browser_input(text=f"{stake:g}", press_enter=False,
                                             index=idx)
        if "BLOCKED" in (obs.note or ""):
            return False, obs.note
        # Verify rather than trust: a rejected or reformatted value must not pass.
        try:
            shown = await self.tools.s.page.evaluate(
                """(id) => { const e = document.querySelector(`[data-sm-id="${id}"]`);
                             return e ? (e.value || "") : ""; }""", idx)
        except Exception as exc:
            return False, f"could not read the amount field back: {exc}"
        got = parse_number(str(shown or ""))
        if got is None or abs(got - stake) > max(0.01, stake * 0.01):
            return False, (f"amount field shows {shown!r} after typing "
                           f"{stake:g} — refusing to trade on an unverified stake")
        return True, f"amount set to {got:g}"

    async def place_trade(self, direction: str, *, verify_balance: bool = True
                          ) -> tuple[bool, str, Optional[float]]:
        """Click Up or Down. Returns (ok, detail, balance_after).

        The caller is responsible for risk approval and journalling; this method
        only performs the mechanical click and reports what the balance did.
        """
        control = "up_button" if direction == "up" else "down_button"
        before = None
        if verify_balance:
            text, _ = await self._text("balance")
            before = parse_number(text)

        idx, source = await self._find(control)
        if idx is None:
            return False, f"could not resolve the {direction} button ({source})", None

        el, _ = await self.tools._element(idx)
        # Stamp the click itself. The journal row is written after the balance poll,
        # which can run for 8 seconds, and anchoring a tick-by-tick replay on that
        # later moment would shift the reconstructed entry by most of a short trade's
        # life. This is the only instant that corresponds to the fill.
        self.last_click_t = time.time()
        obs = await self.tools.browser_click(index=idx)
        note = obs.note or ""
        if "BLOCKED" in note:
            return False, note, before
        if obs.error:
            return False, f"click failed: {obs.error}", before

        after = None
        if verify_balance:
            # Poll rather than sleep-once. The debit arrives over the platform's
            # WebSocket, so its latency is network-bound and variable; a single read
            # after a fixed delay reports "did not open" for a trade that opened
            # milliseconds later, which is the worst possible error — a live position
            # nobody is tracking. Waiting longer costs nothing; guessing costs a trade.
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                await asyncio.sleep(0.4)
                text, _ = await self._text("balance")
                after = parse_number(text)
                if before is None or (after is not None and abs(after - before) > 1e-9):
                    break
            if before is not None and after is not None and abs(after - before) < 1e-9:
                return False, (f"clicked {direction} on {el.text if el else control!r} but "
                               f"the balance did not move from {before} in 8s — assume the "
                               f"trade did NOT open, then CHECK THE SCREEN before retrying: "
                               f"a silent open would leave an untracked position"), after
        return True, (f"clicked {direction} ({el.text if el else control}) "
                      f"balance {before} -> {after}"), after

    async def read_balance(self) -> Optional[float]:
        text, _ = await self._text("balance")
        return parse_number(text)

    # --------------------------------------------------------------- calibration
    async def calibrate(self, confirm: Any, *, controls: list[str] | None = None) -> dict:
        """Resolve every control once, with a human confirming each match.

        Confirmation is what makes the cache trustworthy: after this, reads and
        trades resolve from SQLite at zero model cost, and a wrong match has been
        rejected by a person rather than assumed correct by a model.
        """
        results: dict[str, dict] = {}
        for name in (controls or list(CONTROLS)):
            desc = CONTROLS.get(name, name)
            await self.tools.snapshot()
            idx, source = await self._find(name)
            if idx is None:
                results[name] = {"ok": False, "why": f"unresolved ({source})"}
                continue
            el, _ = await self.tools._element(idx)
            label = f"{el.tag}<{el.text[:60]}>" if el else f"index {idx}"
            try:
                await self.tools.browser_console_exec(
                    f'(() => {{ const e = document.querySelector(\'[data-sm-id="{idx}"]\'); '
                    f'if (e) {{ e.style.outline = "3px solid magenta"; '
                    f'e.scrollIntoView({{block:"center"}}); }} }})()')
            except Exception:
                pass
            ok = await confirm(name, desc, label)
            if ok:
                results[name] = {"ok": True, "index": idx, "matched": label,
                                 "source": source}
            else:
                # A rejected match must not stay cached, or it will be reused.
                self.tools.resolver.forget(self.tools.s.page.url, desc)
                results[name] = {"ok": False, "why": f"rejected by human ({label})"}
            try:
                await self.tools.browser_console_exec(
                    f'(() => {{ const e = document.querySelector(\'[data-sm-id="{idx}"]\'); '
                    f'if (e) e.style.outline = ""; }})()')
            except Exception:
                pass
        return results


async def settle_open_trades(adapter: OlympAdapter, journal: Any, mode: str,
                             *, grace_s: int = 8) -> list[dict]:
    """Close out expired trades using the balance delta as ground truth.

    A platform's win/loss banner is a rendered artefact that can be misread; the
    balance is the fact. Anything ambiguous is recorded 'unknown' rather than
    guessed, because a wrong result in the journal corrupts the live-trading gate.
    """
    settled = []
    balance = await adapter.read_balance()
    now = time.time()
    for t in journal.open_trades(mode):
        due = (t["opened"] or 0) + (t["expiry_s"] or 0) + grace_s
        if now < due:
            continue
        if balance is None or t["balance_before"] is None:
            settled.append(journal.settle(t["id"], "unknown",
                                          notes="balance unreadable at settlement"))
            continue
        # Stake was already debited at open, so the comparison point is
        # balance_before - stake; anything above it is a return. Test for the *tie*
        # before the win: a refund returns exactly the stake, and a naive
        # "delta > half the stake means win" test would score every refund as a win
        # and quietly inflate the record that unlocks real money.
        floor = t["balance_before"] - t["stake"]
        delta = balance - floor
        stake = t["stake"]
        won_back = stake * (1.0 + (t["payout_pct"] or 0.0))
        tol = max(0.01, stake * 0.05)
        if abs(delta - stake) < max(0.01, stake * 0.02):
            result = "tie"                     # stake refunded, price unchanged
        elif abs(delta - won_back) < tol:
            result = "win"                     # stake + the advertised payout
        elif delta < stake * 0.1:
            result = "loss"                    # nothing came back
        else:
            result = "unknown"                 # partial or unexplained movement
        settled.append(journal.settle(t["id"], result, balance_after=balance,
                                      notes=f"balance delta {delta:+.2f} vs stake "
                                            f"{stake:.2f}, expected {won_back:.2f} "
                                            f"on a win"))
    return settled
