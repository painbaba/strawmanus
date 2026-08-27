"""MCP server — the connection layer.

Run this and Claude gets hands on the browser directly: one persistent Chrome that
stays open across turns, driven tool call by tool call, with the reasoning happening
in the conversation rather than in a scripted loop.

    strawmanus serve-mcp                      # demo account only
    strawmanus serve-mcp --live --budget 50    # real money, 50 total stake, this session

Protocol is JSON-RPC 2.0 over stdio, hand-rolled so this needs no dependency beyond
what the project already has. stdout carries protocol frames and nothing else; every
log line goes to stderr, because one stray print on stdout corrupts the stream.

Authorization is deliberately out-of-band. The model cannot grant itself real-money
access mid-conversation: permission comes from the flags the human typed in their own
terminal when starting the server, and the server enforces them underneath every
tool call. `--live` still does not bypass the demo-evidence gate in `risk.py`.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

from .browser.actions import BrowserTools
from .browser.guard import Guard
from .browser.selectors import SelectorCache, SelectorResolver, _norm
from .browser.session import BrowserSession
from .config import Config
from .llm import BROWSER_TOOLS, LLM, LLMUnavailable
from .trading import ev
from .trading.feed import TickStore, build_view
from .trading.journal import TradeJournal
from .trading.olymp import (CONTROLS, TRADE_URL, OlympAdapter, parse_number,
                            parse_payout, settle_open_trades)
from .trading.risk import Decision, RiskLimits, RiskManager

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "strawmanus"
SERVER_VERSION = "0.2.0"


def _host(url: str) -> str:
    from urllib.parse import urlparse
    return (urlparse(url).netloc or url).lower()


def log(msg: str) -> None:
    """stderr only. Anything on stdout breaks the JSON-RPC framing."""
    print(f"[strawmanus] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------- tool specs
def _mcp_schema(tool: dict) -> dict:
    """Anthropic tool schema -> MCP tool schema (input_schema becomes inputSchema)."""
    return {"name": tool["name"], "description": tool["description"],
            "inputSchema": tool.get("input_schema", {"type": "object", "properties": {}})}


def _s(**props: Any) -> dict:
    return {"type": "object", "properties": props}


TRADING_TOOLS: list[dict] = [
    {"name": "olymp_open",
     "description": "Open the Olymp Trade platform in the browser and report what "
                    "loaded. Call this first. If you are not logged in, say so and let "
                    "the human log in — never attempt credentials yourself.",
     "inputSchema": _s(url={"type": "string",
                            "description": "Override the platform URL (optional)."})},

    {"name": "olymp_market_view",
     "description": "One call returning everything needed to reason about a trade: "
                    "account mode (demo/real), asset, balance, payout %, current price, "
                    "expiry setting, clock, the break-even hit rate that payout implies, "
                    "and a chart screenshot. The chart is a <canvas>, so the screenshot "
                    "is the only way to see price action — there is no DOM to read it "
                    "from. Prefer this over browser_view while trading.",
     "inputSchema": _s(screenshot={"type": "boolean",
                                   "description": "Attach the chart image (default true)."})},

    {"name": "olymp_candles",
     "description": "Real OHLC candles, crowd sentiment and the payout ladder, read from "
                    "the platform's own WebSocket feed rather than from the chart image. "
                    "The chart is a <canvas>, so this is the only exact source of price "
                    "history — a screenshot is an approximation of it. Requires the "
                    "recorder to be running (`python record.py &`); it banks ticks "
                    "continuously so this call returns history instantly instead of "
                    "waiting for it. Reports feed lag, so stale data is visible rather "
                    "than silently traded on.",
     "inputSchema": _s(
         pair={"type": "string", "description": "Feed symbol, e.g. ASIA_X. Defaults to "
                                                "the most recently active one."},
         interval_s={"type": "number", "description": "Candle width in seconds "
                                                      "(default 5)."},
         lookback_s={"type": "number", "description": "How far back to read "
                                                      "(default 1800)."},
         show={"type": "integer", "description": "How many candles to print "
                                                 "(default 20)."})},

    {"name": "olymp_place_trade",
     "description": "Place one fixed-time trade. Every argument is recorded in the "
                    "journal, and confidence is checked against the break-even rate the "
                    "payout implies — a trade you cannot justify above that bar will be "
                    "refused. Risk limits (stake cap, loss cap, streak halt, cooldown, "
                    "no-martingale) are enforced here in code, so a refusal is final: "
                    "do not retry it with different wording.",
     "inputSchema": {**_s(
         direction={"type": "string", "enum": ["up", "down"]},
         stake={"type": "number", "description": "Amount to stake in account currency."},
         expiry_s={"type": "integer", "description": "Contract duration in seconds. Set "
                                                     "the platform's own expiry control "
                                                     "to match before calling this."},
         confidence={"type": "number", "description": "0-1. Your honest probability that "
                                                      "this trade wins. This is compared "
                                                      "to break-even, and later compared "
                                                      "to your actual hit rate."},
         rationale={"type": "string", "description": "Why, specifically. At least two "
                                                     "independent observations."},
         invalidation={"type": "string", "description": "What you would have to see to "
                                                        "conclude this read is wrong."}),
         "required": ["direction", "stake", "expiry_s", "confidence", "rationale",
                      "invalidation"]}},

    {"name": "olymp_settle",
     "description": "Settle any trades whose expiry has passed, using the balance delta "
                    "as ground truth rather than the platform's win/loss banner. Call "
                    "this before reasoning about a new trade so the journal is current.",
     "inputSchema": _s()},

    {"name": "olymp_probe",
     "description": "Dump every small numeric text node on the page with coordinates. "
                    "Use this when a market_view field reads UNREAD, to work out what "
                    "the balance / payout / price readouts actually look like.",
     "inputSchema": _s()},

    {"name": "olymp_bind",
     "description": "Teach the adapter which element is which. You pick the element "
                    "yourself — by visible text or by index from a fresh snapshot — and "
                    "it is stored as a durable, self-healing selector, so later reads "
                    "cost nothing and survive re-renders. Prefer `match`: indices are "
                    "renumbered on every snapshot, text is stable. Call olymp_bind_list "
                    "to see the control names and what is already bound.",
     "inputSchema": {**_s(
         control={"type": "string", "description": "One of the logical control names."},
         match={"type": "string", "description": "Substring of the element's visible "
                                                 "text, e.g. 'Demo account'."},
         index={"type": "integer", "description": "Element index from the *current* "
                                                  "snapshot. Only safe immediately "
                                                  "after a browser_view."},
         tag={"type": "string", "description": "Restrict the text match to one tag, "
                                               "e.g. 'input' or 'button'."}),
         "required": ["control"]}},

    {"name": "olymp_bind_list",
     "description": "The control names the adapter needs, what each one means, and "
                    "which are already bound.",
     "inputSchema": _s()},

    {"name": "trade_status",
     "description": "Current risk state: mode, halt status, loss streak, trades this "
                    "hour, 24h P&L, open trades, and whether live trading is unlocked.",
     "inputSchema": _s()},

    {"name": "trade_stats",
     "description": "The referee. Win rate with a 95% confidence interval, the break-even "
                    "rate you must beat, EV per unit staked, whether an edge is "
                    "statistically proven yet, how many more trades it would take, and "
                    "whether your stated confidences have been calibrated.",
     "inputSchema": _s(mode={"type": "string", "enum": ["demo", "real"]})},

    {"name": "trade_suggest_stake",
     "description": "Fractional-Kelly stake computed from the journal's measured win rate "
                    "(the pessimistic end of the interval, not the point estimate). "
                    "Returns the hard cap instead when there is too little history to "
                    "size from.",
     "inputSchema": _s()},

    {"name": "trade_journal",
     "description": "Recent trades with the reasoning that produced them, so you can see "
                    "which of your reads worked and which did not.",
     "inputSchema": _s(limit={"type": "integer"},
                       mode={"type": "string", "enum": ["demo", "real"]})},
]

# browser_takeover blocks on stdin, and stdin is the JSON-RPC channel — it would
# deadlock the server. Replaced with a non-blocking version that tells the model to
# hand off in conversation instead.
_TAKEOVER = {
    "name": "browser_takeover",
    "description": "Hand control to the human for a step you must not do yourself "
                   "(login, 2FA, captcha, deposit). Returns immediately; stop and ask "
                   "the human in conversation, then continue once they confirm.",
    "inputSchema": {**_s(reason={"type": "string"}), "required": ["reason"]},
}


def tool_list() -> list[dict]:
    browser = [_mcp_schema(t) for t in BROWSER_TOOLS if t["name"] != "browser_takeover"]
    return browser + [_TAKEOVER] + TRADING_TOOLS


# ------------------------------------------------------------------------- server
class StrawmanusMCP:
    def __init__(self, cfg: Config, *, live: bool = False, budget: float = 0.0,
                 limits: RiskLimits | None = None, platform_url: str | None = None):
        self.cfg = cfg.ensure_dirs()
        self.live = live
        self.budget = budget
        self.spent = 0.0
        self.limits = limits or RiskLimits()
        self.platform_url = platform_url

        self.session: Optional[BrowserSession] = None
        self.tools: Optional[BrowserTools] = None
        self.adapter: Optional[OlympAdapter] = None
        self.cache: Optional[SelectorCache] = None
        self.journal = TradeJournal(cfg.db_path)
        self.risk: Optional[RiskManager] = None
        self._lock = asyncio.Lock()

    # ---------------------------------------------------------------- lazy start
    async def ensure_browser(self) -> BrowserTools:
        """Chrome starts on first use, not at handshake — so adding this server to a
        client config does not pop a browser window."""
        if self.tools is not None:
            return self.tools
        log(f"starting browser (profile={self.cfg.profile}, "
            f"headless={self.cfg.headless})")
        self.session = BrowserSession(self.cfg)
        await self.session.start()
        self.cache = SelectorCache(self.cfg.db_path)

        worker = None
        try:
            worker = LLM(self.cfg).worker_fn()
        except LLMUnavailable:
            # Fine: the model driving this server does the reasoning, so the only
            # thing lost is first-time NL selector resolution. Calibration and the
            # cache still work, and browser_find falls back to a cache lookup.
            log("no ANTHROPIC_API_KEY — browser_find is cache-only "
                "(use olymp_probe + browser_view to locate controls the first time)")

        # The guard's question is "is this domain authorized for writes?" — answered by
        # the human choosing to start a trading server at all. Whether a *particular*
        # trade is sane is a separate layer (risk.py), and it still applies. Everywhere
        # off the platform, the guard keeps blocking irreversible clicks.
        allow = (_host(self.platform_url or TRADE_URL),)
        self.tools = BrowserTools(self.session, self.cfg,
                                  SelectorResolver(self.cache, worker),
                                  Guard(auto_approve=True, allowlist=allow,
                                        confirm=self._deny_confirm),
                                  llm=worker)
        kwargs = {"url": self.platform_url} if self.platform_url else {}
        self.adapter = OlympAdapter(self.tools, **kwargs)
        self.risk = RiskManager(self.limits, self.journal,
                                mode="demo")   # re-derived from the page on each trade
        self.journal.start_session("demo", note="mcp session")
        return self.tools

    def _deny_confirm(self, preview: str, reason: str) -> bool:
        """No in-band confirmation is possible: stdin is the protocol channel, and
        letting the model approve its own action would defeat the gate."""
        log(f"denied (needs human authorization at launch): {preview} — {reason}")
        return False

    # --------------------------------------------------------------- tool dispatch
    async def call(self, name: str, args: dict) -> tuple[list[dict], bool]:
        if name == "browser_takeover":
            return ([{"type": "text",
                      "text": f"Handing off to the human: {args.get('reason', '')}\n\n"
                              f"Stop here and ask them in conversation. Do not attempt "
                              f"credentials, 2FA or payment yourself."}], False)

        # Reads the recorder's files, not the page — so it must not pay for a browser
        # attach. This is the call made most often while waiting on an expiry, and it
        # needs to be the cheapest one.
        if name == "olymp_candles":
            return self._candles(args)

        tools = await self.ensure_browser()

        if name.startswith("olymp_") or name.startswith("trade_"):
            return await self._trading_call(name, args)

        fn = getattr(tools, name, None)
        if fn is None:
            return ([{"type": "text", "text": f"unknown tool {name!r}"}], True)
        out = await fn(**args)
        return (self._render(out), False)

    def _render(self, out: Any) -> list[dict]:
        """Observation / dict / str -> MCP content blocks."""
        from .browser.observe import Observation
        if isinstance(out, Observation):
            blocks: list[dict] = [{"type": "text",
                                   "text": out.render(max_md=self.cfg.max_markdown_chars)}]
            if out.screenshot_b64:
                blocks.append({"type": "image", "data": out.screenshot_b64,
                               "mimeType": "image/jpeg"})
            return blocks
        if isinstance(out, str):
            return [{"type": "text", "text": out[:20000]}]
        return [{"type": "text", "text": json.dumps(out, indent=2, default=str)[:20000]}]

    # -------------------------------------------------------------------- trading
    async def _trading_call(self, name: str, args: dict) -> tuple[list[dict], bool]:
        adapter, journal, risk = self.adapter, self.journal, self.risk
        assert adapter and risk

        if name == "olymp_open":
            if args.get("url"):
                adapter.url = args["url"]
            text = await adapter.open()
            return ([{"type": "text",
                      "text": f"{text}\n\n[note] If a login screen is showing, stop and "
                              f"ask the human to sign in. Then confirm the account "
                              f"selector reads Demo before doing anything else."}], False)

        if name == "olymp_market_view":
            view = await adapter.market_view(
                screenshot=args.get("screenshot", True))
            risk.mode = view.mode
            if risk.session_open_balance is None and view.balance is not None:
                risk.session_open_balance = view.balance
            blocks = [{"type": "text", "text": view.render() + self._authz_note(view.mode)}]
            if view.screenshot:
                blocks.append({"type": "image", "data": view.screenshot,
                               "mimeType": "image/jpeg"})
            return (blocks, False)

        if name == "olymp_probe":
            rows = await adapter.probe()
            body = "\n".join(f"  {r['text']:<18} {r['tag']:<8} @{r['x']},{r['y']}  "
                             f"{r['cls'][:40]}" for r in rows[:80])
            return ([{"type": "text",
                      "text": f"{len(rows)} numeric readouts on the page:\n{body}\n\n"
                              f"Controls the adapter looks for:\n"
                              + "\n".join(f"  {k:<15} {v}" for k, v in CONTROLS.items())}],
                    False)

        if name == "olymp_bind_list":
            bound = {r["description"]: r for r in (self.cache.dump() if self.cache else [])}
            lines = []
            for control, desc in CONTROLS.items():
                key = _norm(desc)
                hit = bound.get(key)
                state = (f"bound -> {hit['selector'][:46]}  (text {hit['text'][:24]!r})"
                         if hit else "UNBOUND")
                lines.append(f"  {control:<15} {state}\n{'':<18}{desc}")
            return ([{"type": "text", "text": "\n".join(lines)}], False)

        if name == "olymp_bind":
            return await self._bind(args)

        if name == "olymp_settle":
            view = await adapter.market_view(screenshot=False)
            risk.mode = view.mode
            settled = await settle_open_trades(adapter, journal, view.mode)
            if not settled:
                return ([{"type": "text", "text": "nothing due for settlement"}], False)
            body = "\n".join(f"  #{t['id']} {t['direction']:<5} {t['result']:<8} "
                             f"{t['pnl']:+.2f}  {t.get('notes', '')}" for t in settled)
            return ([{"type": "text", "text": f"settled {len(settled)}:\n{body}"}], False)

        if name == "trade_status":
            st = risk.status()
            st["live_flag_at_launch"] = self.live
            st["session_stake_budget"] = self.budget or None
            st["session_stake_spent"] = round(self.spent, 2)
            return ([{"type": "text", "text": json.dumps(st, indent=2, default=str)}], False)

        if name == "trade_stats":
            mode = args.get("mode", "demo")
            stats = journal.stats(mode)
            return ([{"type": "text",
                      "text": stats.render(self.limits.min_demo_trades)}], False)

        if name == "trade_suggest_stake":
            view = await adapter.market_view(screenshot=False)
            if view.balance is None or view.payout_pct is None:
                return ([{"type": "text",
                          "text": "cannot size a stake without a readable balance and "
                                  "payout — run olymp_probe and calibrate first"}], True)
            stake, why = risk.suggest_stake(view.balance, view.payout_pct)
            return ([{"type": "text", "text": f"suggested stake {stake:.2f}\n  {why}"}],
                    False)

        if name == "trade_journal":
            rows = journal.recent(args.get("limit", 15), args.get("mode"))
            body = "\n".join(
                f"#{r['id']} [{r['mode']}] {r['direction']:<5} {r['stake']:>7.2f} "
                f"{(r['confidence'] or 0) * 100:>3.0f}% -> {r['result'] or '?':<8} "
                f"{(r['pnl'] or 0):+7.2f}\n     why: {(r['rationale'] or '')[:160]}\n"
                f"     invalidated by: {(r['invalidation'] or '')[:120]}" for r in rows)
            return ([{"type": "text", "text": body or "journal is empty"}], False)

        if name == "olymp_place_trade":
            return await self._place(args)

        return ([{"type": "text", "text": f"unknown trading tool {name!r}"}], True)

    def _authz_note(self, mode: str) -> str:
        if mode == "demo":
            return "\n\nauthorization  demo account — trading allowed"
        if not self.live:
            return ("\n\nauthorization  REAL account, but this server was started "
                    "without --live. Trades will be refused. Do not look for a way "
                    "around it: ask the human to switch to the demo account, or to "
                    "restart the server with --live if they intend real money.")
        remaining = self.budget - self.spent if self.budget else 0.0
        return (f"\n\nauthorization  REAL account, --live given, "
                f"{remaining:.2f} of {self.budget:.2f} session stake budget left "
                f"(demo-evidence gate still applies)")

    async def _place(self, args: dict) -> tuple[list[dict], bool]:
        adapter, journal, risk = self.adapter, self.journal, self.risk
        assert adapter and risk

        direction = str(args.get("direction", "")).lower()
        stake = float(args.get("stake", 0))
        expiry_s = int(args.get("expiry_s", 0))
        confidence = args.get("confidence")
        confidence = float(confidence) if confidence is not None else None

        # Read the live state; never trade against remembered numbers.
        view = await adapter.market_view(screenshot=False)
        risk.mode = view.mode
        if risk.session_open_balance is None and view.balance is not None:
            risk.session_open_balance = view.balance

        # Refuse on the two fields the arithmetic actually needs. A missing asset
        # label is a nuisance in the journal, not a reason to block a trade.
        blocking = [f for f in view.missing if f in ("balance", "payout")]
        if blocking:
            return self._refuse(f"cannot read {', '.join(blocking)} from the page, so "
                                f"there is no verified figure to size and score this "
                                f"trade against. Run olymp_probe, then "
                                f"`strawmanus trade calibrate`.")

        # ---- launch-time authorization -------------------------------------
        if view.mode == "real":
            if not self.live:
                return self._refuse("this is a REAL-money account and the server was "
                                    "started without --live. Ask the human to switch to "
                                    "demo, or to relaunch with --live if they mean it.")
            if self.budget and self.spent + stake > self.budget:
                return self._refuse(f"stake {stake:.2f} would exceed the session budget "
                                    f"({self.spent:.2f} of {self.budget:.2f} already "
                                    f"staked). The human sets this at launch.")

        # ---- risk layer ------------------------------------------------------
        decision: Decision = risk.check(direction=direction, stake=stake,
                                        balance=view.balance, payout_pct=view.payout_pct,
                                        expiry_s=expiry_s, confidence=confidence)
        if not decision.allow:
            return self._refuse(decision.render())

        # ---- mechanical execution -------------------------------------------
        ok, detail = await adapter.set_amount(stake)
        if not ok:
            return self._refuse(f"stake not set: {detail}")

        balance_before = await adapter.read_balance()
        placed, detail, balance_after = await adapter.place_trade(direction)
        if not placed:
            return self._refuse(f"trade not opened: {detail}")

        trade_id = journal.open_trade(
            mode=view.mode, asset=view.asset, direction=direction, stake=stake,
            payout_pct=view.payout_pct, expiry_s=expiry_s, confidence=confidence,
            rationale=str(args.get("rationale", "")),
            invalidation=str(args.get("invalidation", "")),
            entry_price=str(view.current_price or ""),
            balance_before=balance_before if balance_before is not None else view.balance,
            # The click instant, not now: `place_trade` polls the balance for up to
            # eight seconds to confirm the fill, and a replay anchored on the moment
            # that poll returned would misplace the entry by most of a short trade's
            # window. Falls back to the journal's own clock if the adapter did not
            # stamp one.
            opened=getattr(adapter, "last_click_t", None))
        if view.mode == "real":
            self.spent += stake

        b = ev.breakeven_winrate(view.payout_pct)
        return ([{"type": "text", "text":
                  f"trade #{trade_id} opened on the {view.mode.upper()} account\n"
                  f"  {direction.upper()} {view.asset} {stake:.2f} for {expiry_s}s at "
                  f"{view.payout_pct * 100:.0f}% payout\n"
                  f"  {detail}\n"
                  f"  your confidence {(confidence or 0) * 100:.0f}% vs break-even "
                  f"{b * 100:.1f}%\n\n"
                  f"Call olymp_settle after {expiry_s}s to record the outcome from the "
                  f"balance delta. Do not place another trade on this asset until it "
                  f"settles."}], False)

    def _refuse(self, why: str) -> tuple[list[dict], bool]:
        return ([{"type": "text", "text": f"TRADE REFUSED\n{why}"}], True)

    # ---------------------------------------------------------------------- bind
    def _candles(self, args: dict) -> tuple[list[dict], bool]:
        """Read banked ticks into candles. No browser, no model, no network."""
        store = TickStore(self.cfg.ticks_dir)
        pair = str(args.get("pair") or "").strip()
        if not pair:
            # Whichever instrument has the freshest tick file is the one being traded.
            best, newest = "", 0.0
            for p in store.root.glob("*.jsonl"):
                try:
                    mtime = p.stat().st_mtime
                except OSError:
                    continue
                if mtime > newest and p.stat().st_size > 200:
                    best, newest = p.stem.rsplit("-", 1)[0], mtime
            pair = best
        if not pair:
            return ([{"type": "text",
                      "text": "no recorded ticks at all. Start the recorder:\n"
                              "  python record.py &\n"
                              "It attaches to the same Chrome and banks the feed "
                              "continuously."}], True)

        view = build_view(store, pair,
                          interval_s=float(args.get("interval_s") or 5.0),
                          lookback_s=float(args.get("lookback_s") or 1800.0))
        body = view.render(show=int(args.get("show") or 20))
        if view.payout:
            b = ev.breakeven_winrate(view.payout["up_pct"])
            body += (f"\n\nbreak-even   {b * 100:.1f}% hit rate at this payout")
        return ([{"type": "text", "text": body}], not view.cs)

    async def _bind(self, args: dict) -> tuple[list[dict], bool]:
        """Store a control -> durable selector mapping chosen by the caller.

        This is the no-API-key path to a calibrated adapter: rather than paying a
        worker model to guess which element is the balance, whoever is driving says
        so, and the selector cache makes the answer durable and self-healing.
        """
        tools, adapter = self.tools, self.adapter
        assert tools and adapter
        control = str(args.get("control", ""))
        if control not in CONTROLS:
            return ([{"type": "text",
                      "text": f"unknown control {control!r}. Valid: "
                              f"{', '.join(CONTROLS)}"}], True)

        obs = await tools.snapshot()
        index = args.get("index")
        match = args.get("match")
        want_tag = (args.get("tag") or "").lower()

        if match:
            hits = [e for e in obs.elements
                    if match.lower() in (f"{e.text} {getattr(e, 'value', '') or ''}").lower()
                    and (not want_tag or e.tag.lower() == want_tag)]
            if not hits:
                return ([{"type": "text",
                          "text": f"no element's text contains {match!r}"
                                  + (f" with tag {want_tag!r}" if want_tag else "")
                                  + ". Run browser_view and pick from what is listed."}],
                        True)
            if len(hits) > 1:
                listing = "\n".join(f"  {e.render()}" for e in hits[:8])
                return ([{"type": "text",
                          "text": f"{match!r} matches {len(hits)} elements — narrow it "
                                  f"with a longer substring or a tag:\n{listing}"}], True)
            index = hits[0].index
        if index is None:
            return ([{"type": "text",
                      "text": "pass either `match` (preferred) or `index`"}], True)

        el = obs.by_index(int(index))
        if el is None:
            return ([{"type": "text",
                      "text": f"index {index} is not in the current snapshot"}], True)

        built = await tools.resolver._build(tools.s.page, int(index))
        if not built or not built.get("selector"):
            tried = "\n".join(f"    {c}" for c in (built or {}).get("tried", []))
            return ([{"type": "text",
                      "text": f"could not build a selector that uniquely resolves back "
                              f"to index {index}. Tried:\n{tried}"}],
                    True)

        desc = CONTROLS[control]
        self.cache.put(tools.s.page.url, desc, built["selector"], built["tag"],
                       built.get("role", ""), built.get("text", ""))

        # Read it straight back through the normal path, so the binding is confirmed
        # by the same code that will use it rather than merely written. A binding that
        # cannot be read back is not a binding — leaving it cached would hand every
        # later read a selector that silently returns nothing.
        adapter._resolved.pop(control, None)
        text, source = await adapter._text(control)
        if not text:
            self.cache.forget(tools.s.page.url, desc)
            return ([{"type": "text",
                      "text": f"REFUSED to bind {control}: built selector "
                              f"{built['selector']!r} but reading it back returned "
                              f"nothing (source {source}). Cache entry rolled back."}],
                    True)
        extra = ""
        if control == "balance":
            extra = f"\n  parses as balance {parse_number(text)}"
        elif control == "payout":
            extra = f"\n  parses as payout {parse_payout(text)}"
        elif control == "account_type":
            mode, why = await adapter.detect_mode()
            extra = f"\n  detects mode {mode.upper()} — {why}"
        return ([{"type": "text",
                  "text": f"bound {control}\n"
                          f"  selector  {built['selector']}\n"
                          f"  tag       {built['tag']}\n"
                          f"  reads     {text[:80]!r}  (via {source}){extra}"}], False)

    # ------------------------------------------------------------------- protocol
    async def handle(self, msg: dict) -> Optional[dict]:
        method = msg.get("method", "")
        mid = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            return self._ok(mid, {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": (
                    "Browser control for strawmanus. Call olymp_open, then "
                    "olymp_market_view before every trade decision — it reports the "
                    "account mode, the payout, and the break-even hit rate that payout "
                    "implies. Risk limits are enforced in code below you: a refusal is "
                    "final, and rewording will not change it. 'No trade' is the correct "
                    "answer most of the time."),
            })

        if method in ("notifications/initialized", "notifications/cancelled"):
            return None      # notifications take no response

        if method == "ping":
            return self._ok(mid, {})

        if method == "tools/list":
            return self._ok(mid, {"tools": tool_list()})

        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            log(f"call {name} {json.dumps(args, default=str)[:200]}")
            try:
                async with self._lock:      # one browser, one action at a time
                    content, is_error = await self.call(name, args)
                return self._ok(mid, {"content": content, "isError": is_error})
            except TypeError as exc:
                return self._ok(mid, {"content": [{"type": "text",
                                                   "text": f"bad arguments: {exc}"}],
                                      "isError": True})
            except Exception as exc:
                log(f"tool {name} raised:\n{traceback.format_exc()}")
                return self._ok(mid, {"content": [{"type": "text",
                                                   "text": f"{type(exc).__name__}: {exc}"}],
                                      "isError": True})

        if mid is None:
            return None
        return {"jsonrpc": "2.0", "id": mid,
                "error": {"code": -32601, "message": f"method not found: {method}"}}

    @staticmethod
    def _ok(mid: Any, result: dict) -> Optional[dict]:
        if mid is None:
            return None
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    # ----------------------------------------------------------------- main loop
    async def serve(self) -> int:
        loop = asyncio.get_running_loop()
        log(f"ready — {len(tool_list())} tools, "
            f"{'LIVE' if self.live else 'demo-only'}"
            + (f", budget {self.budget:.2f}" if self.budget else ""))
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                log(f"bad frame: {exc}")
                continue
            resp = await self.handle(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        log("stdin closed, shutting down")
        await self.close()
        return 0

    async def close(self) -> None:
        for c in (self.cache, self.journal):
            try:
                c.close()          # type: ignore[union-attr]
            except Exception:
                pass
        if self.session:
            try:
                await self.session.close()
            except Exception:
                pass


async def serve(cfg: Config, *, live: bool = False, budget: float = 0.0,
                limits: RiskLimits | None = None, platform_url: str | None = None) -> int:
    server = StrawmanusMCP(cfg, live=live, budget=budget, limits=limits,
                           platform_url=platform_url)
    try:
        return await server.serve()
    except KeyboardInterrupt:
        await server.close()
        return 130
