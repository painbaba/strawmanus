"""Live market feed: tick capture, candle aggregation, and the numbers worth reading.

Olymp Trade draws its chart on a `<canvas>`, so price history exists in exactly two
places: pixels, and the WebSocket feed. Reading pixels is guesswork; the feed is exact.
Frames arrive as `[{"d":[...],"e":<event>}]`, and the events that matter are:

    e=1    quote    {"p":"ASIA_X","t":1787334769.964,"q":6105.0157}   ~2/sec
    e=283  volume   {"p":"ASIA_X","t":1787334769,"v":10}
    e=11   clock    {"pair":"ASIA_X","st":1787334770}
    e=73   crowd    {"pair":"ASIA_X","sentiment":59}                  % positioned up
    (big)  payouts  {"m":91,"mx":210,"s":[{"d":0.0,"uw":85,"dw":85,"p":0}]}
                    duration 91-210s, at-the-money, 85% either way

A recorder banks ticks to JSONL continuously so a decision never has to *wait* for
data it could already have had. Aggregation happens on read, which means the interval
is a question asked at decision time rather than one baked into capture.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Optional


# The platform sends the same logical event under two numbering schemes, and switches
# between them without warning when the socket reconnects: a quote is `e=1` on one
# namespace and `e=4001` on the other. Recognising only one of them is not a partial
# failure — it is total, silent data loss that looks exactly like a quiet market. This
# recorder lost twelve minutes of every hour to it before the offset was noticed, so
# the codes live in named sets and every branch below tests membership rather than
# equality. New offsets should be added here, not worked around at the call site.
E_TICK = frozenset({1, 4001})
E_VOLUME = frozenset({283, 4283})
E_CLOCK = frozenset({11, 4011})
E_SENTIMENT = frozenset({73, 4073})


# --------------------------------------------------------------------- parsing
def parse_frame(payload: str) -> list[dict]:
    """Decode one WebSocket frame into normalized events.

    Returns dicts of shape {"kind": ..., "pair": ..., ...}. Unknown event codes are
    dropped rather than guessed at — a misread quote is worse than a missing one.
    """
    try:
        obj = json.loads(payload)
    except Exception:
        return []
    if not isinstance(obj, list):
        obj = [obj]

    out: list[dict] = []
    for msg in obj:
        if not isinstance(msg, dict):
            continue
        code = msg.get("e")
        for item in msg.get("d") or []:
            if not isinstance(item, dict):
                continue
            pair = item.get("p") or item.get("pair") or ""
            if code in E_TICK and "q" in item and "t" in item:
                ev = {"kind": "tick", "pair": pair,
                      "t": float(item["t"]), "q": float(item["q"])}
                # Quotes on the 4xxx namespace carry the live InZone band with them:
                # the zone the price must stay inside, and for how long. Those are the
                # contract terms of a 110%-payout instrument, and they are only ever
                # published here — so they are kept on the tick rather than dropped,
                # which makes it possible to ask afterwards how often the zone held.
                band = item.get("b")
                if isinstance(band, dict) and "min" in band and "max" in band:
                    ev["zmin"] = float(band["min"])
                    ev["zmax"] = float(band["max"])
                    if "duration" in band:
                        ev["zdur"] = int(band["duration"])
                out.append(ev)
            elif code in E_VOLUME and "v" in item:
                out.append({"kind": "volume", "pair": pair,
                            "t": float(item.get("t") or 0), "v": float(item["v"])})
            elif code in E_CLOCK and "st" in item:
                out.append({"kind": "clock", "pair": pair, "t": float(item["st"])})
            elif code in E_SENTIMENT and "sentiment" in item:
                out.append({"kind": "sentiment", "pair": pair,
                            "up_pct": float(item["sentiment"])})
            elif isinstance(item.get("d"), list):
                for band in item["d"]:
                    if not isinstance(band, dict) or "m" not in band:
                        continue
                    atm = next((s for s in band.get("s") or []
                                if isinstance(s, dict) and s.get("p") == 0), None)
                    if atm:
                        out.append({"kind": "payout", "pair": pair,
                                    "min_s": int(band["m"]), "max_s": int(band["mx"]),
                                    "up_pct": float(atm.get("uw", 0)) / 100.0,
                                    "down_pct": float(atm.get("dw", 0)) / 100.0})
    return out


# ------------------------------------------------------------------- recording
class TickStore:
    """Append-only JSONL of ticks, one file per pair per day."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._fh: dict[str, object] = {}

    def _file(self, pair: str) -> Path:
        day = time.strftime("%Y%m%d", time.gmtime())
        return self.root / f"{pair or 'UNKNOWN'}-{day}.jsonl"

    def append(self, ev: dict) -> None:
        path = self._file(ev.get("pair", ""))
        fh = self._fh.get(str(path))
        if fh is None:
            fh = open(path, "a", encoding="utf-8")
            self._fh[str(path)] = fh
        fh.write(json.dumps(ev, separators=(",", ":")) + "\n")

    def flush(self) -> None:
        for fh in self._fh.values():
            try:
                fh.flush()
            except Exception:
                pass

    def close(self) -> None:
        self.flush()
        for fh in self._fh.values():
            try:
                fh.close()
            except Exception:
                pass
        self._fh.clear()

    # ------------------------------------------------------------------- read
    def read_ticks(self, pair: str, *, since: float = 0.0,
                   days: int = 2) -> list[tuple[float, float]]:
        """(t, price) pairs for one instrument, oldest first."""
        ticks: list[tuple[float, float]] = []
        now = time.time()
        stamps = {time.strftime("%Y%m%d", time.gmtime(now - i * 86400))
                  for i in range(max(1, days))}
        for path in sorted(self.root.glob(f"{pair}-*.jsonl")):
            if path.stem.rsplit("-", 1)[-1] not in stamps:
                continue
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    if ev.get("kind") == "tick" and ev.get("t", 0) >= since:
                        ticks.append((float(ev["t"]), float(ev["q"])))
        ticks.sort(key=lambda p: p[0])
        # Two recorder processes appended to the same file once, and the result was
        # 1236 byte-identical rows out of 6997 — a 21% over-count of ticks. Nothing
        # crashed; the density checks that are supposed to catch dead stretches just
        # silently passed on duplicated data instead. No timestamp has ever carried
        # two different prices, so collapsing on (t, q) is lossless, and doing it here
        # means every consumer is protected rather than each one remembering to.
        deduped: list[tuple[float, float]] = []
        for pair_tq in ticks:
            if not deduped or pair_tq != deduped[-1]:
                deduped.append(pair_tq)
        return deduped

    def last_event(self, pair: str, kind: str, *, days: int = 1) -> Optional[dict]:
        """Most recent non-tick event of a kind (sentiment, payout, clock)."""
        found = None
        now = time.time()
        stamps = {time.strftime("%Y%m%d", time.gmtime(now - i * 86400))
                  for i in range(max(1, days))}
        for path in sorted(self.root.glob(f"{pair}-*.jsonl")):
            if path.stem.rsplit("-", 1)[-1] not in stamps:
                continue
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if f'"{kind}"' not in line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    if ev.get("kind") == kind:
                        found = ev
        return found

    def pairs(self) -> list[str]:
        return sorted({p.stem.rsplit("-", 1)[0] for p in self.root.glob("*.jsonl")})


# ----------------------------------------------------------------- aggregation
@dataclass
class Candle:
    t: float          # bucket start, epoch seconds
    o: float
    h: float
    l: float
    c: float
    n: int = 0        # ticks in the bucket

    @property
    def body(self) -> float:
        return self.c - self.o

    @property
    def up(self) -> bool:
        return self.c >= self.o

    def render(self, digits: int = 4) -> str:
        arrow = "+" if self.up else "-"
        return (f"{time.strftime('%H:%M:%S', time.gmtime(self.t))} "
                f"O {self.o:.{digits}f} H {self.h:.{digits}f} "
                f"L {self.l:.{digits}f} C {self.c:.{digits}f} "
                f"{arrow}{abs(self.body):.{digits}f} n={self.n}")


def candles(ticks: Iterable[tuple[float, float]], interval_s: float) -> list[Candle]:
    """Bucket ticks into OHLC. Empty buckets are skipped, not forward-filled —
    a gap in the feed is information, and inventing a flat candle hides it."""
    out: list[Candle] = []
    cur: Optional[Candle] = None
    for t, q in ticks:
        bucket = math.floor(t / interval_s) * interval_s
        if cur is None or bucket != cur.t:
            if cur is not None:
                out.append(cur)
            cur = Candle(t=bucket, o=q, h=q, l=q, c=q, n=1)
        else:
            cur.h = max(cur.h, q)
            cur.l = min(cur.l, q)
            cur.c = q
            cur.n += 1
    if cur is not None:
        out.append(cur)
    return out


def ema(values: list[float], span: int) -> Optional[float]:
    if not values or span < 1:
        return None
    k = 2.0 / (span + 1.0)
    acc = values[0]
    for v in values[1:]:
        acc = v * k + acc * (1 - k)
    return acc


def true_range(cs: list[Candle]) -> Optional[float]:
    """Mean candle range — the scale a move has to beat to mean anything."""
    if not cs:
        return None
    return sum(c.h - c.l for c in cs) / len(cs)


def linreg_slope(values: list[float]) -> Optional[float]:
    """Least-squares slope per step. Sign is the trend, magnitude the strength."""
    n = len(values)
    if n < 2:
        return None
    xm = (n - 1) / 2.0
    ym = sum(values) / n
    num = sum((i - xm) * (v - ym) for i, v in enumerate(values))
    den = sum((i - xm) ** 2 for i in range(n))
    return num / den if den else None


@dataclass
class FeedView:
    """Everything the feed can say about one instrument right now."""
    pair: str
    interval_s: float
    cs: list[Candle] = field(default_factory=list)
    last: Optional[float] = None
    sentiment_up: Optional[float] = None
    payout: Optional[dict] = None
    tick_count: int = 0
    span_s: float = 0.0
    lag_s: Optional[float] = None
    warnings: list[str] = field(default_factory=list)

    def render(self, show: int = 20, digits: int = 4) -> str:
        lines = [
            f"pair         {self.pair}",
            f"last         {self.last:.{digits}f}" if self.last is not None else "last         ?",
            f"ticks        {self.tick_count} over {self.span_s / 60:.1f} min"
            + (f", feed lag {self.lag_s:.1f}s" if self.lag_s is not None else ""),
        ]
        if self.sentiment_up is not None:
            lines.append(f"crowd        {self.sentiment_up:.0f}% positioned UP "
                         f"({100 - self.sentiment_up:.0f}% down)")
        if self.payout:
            lines.append(f"payout       up {self.payout['up_pct'] * 100:.0f}% / "
                         f"down {self.payout['down_pct'] * 100:.0f}% "
                         f"for {self.payout['min_s']}-{self.payout['max_s']}s")
        closes = [c.c for c in self.cs]
        if len(closes) >= 4:
            atr = true_range(self.cs[-20:])
            slope = linreg_slope(closes[-20:])
            e_fast, e_slow = ema(closes[-8:], 8), ema(closes[-21:], 21)
            lines.append(f"range        mean candle {atr:.{digits}f}" if atr else "")
            if slope is not None:
                per_min = slope * (60.0 / self.interval_s)
                unit = f" ({per_min:+.{digits}f}/min)" if self.interval_s else ""
                lines.append(f"slope        {slope:+.{digits}f} per candle{unit}"
                             f"  over last {min(20, len(closes))} candles")
            if e_fast is not None and e_slow is not None:
                rel = "above" if e_fast > e_slow else "below"
                lines.append(f"ema          fast {e_fast:.{digits}f} {rel} "
                             f"slow {e_slow:.{digits}f}")
            hi = max(c.h for c in self.cs[-20:])
            lo = min(c.l for c in self.cs[-20:])
            pos = (closes[-1] - lo) / (hi - lo) * 100 if hi > lo else 50.0
            lines.append(f"position     {pos:.0f}% of the last-20-candle range "
                         f"[{lo:.{digits}f} .. {hi:.{digits}f}]")
        for w in self.warnings:
            lines.append(f"WARNING      {w}")
        body = "\n".join(l for l in lines if l)
        tail = "\n".join("  " + c.render(digits) for c in self.cs[-show:])
        return f"{body}\n\ncandles ({self.interval_s:g}s, newest last):\n{tail}"


def build_view(store: TickStore, pair: str, *, interval_s: float = 5.0,
               lookback_s: float = 1800.0, now: float | None = None) -> FeedView:
    now = now if now is not None else time.time()
    ticks = store.read_ticks(pair, since=now - lookback_s)
    view = FeedView(pair=pair, interval_s=interval_s, tick_count=len(ticks))
    if not ticks:
        view.warnings.append("no ticks recorded — is the recorder running? "
                             "`python record.py &`")
        return view
    view.cs = candles(ticks, interval_s)
    view.last = ticks[-1][1]
    view.span_s = ticks[-1][0] - ticks[0][0]
    view.lag_s = max(0.0, now - ticks[-1][0])
    if view.lag_s > 15:
        view.warnings.append(f"last tick is {view.lag_s:.0f}s old — the recorder may "
                             f"have died; treat prices as stale")
    sent = store.last_event(pair, "sentiment")
    if sent:
        view.sentiment_up = sent.get("up_pct")
    pay = store.last_event(pair, "payout")
    if pay:
        view.payout = pay
    return view
