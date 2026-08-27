"""Trade journal — the referee.

Every trade records the reasoning that produced it, not just the outcome. That is
the whole point: a P&L curve tells you almost nothing at these sample sizes, but a
journal of {rationale, confidence, invalidation, result} tells you whether the
reasoning was any good and *which kind* of reasoning worked.

Confidence is stored alongside the result so calibration is measurable: if trades
called at 80% confidence win 55% of the time, the confidence is decoration and
`ev.confidence_is_tradeable` is being fed garbage.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from . import ev

SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session      TEXT    NOT NULL,
    mode         TEXT    NOT NULL,          -- demo | real
    opened       REAL    NOT NULL,
    settled      REAL,
    asset        TEXT    NOT NULL,
    direction    TEXT    NOT NULL,          -- up | down
    stake        REAL    NOT NULL,
    payout_pct   REAL    NOT NULL,          -- fractional: 0.82 = +82%
    expiry_s     INTEGER NOT NULL,
    confidence   REAL,
    rationale    TEXT,
    invalidation TEXT,
    entry_price  TEXT,
    exit_price   TEXT,
    result       TEXT,                      -- win | loss | tie | unknown | voided
    pnl          REAL,
    balance_before REAL,
    balance_after  REAL,
    notes        TEXT
);
CREATE INDEX IF NOT EXISTS trades_mode ON trades(mode, opened);
CREATE TABLE IF NOT EXISTS sessions (
    id       TEXT PRIMARY KEY,
    started  REAL NOT NULL,
    mode     TEXT NOT NULL,
    note     TEXT
);
"""


@dataclass
class Stats:
    mode: str = "demo"
    trades: int = 0
    settled: int = 0
    wins: int = 0
    losses: int = 0
    ties: int = 0
    unknown: int = 0
    pnl: float = 0.0
    staked: float = 0.0
    avg_payout: float = 0.82
    by_confidence: dict = field(default_factory=dict)

    @property
    def winrate(self) -> float:
        decided = self.wins + self.losses
        return self.wins / decided if decided else 0.0

    def verdict(self, min_trades: int = 200) -> ev.EdgeVerdict:
        return ev.edge_verdict(self.wins, self.wins + self.losses,
                               self.avg_payout, min_trades=min_trades)

    def render(self, min_trades: int = 200) -> str:
        out = [f"[{self.mode}] {self.trades} placed / {self.settled} settled  "
               f"W{self.wins} L{self.losses} T{self.ties} ?{self.unknown}",
               f"staked {self.staked:.2f}   net {self.pnl:+.2f}   "
               f"avg payout {self.avg_payout * 100:.0f}%", ""]
        out.append(self.verdict(min_trades).render())
        if self.by_confidence:
            out += ["", "calibration (is stated confidence meaningful?)",
                    "  band      trades  actual"]
            for band in sorted(self.by_confidence):
                row = self.by_confidence[band]
                decided = row["wins"] + row["losses"]
                actual = f"{row['wins'] / decided * 100:.0f}%" if decided else "-"
                out.append(f"  {band:<9} {decided:<7} {actual}")
        return "\n".join(out)


class TradeJournal:
    def __init__(self, db_path: Path, session: str = ""):
        self.db = sqlite3.connect(str(db_path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()
        self.session = session or time.strftime("%Y%m%d-%H%M%S")

    # ------------------------------------------------------------------ writing
    def start_session(self, mode: str, note: str = "") -> str:
        self.db.execute("INSERT OR REPLACE INTO sessions(id, started, mode, note) "
                        "VALUES (?,?,?,?)", (self.session, time.time(), mode, note))
        self.db.commit()
        return self.session

    def open_trade(self, *, mode: str, asset: str, direction: str, stake: float,
                   payout_pct: float, expiry_s: int, confidence: float | None = None,
                   rationale: str = "", invalidation: str = "",
                   entry_price: str = "", balance_before: float | None = None,
                   opened: float | None = None) -> int:
        # `opened` is the anchor every tick-by-tick replay is computed from: entry
        # price, in-the-money fraction and excursions are all measured from it. The
        # caller should pass the instant the click landed, because this row is written
        # only after the balance-confirmation poll, which can take seconds — long
        # enough to shift a 60s trade's reconstructed entry by a meaningful fraction
        # of its life. Defaulting to now keeps callers that have no better stamp
        # working, at the cost of that skew.
        cur = self.db.execute(
            "INSERT INTO trades(session, mode, opened, asset, direction, stake, "
            "payout_pct, expiry_s, confidence, rationale, invalidation, entry_price, "
            "balance_before, result) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'unknown')",
            (self.session, mode, float(opened if opened else time.time()), asset,
             direction, stake, payout_pct,
             expiry_s, confidence, rationale, invalidation, entry_price, balance_before))
        self.db.commit()
        return int(cur.lastrowid)

    def settle(self, trade_id: int, result: str, *, pnl: float | None = None,
               balance_after: float | None = None, exit_price: str = "",
               notes: str = "") -> dict:
        row = self.get(trade_id)
        if row is None:
            raise KeyError(f"no trade {trade_id}")
        if pnl is None:
            # Derive from the balance delta when available; fall back to the
            # contract's own arithmetic.
            if balance_after is not None and row["balance_before"] is not None:
                pnl = balance_after - row["balance_before"]
            elif result == "win":
                pnl = row["stake"] * row["payout_pct"]
            elif result == "loss":
                pnl = -row["stake"]
            else:
                pnl = 0.0
        self.db.execute("UPDATE trades SET settled=?, result=?, pnl=?, balance_after=?, "
                        "exit_price=?, notes=? WHERE id=?",
                        (time.time(), result, pnl, balance_after, exit_price, notes,
                         trade_id))
        self.db.commit()
        return dict(self.get(trade_id) or {})

    # ------------------------------------------------------------------ reading
    def get(self, trade_id: int) -> Optional[sqlite3.Row]:
        return self.db.execute("SELECT * FROM trades WHERE id=?", (trade_id,)).fetchone()

    def open_trades(self, mode: str | None = None) -> list[dict]:
        q = "SELECT * FROM trades WHERE result='unknown'"
        args: list[Any] = []
        if mode:
            q += " AND mode=?"
            args.append(mode)
        return [dict(r) for r in self.db.execute(q + " ORDER BY opened", args)]

    def recent(self, limit: int = 20, mode: str | None = None) -> list[dict]:
        q = "SELECT * FROM trades"
        args: list[Any] = []
        if mode:
            q += " WHERE mode=?"
            args.append(mode)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self.db.execute(q, args)]

    def consecutive_losses(self, mode: str) -> int:
        n = 0
        for r in self.db.execute("SELECT result FROM trades WHERE mode=? AND "
                                 "result IN ('win','loss') ORDER BY id DESC", (mode,)):
            if r["result"] == "loss":
                n += 1
            else:
                break
        return n

    def pnl_since(self, since: float, mode: str) -> float:
        row = self.db.execute("SELECT COALESCE(SUM(pnl),0) AS p FROM trades "
                              "WHERE mode=? AND opened>=?", (mode, since)).fetchone()
        return float(row["p"] or 0.0)

    def count_since(self, since: float, mode: str) -> int:
        row = self.db.execute("SELECT COUNT(*) AS c FROM trades WHERE mode=? AND "
                              "opened>=?", (mode, since)).fetchone()
        return int(row["c"] or 0)

    def last_trade_at(self, mode: str) -> float:
        row = self.db.execute("SELECT MAX(opened) AS t FROM trades WHERE mode=?",
                              (mode,)).fetchone()
        return float(row["t"] or 0.0)

    # ------------------------------------------------------------------- verdict
    def stats(self, mode: str = "demo", session: str | None = None) -> Stats:
        q = "SELECT * FROM trades WHERE mode=?"
        args: list[Any] = [mode]
        if session:
            q += " AND session=?"
            args.append(session)
        rows = [dict(r) for r in self.db.execute(q, args)]

        s = Stats(mode=mode, trades=len(rows))
        payouts = []
        for r in rows:
            payouts.append(r["payout_pct"] or 0.0)
            s.staked += r["stake"] or 0.0
            res = r["result"] or "unknown"
            if res == "unknown":
                s.unknown += 1
                continue
            s.settled += 1
            s.pnl += r["pnl"] or 0.0
            if res == "win":
                s.wins += 1
            elif res == "loss":
                s.losses += 1
            else:
                s.ties += 1

            if r["confidence"] is not None and res in ("win", "loss"):
                band = f"{int(r['confidence'] * 10) * 10}-{int(r['confidence'] * 10) * 10 + 9}%"
                cell = s.by_confidence.setdefault(band, {"wins": 0, "losses": 0})
                cell["wins" if res == "win" else "losses"] += 1

        live = [p for p in payouts if p > 0]
        if live:
            s.avg_payout = sum(live) / len(live)
        return s

    # ------------------------------------------------------------------ plumbing
    def close(self) -> None:
        try:
            self.db.close()
        except Exception:
            pass

    def __enter__(self) -> "TradeJournal":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
