"""Persistent memory.

Strawberry: the companion "memorizes details, habits, people and projects, so that
you never have to restart from zero." Manus has no cross-run memory at all — a new
sandbox each time. This is a small SQLite store for durable facts, per-domain
operating notes (learned quirks like "this site paginates via infinite scroll"),
and a run index.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional


class MemoryStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path))
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                kind TEXT, key TEXT, value TEXT, updated REAL,
                PRIMARY KEY (kind, key));
            CREATE TABLE IF NOT EXISTS domain_notes (
                domain TEXT PRIMARY KEY, note TEXT, updated REAL);
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT, started REAL, ended REAL, status TEXT,
                steps INTEGER, llm_calls INTEGER, report_path TEXT);
            """
        )
        self.db.commit()

    # ----------------------------------------------------------------- memories
    def remember(self, kind: str, key: str, value: Any) -> None:
        """kind: person | project | preference | fact"""
        self.db.execute(
            "INSERT INTO memories (kind, key, value, updated) VALUES (?,?,?,?) "
            "ON CONFLICT(kind, key) DO UPDATE SET value=excluded.value, "
            "updated=excluded.updated",
            (kind, key, json.dumps(value), time.time()),
        )
        self.db.commit()

    def recall(self, kind: str | None = None, limit: int = 50) -> list[dict]:
        q = "SELECT kind, key, value, updated FROM memories"
        args: tuple = ()
        if kind:
            q += " WHERE kind=?"
            args = (kind,)
        q += " ORDER BY updated DESC LIMIT ?"
        rows = self.db.execute(q, (*args, limit)).fetchall()
        return [{"kind": k, "key": key, "value": _load(v), "updated": u}
                for k, key, v, u in rows]

    def forget(self, kind: str, key: str) -> None:
        self.db.execute("DELETE FROM memories WHERE kind=? AND key=?", (kind, key))
        self.db.commit()

    # -------------------------------------------------------------- site quirks
    def note_domain(self, domain: str, note: str) -> None:
        self.db.execute(
            "INSERT INTO domain_notes (domain, note, updated) VALUES (?,?,?) "
            "ON CONFLICT(domain) DO UPDATE SET note=excluded.note, updated=excluded.updated",
            (domain.lower(), note, time.time()),
        )
        self.db.commit()

    def domain_note(self, domain: str) -> Optional[str]:
        row = self.db.execute("SELECT note FROM domain_notes WHERE domain=?",
                              (domain.lower(),)).fetchone()
        return row[0] if row else None

    # --------------------------------------------------------------------- runs
    def start_run(self, task: str) -> int:
        cur = self.db.execute(
            "INSERT INTO runs (task, started, status) VALUES (?,?,?)",
            (task, time.time(), "running"))
        self.db.commit()
        return int(cur.lastrowid)

    def finish_run(self, run_id: int, status: str, steps: int, llm_calls: int,
                   report_path: str = "") -> None:
        self.db.execute(
            "UPDATE runs SET ended=?, status=?, steps=?, llm_calls=?, report_path=? "
            "WHERE id=?",
            (time.time(), status, steps, llm_calls, report_path, run_id))
        self.db.commit()

    def recent_runs(self, limit: int = 20) -> list[dict]:
        rows = self.db.execute(
            "SELECT id, task, started, ended, status, steps, llm_calls, report_path "
            "FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        cols = ("id", "task", "started", "ended", "status", "steps",
                "llm_calls", "report_path")
        return [dict(zip(cols, r)) for r in rows]

    def context_block(self, limit: int = 15) -> str:
        """Compact memory summary injected into the system prompt."""
        mems = self.recall(limit=limit)
        if not mems:
            return ""
        lines = [f"- ({m['kind']}) {m['key']}: {m['value']}" for m in mems]
        return "What you already know about this user:\n" + "\n".join(lines)

    def close(self) -> None:
        try:
            self.db.close()
        except Exception:
            pass

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _load(v: str) -> Any:
    try:
        return json.loads(v)
    except Exception:
        return v
