"""Report generator.

Output shape is lifted from Strawberry's published benchmark spec, because it is a
good anti-slop contract regardless of benchmarking: a fixed status line, per-fact
confidence tiers, mandated placeholders for missing data, explicit blockers, and a
self-rated autonomy score. `render()` refuses to emit a fact with zero sources.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from .sourcing import NOT_FOUND, CitationLedger


@dataclass
class RunReport:
    task: str
    started: float = field(default_factory=time.time)
    ended: Optional[float] = None
    body: str = ""
    autonomy: Optional[int] = None
    blockers: list[str] = field(default_factory=list)
    steps: int = 0
    entities_found: int = 0
    entities_expected: int = 0
    llm_calls: int = 0
    cache_stats: dict = field(default_factory=dict)
    blocked_actions: list[dict] = field(default_factory=list)

    @property
    def duration_min(self) -> float:
        return ((self.ended or time.time()) - self.started) / 60.0

    @property
    def status(self) -> str:
        if self.blockers:
            return "Partial"
        return "Complete"

    def status_line(self) -> str:
        found = self.entities_found or "-"
        expected = self.entities_expected or self.entities_found or "-"
        return (f"**Status:** {self.status} | "
                f"**Entities Found:** {found}/{expected} | "
                f"**Duration:** {self.duration_min:.1f} min")

    def render(self, ledger: CitationLedger, strict: bool = True) -> str:
        if strict:
            ledger.assert_renderable()   # raises on any zero-source fact

        out: list[str] = [f"# {self.task}", "", self.status_line(), ""]

        if self.body:
            out += [self.body.strip(), ""]

        rows = ledger.table()
        if rows:
            out += ["## Facts and sources", "",
                    "| Fact | Value | Confidence | Sources |",
                    "|---|---|---|---|"]
            for r in rows:
                srcs = " <br> ".join(r["sources"]) or NOT_FOUND
                val = str(r["value"]).replace("|", "\\|")
                out.append(f"| {r['fact']} | {val} | {r['confidence']} | {srcs} |")
            out.append("")

        under = ledger.under_sourced()
        if under:
            out += ["> **Single-sourced (confidence capped at Medium):** "
                    + ", ".join(f.key for f in under[:12]), ""]

        if ledger.rejected:
            out += ["## Rejected sources", ""]
            out += [f"- `{r['url']}` for **{r['key']}** — {r['why']}"
                    for r in ledger.rejected[:12]]
            out.append("")

        if self.blocked_actions:
            out += ["## Held for your approval (not performed)", ""]
            out += [f"- {b['preview']} — {b['reason']}" for b in self.blocked_actions]
            out.append("")

        if self.blockers:
            out += ["## Blockers", ""] + [f"- {b}" for b in self.blockers] + [""]

        out += ["## Run telemetry", "",
                f"- Steps: {self.steps}",
                f"- LLM calls: {self.llm_calls}",
                f"- Selector cache: {self.cache_stats or '{}'}",
                f"- Duration: {self.duration_min:.1f} min",
                f"- Self-Rated Autonomy: "
                f"{self.autonomy if self.autonomy is not None else 'not rated'}/10",
                ""]
        return "\n".join(out)
