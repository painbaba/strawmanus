"""Benchmark harness.

Task shapes and the scoring rubric come from Strawberry's publicly published
benchmark spec. Two things are worth keeping from it:

  1. Grading is done by a *separate* model reading only the emitted markdown, so
     the agent cannot grade its own homework.
  2. Speed is worth 5 points out of 100. The spec's line — "Time never excuses
     quality shortcuts" — is the right default for a browser agent.

`--judge` needs an API key. Without it you still get the reports and the
mechanical checks (duration, entity count, unsourced-fact count), which are the
penalties that actually catch slop.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

TASKS_PATH = Path(__file__).parent / "tasks.json"

JUDGE_SYSTEM = """You are grading one browser-agent research report. You did not
run the task and cannot browse; grade only what the report itself shows.

Score out of 100:
  Data Accuracy 35 | Source Quality 25 | Completeness 25 | Insight Quality 10 | Speed & Efficiency 5

Then subtract penalties:
  -20 per data point that looks invented (specific figure with no source)
  -12 per unsourced claim
  -7 per missing or vague required field
  -4 per formatting/sloppiness issue
  -6 for an overconfident confidence rating (High on a single source)
  -15 if execution was partial

Rules: a search-engine result page is never a valid source. "Not disclosed" is a
correct answer, not a gap — do not penalize it. Reward two independent sources per
fact, at least one primary.

Reply with ONLY a JSON object:
{"scores": {"data_accuracy": n, "source_quality": n, "completeness": n,
 "insight_quality": n, "speed_efficiency": n},
 "penalties": [{"reason": "...", "points": -n}],
 "total": n, "notes": "one or two sentences"}"""


def load_suite() -> dict:
    return json.loads(TASKS_PATH.read_text(encoding="utf-8"))


def select(ids: list[str] | None = None) -> list[dict]:
    tasks = load_suite()["tasks"]
    if not ids:
        return tasks
    wanted = {i.strip().upper() for i in ids}
    return [t for t in tasks if t["id"] in wanted]


# --------------------------------------------------------------- mechanical pass
@dataclass
class Check:
    task_id: str
    duration_min: float = 0.0
    within_estimate: bool = True
    entities_found: int = 0
    entities_expected: int = 0
    unsourced: int = 0
    single_sourced: int = 0
    rejected_sources: int = 0
    blocked_actions: int = 0
    status: str = ""
    autonomy: Optional[int] = None
    findings: list[str] = field(default_factory=list)

    def as_row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "findings"}


def mechanical_check(task: dict, report_md: str, result: Any) -> Check:
    """Everything that can be verified without a model."""
    rep = getattr(result, "report", None)
    ledger = getattr(result, "ledger", None)
    c = Check(task_id=task["id"], entities_expected=task.get("expect", 0))

    if rep is not None:
        c.duration_min = round(rep.duration_min, 1)
        c.entities_found = rep.entities_found
        c.status = rep.status
        c.autonomy = rep.autonomy
        c.blocked_actions = len(rep.blocked_actions)
    c.within_estimate = c.duration_min <= task.get("minutes", 999)

    if ledger is not None:
        c.unsourced = len(ledger.unsourced())
        c.single_sourced = len(ledger.under_sourced())
        c.rejected_sources = len(ledger.rejected)

    if c.unsourced:
        c.findings.append(f"{c.unsourced} fact(s) had no source at all")
    if c.single_sourced:
        c.findings.append(f"{c.single_sourced} fact(s) rest on a single source")
    if c.entities_expected and c.entities_found < c.entities_expected:
        c.findings.append(f"found {c.entities_found}/{c.entities_expected} entities")
    if not c.within_estimate:
        c.findings.append(f"ran {c.duration_min}min over a "
                          f"{task.get('minutes')}min estimate (5 pts at stake)")
    if re.search(r"\b(approximately|roughly|around)\s+\$?\d", report_md, re.I):
        c.findings.append("hedged numeric language — check for estimated figures")
    return c


# -------------------------------------------------------------------- llm judge
async def judge(task: dict, report_md: str, llm: Any) -> dict:
    suite = load_suite()
    user = (f"Benchmark {task['id']} ({task['complexity']} complexity, "
            f"{task.get('minutes')} min estimate)\n\n"
            f"TASK:\n{task['task']}\n\n"
            f"RUBRIC WEIGHTS: {json.dumps(suite['rubric'])}\n\n"
            f"REPORT:\n{report_md[:24000]}")
    # Grade with the planner model: scoring is a judgment call, not DOM plumbing.
    raw = await llm.complete(JUDGE_SYSTEM, user,
                             model=getattr(llm.cfg, "planner_model", None),
                             max_tokens=1500)
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
        return {"total": None, "notes": "judge output was not parseable",
                "raw": raw[:500]}


def summarize(rows: list[dict]) -> str:
    """Simple mean across benchmarks, exactly as the spec prescribes."""
    scored = [r for r in rows if isinstance(r.get("total"), (int, float))]
    out = ["", "benchmark  status     dur(min)  entities  unsourced  score"]
    out.append("-" * 62)
    for r in rows:
        out.append(f"{r['task_id']:<10} {r.get('status','?'):<10} "
                   f"{r.get('duration_min',0):<9} "
                   f"{r.get('entities_found',0)}/{r.get('entities_expected',0):<7} "
                   f"{r.get('unsourced',0):<10} "
                   f"{r.get('total') if r.get('total') is not None else '-'}")
    if scored:
        mean = sum(r["total"] for r in scored) / len(scored)
        out += ["-" * 62, f"mean score: {mean:.1f} / 100 over {len(scored)} benchmark(s)"]
    else:
        out += ["-" * 62, "no model judging (use --judge with an API key)"]
    return "\n".join(out)


def to_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    cols = ["task_id", "status", "duration_min", "within_estimate", "entities_found",
            "entities_expected", "unsourced", "single_sourced", "rejected_sources",
            "autonomy", "total"]
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(str(r.get(c, "")) for c in cols))
    return "\n".join(lines)
