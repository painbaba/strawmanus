"""The agent loop.

Manus's loop discipline, verbatim where it is good: an append-only event stream,
**one tool call per iteration**, a visible todo list, and `idle` as the only
terminal state. On top of that: a failure-escalation ladder (index -> coordinates
-> JS console -> human takeover), the citation ledger wired into every fact, and
a trace that can be distilled into a replayable skill.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .browser.actions import BrowserTools
from .browser.guard import Guard
from .browser.observe import Observation
from .browser.selectors import SelectorCache, SelectorResolver
from .browser.session import BrowserSession
from .config import Config
from .llm import AGENT_TOOLS, LLM
from .memory.skills import SkillLibrary
from .memory.store import MemoryStore
from .research.report import RunReport
from .research.sourcing import CitationLedger

PROMPT_PATH = Path(__file__).parent / "prompts" / "system.md"

ESCALATION_HINT = (
    "Three consecutive failures on this page. Escalate now: (1) click by "
    "coordinate_x/coordinate_y from the screenshot, (2) browser_console_exec, "
    "(3) browser_takeover. Do not repeat the same failing call."
)


@dataclass
class RunResult:
    task: str
    report_md: str = ""
    summary: str = ""
    steps: int = 0
    trace: list[dict] = field(default_factory=list)
    ledger: Optional[CitationLedger] = None
    report: Optional[RunReport] = None
    blockers: list[str] = field(default_factory=list)
    error: str = ""


class AgentLoop:
    def __init__(
        self,
        cfg: Config,
        session: BrowserSession,
        llm: LLM,
        *,
        memory: MemoryStore | None = None,
        guard: Guard | None = None,
        verbose: bool = True,
    ):
        self.cfg = cfg.ensure_dirs()
        self.session = session
        self.llm = llm
        self.verbose = verbose
        self.memory = memory or MemoryStore(cfg.db_path)
        self.guard = guard or Guard(auto_approve=cfg.auto_approve,
                                    allowlist=cfg.allowlist)
        self.cache = SelectorCache(cfg.db_path)
        self.resolver = SelectorResolver(self.cache, llm.worker_fn())
        self.ledger = CitationLedger(cfg.min_sources_per_fact,
                                     cfg.reject_snippets_as_sources)
        self.tools = BrowserTools(session, cfg, self.resolver, self.guard,
                                  llm=llm.worker_fn(), ledger=self.ledger)
        self.skills = SkillLibrary(cfg.skills_dir)
        self.plan: list[dict] = []
        self.trace: list[dict] = []

    # ------------------------------------------------------------------ prompt
    def system_prompt(self) -> str:
        base = PROMPT_PATH.read_text(encoding="utf-8")
        extra = [base]
        mem = self.memory.context_block()
        if mem:
            extra.append("## Memory\n\n" + mem)
        host = _host(self.session.page.url if self.session.page else "")
        note = self.memory.domain_note(host) if host else None
        if note:
            extra.append(f"## Known quirks of {host}\n\n{note}")
        return "\n\n".join(extra)

    # -------------------------------------------------------------------- run
    async def run(self, task: str, start_url: str | None = None,
                  expected_entities: int = 0) -> RunResult:
        rep = RunReport(task=task, entities_expected=expected_entities)
        run_id = self.memory.start_run(task)

        if start_url:
            await self.tools.browser_navigate(start_url)
        obs = self.tools.last_obs or await self.tools.snapshot()

        messages: list[dict] = [{
            "role": "user",
            "content": (f"Task: {task}\n\n"
                        f"Current browser state:\n\n"
                        f"{obs.render(max_md=self.cfg.max_markdown_chars)}")
        }]

        result = RunResult(task=task, ledger=self.ledger, report=rep)
        consecutive_failures = 0

        for step in range(1, self.cfg.max_steps + 1):
            rep.steps = step
            try:
                resp = await self.llm.step(self.system_prompt(), messages, AGENT_TOOLS)
            except Exception as exc:
                result.error = f"model call failed at step {step}: {exc}"
                break

            texts = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
            calls = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]

            for t in texts:
                if t.strip():
                    self._say(f"  · {t.strip()[:400]}")

            if not calls:
                # Manus's rule: plain text responses are forbidden mid-task.
                messages.append({"role": "assistant",
                                 "content": resp.content or [{"type": "text",
                                                              "text": "(empty)"}]})
                messages.append({"role": "user", "content":
                                 "You must call exactly one tool per iteration. "
                                 "Call the next tool, or `idle` if the task is done."})
                continue

            call = calls[0]          # one tool call per iteration, enforced here
            messages.append({"role": "assistant", "content": resp.content})

            if call.name == "idle":
                inp = call.input or {}
                result.summary = inp.get("summary", "")
                rep.body = result.summary
                rep.autonomy = inp.get("autonomy")
                rep.blockers = list(inp.get("blockers") or [])
                result.blockers = rep.blockers
                self._record(call.name, inp)
                break

            payload, failed = await self._dispatch(call.name, call.input or {})
            self._record(call.name, call.input or {})

            consecutive_failures = consecutive_failures + 1 if failed else 0
            if consecutive_failures >= self.cfg.consecutive_failure_limit:
                payload += "\n\n" + ESCALATION_HINT
                consecutive_failures = 0

            extra = ("\n\n[note] More than one tool call was returned; only the first "
                     "was executed. One tool call per iteration."
                     if len(calls) > 1 else "")
            messages.append({"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": call.id,
                "content": payload + extra}]})
            messages = _trim(messages)

        # ------------------------------------------------------------- finalize
        rep.ended = time.time()
        rep.llm_calls = self.llm.usage.calls
        rep.cache_stats = dict(self.cache.stats)
        rep.blocked_actions = list(self.tools.blocked)
        rep.entities_found = len({f.entity for f in self.ledger.facts.values() if f.entity})
        if not result.summary and not result.error:
            result.error = f"step budget exhausted after {self.cfg.max_steps} steps"
            rep.blockers.append(result.error)

        try:
            result.report_md = rep.render(self.ledger, strict=True)
        except Exception as exc:
            rep.blockers.append(f"report contract violation: {exc}")
            result.report_md = rep.render(self.ledger, strict=False)

        result.steps = rep.steps
        result.trace = self.trace
        path = self._save(task, result)
        self.memory.finish_run(run_id, rep.status, rep.steps,
                               self.llm.usage.calls, str(path))
        return result

    # --------------------------------------------------------------- dispatch
    async def _dispatch(self, name: str, args: dict) -> tuple[str, bool]:
        """Run one tool. Returns (observation text, failed?)."""
        # non-browser tools first
        if name == "plan_update":
            self.plan = list(args.get("steps") or [])
            for s in self.plan:
                self._say(f"    [{'x' if s.get('done') else ' '}] {s.get('text','')}")
            done = sum(1 for s in self.plan if s.get("done"))
            return f"plan updated ({done}/{len(self.plan)} done)", False

        if name == "note_fact":
            url = args.get("source_url", "")
            fact = self.ledger.record(args.get("key", ""), args.get("value"),
                                      url, entity=args.get("entity", ""))
            if self.ledger.rejected and self.ledger.rejected[-1].get("url") == url:
                return (f"REJECTED source {url}: a search engine result page is not a "
                        f"valid source. Open the actual page and record it from there."), True
            return (f"recorded {fact.key!r} = {fact.render_value()!r} "
                    f"[{fact.confidence}, {len(fact.sources)} source(s)]"), False

        if name == "message_notify_user":
            self._say(f"  → {args.get('text','')}")
            return "user notified", False

        fn = getattr(self.tools, name, None)
        if fn is None:
            return f"unknown tool {name!r}", True

        try:
            out = await fn(**args)
        except TypeError as exc:
            return f"bad arguments for {name}: {exc}", True
        except Exception as exc:
            return f"{name} raised {type(exc).__name__}: {exc}", True

        if isinstance(out, Observation):
            self._say(f"  · {name} — {out.note or out.title[:60]}")
            failed = bool(out.error) or "failed" in (out.note or "") \
                or "BLOCKED" in (out.note or "")
            return out.render(max_md=self.cfg.max_markdown_chars), failed

        text = json.dumps(out, default=str)[:6000]
        self._say(f"  · {name} — {text[:120]}")
        return text, bool(isinstance(out, dict) and (out.get("error")
                                                     or out.get("blocked")))

    # ---------------------------------------------------------------- plumbing
    def _record(self, tool: str, args: dict) -> None:
        el_text = ""
        if "index" in args and self.tools.last_obs:
            el = self.tools.last_obs.by_index(args["index"])
            el_text = el.text if el else ""
        self.trace.append({"tool": tool, "args": args, "element_text": el_text,
                           "url": self.session.page.url if self.session.page else ""})

    def _save(self, task: str, result: RunResult) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        slug = "".join(c if c.isalnum() else "-" for c in task.lower())[:48].strip("-")
        d = self.cfg.runs_dir / f"{stamp}-{slug}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "report.md").write_text(result.report_md, encoding="utf-8")
        (d / "trace.json").write_text(json.dumps(result.trace, indent=2, default=str),
                                      encoding="utf-8")
        (d / "guard.json").write_text(json.dumps(self.guard.log, indent=2),
                                      encoding="utf-8")
        return d / "report.md"

    def save_as_skill(self, name: str, task: str,
                      params: dict[str, str] | None = None) -> Path:
        skill = self.skills.distill(name, task, self.trace, params)
        return self.skills.save(skill)

    def _say(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def close(self) -> None:
        """Release the SQLite handles (Windows will not delete an open file)."""
        for closable in (self.cache, self.memory):
            try:
                closable.close()
            except Exception:
                pass

    def __enter__(self) -> "AgentLoop":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ------------------------------------------------------------ parallel companions
async def run_companions(cfg: Config, llm: LLM, session: BrowserSession,
                         subtasks: list[str]) -> list[RunResult]:
    """Strawberry's background companions: fan subtasks across tabs, merge ledgers.

    Each companion gets its own tab and its own event stream; the shared browser
    means they all inherit the same logged-in session.
    """
    sem = asyncio.Semaphore(cfg.max_parallel)
    memory = MemoryStore(cfg.db_path)

    async def one(task: str) -> RunResult:
        async with sem:
            page = await session.open_tab()
            lane = AgentLoop(cfg, session, llm, memory=memory, verbose=True)
            lane.tools.s.page = page
            return await lane.run(task)

    results = await asyncio.gather(*(one(t) for t in subtasks), return_exceptions=True)
    out: list[RunResult] = []
    for task, r in zip(subtasks, results):
        if isinstance(r, BaseException):
            out.append(RunResult(task=task, error=str(r)))
        else:
            out.append(r)
    return out


def _trim(messages: list[dict], keep: int = 18) -> list[dict]:
    """Keep the first user message plus a sliding window of recent turns."""
    if len(messages) <= keep + 1:
        return messages
    return [messages[0]] + messages[-keep:]


def _host(url: str) -> str:
    try:
        from urllib.parse import urlparse
        return (urlparse(url).netloc or "").lower().removeprefix("www.")
    except Exception:
        return ""
