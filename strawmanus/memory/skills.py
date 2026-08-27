"""Skills: turn a successful run into a replayable, parameterized routine.

Strawberry: a task "becomes worth saving as a custom skill once the first result
is accepted", and routines then fire on triggers. Combined with the self-healing
selector cache, replay costs almost no model calls — the recorded steps run as
plain Playwright, and only a step whose selector has genuinely broken falls back
to the LLM.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

# Tools that are pure observation — dropping them from a recording keeps replays
# tight without losing behaviour (each action re-snapshots anyway).
NOISE_TOOLS = {"browser_view", "browser_console_view", "plan_update",
               "message_notify_user", "browser_tabs"}

PARAM_RE = re.compile(r"\{\{\s*(\w+)\s*\}\}")


@dataclass
class SkillStep:
    tool: str
    args: dict
    element_text: str = ""     # what the element said when recorded — used to self-heal
    url: str = ""


@dataclass
class Skill:
    name: str
    task: str
    steps: list[SkillStep] = field(default_factory=list)
    params: dict[str, str] = field(default_factory=dict)
    domains: list[str] = field(default_factory=list)
    created: float = field(default_factory=time.time)
    runs: int = 0

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps(d, indent=2)

    @staticmethod
    def from_json(raw: str) -> "Skill":
        d = json.loads(raw)
        d["steps"] = [SkillStep(**s) for s in d.get("steps", [])]
        return Skill(**d)


class SkillLibrary:
    def __init__(self, skills_dir: Path):
        self.dir = skills_dir
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.dir / f"{_slug(name)}.json"

    def list(self) -> list[Skill]:
        out = []
        for p in sorted(self.dir.glob("*.json")):
            try:
                out.append(Skill.from_json(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        return out

    def load(self, name: str) -> Skill:
        p = self.path(name)
        if not p.exists():
            raise FileNotFoundError(f"no skill named {name!r} in {self.dir}")
        return Skill.from_json(p.read_text(encoding="utf-8"))

    def save(self, skill: Skill) -> Path:
        p = self.path(skill.name)
        p.write_text(skill.to_json(), encoding="utf-8")
        return p

    def delete(self, name: str) -> bool:
        p = self.path(name)
        if p.exists():
            p.unlink()
            return True
        return False

    # ------------------------------------------------------------------ record
    def distill(self, name: str, task: str, trace: list[dict],
                params: dict[str, str] | None = None) -> Skill:
        """Compress a run trace into a replayable skill.

        `trace` entries look like {"tool", "args", "element_text", "url"}.
        Literal values matching a param value are replaced with {{param}} so the
        skill takes arguments on replay.
        """
        params = params or {}
        steps: list[SkillStep] = []
        domains: list[str] = []

        for entry in trace:
            tool = entry.get("tool", "")
            if tool in NOISE_TOOLS or tool == "idle":
                continue
            args = dict(entry.get("args") or {})
            for pname, pval in params.items():
                if not pval:
                    continue
                for k, v in list(args.items()):
                    if isinstance(v, str) and pval.lower() in v.lower():
                        args[k] = re.sub(re.escape(pval), "{{%s}}" % pname, v,
                                         flags=re.I)
            steps.append(SkillStep(tool=tool, args=args,
                                   element_text=entry.get("element_text", "")[:120],
                                   url=entry.get("url", "")))
            host = _host(entry.get("url", ""))
            if host and host not in domains:
                domains.append(host)

        return Skill(name=name, task=task, steps=steps, params=params, domains=domains)

    # ------------------------------------------------------------------ replay
    async def replay(self, skill: Skill, tools: Any, args: dict[str, str] | None = None,
                     heal: bool = True) -> dict:
        """Execute a skill against a live BrowserTools instance.

        Index-addressed steps are re-resolved through browser_find using the text
        recorded at capture time — that is the self-healing path, and it hits the
        selector cache first, so a healthy replay makes zero LLM calls.
        """
        args = args or {}
        missing = [p for p in skill.params if p not in args]
        results, healed, failures = [], 0, []

        for i, step in enumerate(skill.steps):
            call_args = _substitute(step.args, args)

            if "index" in call_args and step.element_text and heal:
                found = await tools.browser_find(step.element_text)
                if found.get("found"):
                    call_args["index"] = found["index"]
                    if found.get("source") != "cache":
                        healed += 1
                else:
                    failures.append({"step": i, "tool": step.tool,
                                     "why": f"could not relocate {step.element_text!r}"})
                    continue

            fn = getattr(tools, step.tool, None)
            if fn is None:
                failures.append({"step": i, "tool": step.tool, "why": "unknown tool"})
                continue
            try:
                res = await fn(**call_args)
                results.append({"step": i, "tool": step.tool,
                                "note": getattr(res, "note", "") or str(res)[:200]})
            except Exception as exc:
                failures.append({"step": i, "tool": step.tool, "why": str(exc)[:200]})

        skill.runs += 1
        self.save(skill)
        return {"skill": skill.name, "steps": len(skill.steps), "healed": healed,
                "failures": failures, "missing_params": missing, "results": results}


def _substitute(args: dict, values: dict[str, str]) -> dict:
    out = {}
    for k, v in args.items():
        if isinstance(v, str):
            out[k] = PARAM_RE.sub(lambda m: str(values.get(m.group(1), m.group(0))), v)
        else:
            out[k] = v
    return out


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-") or "skill"


def _host(url: str) -> str:
    m = re.match(r"^[a-z]+://([^/]+)", url or "")
    return (m.group(1).lower().removeprefix("www.") if m else "")
