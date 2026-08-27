"""Safety gate.

Strawberry: "Companions ask before taking irreversible actions", and consequential
actions "remain visible for review". Manus only has a soft nudge — suggest the
user "take over the browser" for sensitive operations. We make it structural:
every action is classified before dispatch and irreversible ones block for
confirmation unless the domain is explicitly allowlisted.

Also handles secret redaction so password/OTP values never enter the model
context or the run log.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from ..config import IRREVERSIBLE_HINTS, SECRET_HINTS


class Risk(str, Enum):
    READ = "read"                # navigate, scroll, view, extract
    SOFT_WRITE = "soft_write"    # typing into a field, opening a tab
    IRREVERSIBLE = "irreversible"  # send / pay / delete / post / submit / apply


READ_ACTIONS = {
    "browser_view", "browser_scroll_up", "browser_scroll_down", "browser_navigate",
    "browser_console_view", "browser_move_mouse", "browser_find",
    "browser_wait_for", "browser_extract", "browser_tabs",
}
SOFT_ACTIONS = {"browser_input", "browser_select_option", "browser_press_key",
                "browser_restart"}

# Keys that alone can commit an action.
COMMIT_KEYS = {"enter", "return", "control+enter", "meta+enter", "cmd+enter"}

# JS that mutates state rather than reading it.
JS_WRITE_RE = re.compile(
    r"\b(fetch|XMLHttpRequest|\.submit\s*\(|\.click\s*\(|localStorage\.(set|clear|remove)"
    r"|sessionStorage\.(set|clear|remove)|document\.cookie\s*=|location\s*=|"
    r"location\.(assign|replace)|window\.open)\b",
    re.I,
)


@dataclass
class Verdict:
    risk: Risk
    reason: str = ""
    preview: str = ""

    @property
    def needs_confirm(self) -> bool:
        return self.risk is Risk.IRREVERSIBLE


def redact(value: Any, field_hint: str = "") -> Any:
    """Never let secrets reach the model or the log."""
    hint = (field_hint or "").lower()
    if any(h in hint for h in SECRET_HINTS):
        return "<redacted>"
    if isinstance(value, str) and len(value) >= 6:
        # bare-looking OTP / card numbers
        if re.fullmatch(r"\d{6,8}", value) or re.fullmatch(r"[\d ]{13,19}", value):
            return "<redacted>"
    return value


def classify(action: str, args: dict, element_text: str = "", url: str = "") -> Verdict:
    """Decide how dangerous one pending action is."""
    text = (element_text or "").strip()
    low = text.lower()

    if action == "browser_click":
        hit = next((h for h in IRREVERSIBLE_HINTS if h in low), None)
        if hit:
            return Verdict(Risk.IRREVERSIBLE,
                           f"click target text contains {hit!r}",
                           preview=f"click {text[:80]!r} on {_host(url)}")
        return Verdict(Risk.SOFT_WRITE, "click", preview=f"click {text[:80]!r}")

    if action == "browser_input":
        if args.get("press_enter"):
            hit = next((h for h in IRREVERSIBLE_HINTS if h in low), None)
            if hit or _looks_like_compose(low):
                return Verdict(Risk.IRREVERSIBLE,
                               "typing with press_enter into a committing field",
                               preview=f"type into {text[:60]!r} then press Enter")
        return Verdict(Risk.SOFT_WRITE, "type text",
                       preview=f"type into {text[:60]!r}")

    if action == "browser_press_key":
        key = str(args.get("key", "")).lower()
        if key in COMMIT_KEYS and _looks_like_compose(low):
            return Verdict(Risk.IRREVERSIBLE, f"{key} may commit the form",
                           preview=f"press {key}")
        return Verdict(Risk.SOFT_WRITE, "key press", preview=f"press {key}")

    if action == "browser_console_exec":
        js = str(args.get("javascript", ""))
        if JS_WRITE_RE.search(js):
            return Verdict(Risk.IRREVERSIBLE, "JS performs a state-changing call",
                           preview=js[:200])
        return Verdict(Risk.READ, "read-only JS", preview=js[:200])

    if action in READ_ACTIONS:
        return Verdict(Risk.READ, action)
    if action in SOFT_ACTIONS:
        return Verdict(Risk.SOFT_WRITE, action)
    return Verdict(Risk.SOFT_WRITE, f"unclassified action {action}")


def _looks_like_compose(low: str) -> bool:
    return any(w in low for w in
               ("message", "comment", "reply", "tweet", "post", "to:", "recipient",
                "subject", "compose", "search"))  # 'search' is harmless but Enter-committing


def _host(url: str) -> str:
    try:
        return urlparse(url).netloc or "?"
    except Exception:
        return "?"


ConfirmFn = Callable[[str, str], bool]


def cli_confirm(preview: str, reason: str) -> bool:
    print("\n  ⚠  irreversible action held for confirmation")
    print(f"     what: {preview}")
    print(f"      why: {reason}")
    try:
        return input("     approve? [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


class Guard:
    def __init__(
        self,
        *,
        auto_approve: bool = False,
        allowlist: tuple[str, ...] = (),
        confirm: Optional[ConfirmFn] = None,
    ):
        self.auto_approve = auto_approve
        self.allowlist = tuple(a.lower() for a in allowlist)
        self.confirm = confirm or cli_confirm
        self.log: list[dict] = []

    def allows_domain(self, url: str) -> bool:
        host = _host(url)
        return any(host == a or host.endswith("." + a) for a in self.allowlist)

    def check(self, action: str, args: dict, element_text: str = "",
              url: str = "") -> tuple[bool, Verdict]:
        v = classify(action, args, element_text, url)
        approved = True
        if v.needs_confirm:
            if self.auto_approve and self.allows_domain(url):
                approved = True
                v.reason += " (auto-approved: domain allowlisted)"
            else:
                approved = self.confirm(v.preview, v.reason)
        self.log.append({"action": action, "risk": v.risk.value,
                         "reason": v.reason, "approved": approved,
                         "url": _host(url)})
        return approved, v
