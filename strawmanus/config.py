"""Configuration for strawmanus.

Defaults are chosen so `strawmanus run "..."` works with nothing but
ANTHROPIC_API_KEY set. Everything here is overridable by env var or CLI flag.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

HOME = Path(os.environ.get("STRAWMANUS_HOME", Path.home() / ".strawmanus"))

# Models: a strong planner and a cheap per-step DOM worker (Strawberry-style
# credit thrift, Manus-style single-tool-per-iteration loop).
PLANNER_MODEL = os.environ.get("STRAWMANUS_PLANNER_MODEL", "claude-opus-5")
WORKER_MODEL = os.environ.get("STRAWMANUS_WORKER_MODEL", "claude-sonnet-5")

# Actions that are never auto-approved unless the domain is allowlisted.
IRREVERSIBLE_HINTS = (
    "send", "submit", "pay", "purchase", "buy", "checkout", "order",
    "delete", "remove", "archive", "post", "publish", "tweet", "apply",
    "confirm", "book", "reserve", "subscribe", "unsubscribe", "transfer",
    "withdraw", "invite", "message", "connect", "follow", "sign out",
    "log out", "deactivate", "cancel subscription", "merge", "push",
)

# Field names whose values must never reach the model or the logs.
SECRET_HINTS = ("password", "passwd", "otp", "2fa", "cvv", "card", "ssn",
                "secret", "token", "api_key", "apikey", "pin", "seed")


@dataclass
class Config:
    # --- session ---
    profile: str = "cloned"          # cloned | real | fresh | attach
    cdp_url: str = "http://localhost:9222"
    headless: bool = False
    channel: str = "chrome"
    user_data_dir: Path = field(default_factory=lambda: HOME / "profile")
    storage_dir: Path = field(default_factory=lambda: HOME / "storage")

    # --- loop budget ---
    max_steps: int = 40
    max_tokens_out: int = 4096
    step_timeout_ms: int = 30_000
    consecutive_failure_limit: int = 3

    # --- perception ---
    max_interactive: int = 120       # cap the indexed element list
    max_markdown_chars: int = 12_000  # Manus: full-page markdown, links/images stripped
    screenshot_on_failure: bool = True

    # --- safety ---
    auto_approve: bool = False
    allowlist: tuple[str, ...] = ()
    require_confirm: bool = True

    # --- research contract (from Strawberry's published benchmark rubric) ---
    min_sources_per_fact: int = 2
    reject_snippets_as_sources: bool = True

    # --- parallel companions ---
    max_parallel: int = 3

    # --- storage ---
    db_path: Path = field(default_factory=lambda: HOME / "strawmanus.db")
    skills_dir: Path = field(default_factory=lambda: HOME / "skills")
    runs_dir: Path = field(default_factory=lambda: HOME / "runs")
    ticks_dir: Path = field(default_factory=lambda: HOME / "ticks")

    planner_model: str = PLANNER_MODEL
    worker_model: str = WORKER_MODEL

    def ensure_dirs(self) -> "Config":
        for p in (HOME, self.user_data_dir, self.storage_dir,
                  self.skills_dir, self.runs_dir, self.ticks_dir):
            p.mkdir(parents=True, exist_ok=True)
        return self

    @property
    def api_key(self) -> str | None:
        return os.environ.get("ANTHROPIC_API_KEY")


def real_chrome_profile_dir() -> Path | None:
    """Best-effort location of the user's actual Chrome profile."""
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/User Data",
        Path.home() / "Library/Application Support/Google/Chrome",
        Path.home() / ".config/google-chrome",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None
