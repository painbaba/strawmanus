"""Offline unit tests for the strawmanus CLI surface.

These exercise argument parsing and the help/doctor command paths without
launching a browser or calling any model, so they run anywhere Python runs
(no playwright/anthropic install needed for parsing paths that fail fast).

`python -m strawmanus --help` / `doctor` are additionally smoke-tested in CI
(.github/workflows/ci.yml) where full dependencies are installed.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from strawmanus.cli import build_parser
from strawmanus.config import Config, IRREVERSIBLE_HINTS

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------- arg parsing

EXPECTED_SUBCOMMANDS = {
    "doctor", "observe", "run", "auth", "skills", "replay",
    "companions", "bench", "cache", "serve-mcp", "trade", "runs",
}


def test_parser_exposes_all_documented_subcommands():
    parser = build_parser()
    # argparse exposes subcommands via _SubParsersAction choices
    choices = set()
    for action in parser._actions:
        choices.update(getattr(action, "choices", {}) or {})
    missing = EXPECTED_SUBCOMMANDS - choices
    assert not missing, f"CLI missing documented subcommands: {missing}"


def test_run_command_accepts_task_and_expect_flag():
    parser = build_parser()
    args = parser.parse_args(["run", "top 5 trending repos", "--expect", "5"])
    assert args.cmd == "run"
    assert "trending" in args.task
    assert args.expect == 5


def test_global_flags_parse():
    parser = build_parser()
    args = parser.parse_args(
        ["--headless", "--max-steps", "10", "--parallel", "2",
         "run", "some task"]
    )
    assert args.headless
    assert args.max_steps == 10
    assert args.parallel == 2


# ------------------------------------------------------- config sanity checks

def test_irreversible_hints_cover_money_and_destructive_actions():
    # The guard's whole point: paying/deleting/pushing must never be
    # auto-approved by accident. Guard against accidental list edits.
    for required in ("pay", "delete", "push", "transfer", "subscribe"):
        assert any(required in h for h in IRREVERSIBLE_HINTS), (
            f"'{required}' missing from IRREVERSIBLE_HINTS"
        )


def test_config_defaults_live_under_home_state_dir():
    from strawmanus import config as config_module

    cfg = Config()
    assert cfg.db_path == config_module.HOME / "strawmanus.db"
    assert cfg.skills_dir == config_module.HOME / "skills"
    assert cfg.runs_dir == config_module.HOME / "runs"


# -------------------------------------------------- subprocess smoke (no deps)

def test_help_runs_without_dependencies():
    """`--help` must work even before playwright/anthropic are installed.

    Uses runpy with an explicit sys.path bootstrap instead of `python -m`
    because embeddable Python distributions ignore the cwd entry that -m
    normally provides.
    """
    bootstrap = (
        "import runpy, sys; sys.path.insert(0, r" + repr(str(REPO_ROOT)) + "); "
        "runpy.run_module('strawmanus', run_name='__main__')"
    )
    result = subprocess.run(
        [sys.executable, "-c", bootstrap, "--help"],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout
    assert "doctor" in result.stdout
