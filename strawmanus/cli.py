"""strawmanus CLI.

    strawmanus doctor
    strawmanus observe --url https://github.com/trending   # no API key needed
    strawmanus run "top 5 trending TypeScript repos, 2 sources each"
    strawmanus auth --url linkedin.com
    strawmanus skills list | show <name> | delete <name>
    strawmanus replay <skill> --arg key=value
    strawmanus companions "task one" "task two" "task three"
    strawmanus bench --tasks B9,B10 --judge --csv scores.csv
    strawmanus cache [--domain github.com]
    strawmanus runs
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .config import Config, real_chrome_profile_dir
from .browser.guard import Guard
from .browser.selectors import SelectorCache, SelectorResolver
from .browser.session import BrowserSession, SessionError
from .llm import LLM, LLMUnavailable
from .loop import AgentLoop, run_companions
from .memory.skills import SkillLibrary
from .memory.store import MemoryStore


# ------------------------------------------------------------------ arg parsing
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="strawmanus",
                                description="Browser-control agent: Manus's action "
                                            "layer + Strawberry's session/selector layer.")
    p.add_argument("--profile", choices=["cloned", "real", "fresh", "attach"],
                   default="cloned",
                   help="cloned = strawmanus's own persistent Chrome profile (default); "
                        "attach = your already-running Chrome on --cdp; "
                        "real = your actual Chrome profile (Chrome must be closed)")
    p.add_argument("--cdp", default="http://localhost:9222")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--auto-approve", action="store_true",
                   help="skip the confirm gate for allowlisted domains only")
    p.add_argument("--allow", action="append", default=[], metavar="DOMAIN",
                   help="domain allowed to run irreversible actions unattended")
    p.add_argument("--parallel", type=int, default=3)

    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="check the environment")

    o = sub.add_parser("observe", help="print one hybrid observation (no LLM needed)")
    o.add_argument("--url", required=True)
    o.add_argument("--screenshot", action="store_true")
    o.add_argument("--no-markdown", action="store_true")

    r = sub.add_parser("run", help="run a task")
    r.add_argument("task")
    r.add_argument("--url", default=None, help="start URL")
    r.add_argument("--expect", type=int, default=0, help="expected entity count")
    r.add_argument("--save-skill", default=None, metavar="NAME")
    r.add_argument("--param", action="append", default=[], metavar="K=V",
                   help="values to parameterize the saved skill with")

    a = sub.add_parser("auth", help="log in once, save the session for headless runs")
    a.add_argument("--url", required=True)

    s = sub.add_parser("skills")
    s.add_argument("action", choices=["list", "show", "delete"])
    s.add_argument("name", nargs="?")

    rp = sub.add_parser("replay", help="replay a saved skill")
    rp.add_argument("name")
    rp.add_argument("--arg", action="append", default=[], metavar="K=V")
    rp.add_argument("--url", default=None)

    c = sub.add_parser("companions", help="run subtasks in parallel tabs")
    c.add_argument("tasks", nargs="+")

    b = sub.add_parser("bench", help="run the seat-free Strawberry benchmarks")
    b.add_argument("--tasks", default=None,
                   help="comma-separated ids, e.g. B9,B10,B12 (default: all 9)")
    b.add_argument("--judge", action="store_true",
                   help="also score each report with a separate model pass")
    b.add_argument("--csv", default=None, metavar="PATH", help="write a rubric CSV")
    b.add_argument("--list", action="store_true", help="list the benchmarks and exit")

    ca = sub.add_parser("cache", help="inspect the selector cache")
    ca.add_argument("--domain", default=None)

    m = sub.add_parser("serve-mcp", help="expose the browser to Claude over MCP stdio")
    m.add_argument("--live", action="store_true",
                   help="permit real-money trades. This is the human's authorization, "
                        "given here and not obtainable mid-conversation. The demo-"
                        "evidence gate still applies.")
    m.add_argument("--budget", type=float, default=0.0, metavar="AMOUNT",
                   help="with --live, the total stake allowed for this whole session")
    m.add_argument("--max-stake-pct", type=float, default=None, metavar="PCT",
                   help="per-trade cap as a percent of balance (default 2)")
    m.add_argument("--max-stake", type=float, default=None, metavar="AMOUNT",
                   help="absolute per-trade cap")
    m.add_argument("--min-expiry", type=int, default=None, metavar="SECONDS",
                   help="refuse contracts shorter than this (default 180)")
    m.add_argument("--url", default=None, help="platform URL override")

    t = sub.add_parser("trade", help="calibrate the platform, or read the journal")
    t.add_argument("action", choices=["calibrate", "stats", "journal", "status"])
    t.add_argument("--mode", choices=["demo", "real"], default="demo")
    t.add_argument("--controls", default=None,
                   help="comma-separated control names to (re)calibrate")
    t.add_argument("--url", default=None, help="platform URL override")
    t.add_argument("--limit", type=int, default=20)

    sub.add_parser("runs", help="list recent runs")
    return p


def config_from(args: argparse.Namespace) -> Config:
    cfg = Config(
        profile=args.profile,
        cdp_url=args.cdp,
        headless=args.headless,
        max_steps=args.max_steps,
        auto_approve=args.auto_approve,
        allowlist=tuple(args.allow),
        max_parallel=args.parallel,
    )
    return cfg.ensure_dirs()


def kvs(pairs: list[str]) -> dict[str, str]:
    out = {}
    for pair in pairs:
        if "=" in pair:
            k, v = pair.split("=", 1)
            out[k.strip()] = v.strip()
    return out


# ---------------------------------------------------------------------- commands
def cmd_doctor(cfg: Config) -> int:
    print("strawmanus doctor\n")
    ok = True

    try:
        import playwright  # noqa: F401
        print("  [ok]   playwright installed")
    except ImportError:
        print("  [FAIL] playwright missing        -> pip install playwright && playwright install chromium")
        ok = False

    try:
        import anthropic  # noqa: F401
        print("  [ok]   anthropic sdk installed")
    except ImportError:
        print("  [warn] anthropic sdk missing     -> pip install anthropic "
              "(only `observe` works without it)")

    print(f"  [{'ok' if cfg.api_key else 'warn'}]   ANTHROPIC_API_KEY "
          f"{'set' if cfg.api_key else 'NOT set -> only `observe` works'}")

    real = real_chrome_profile_dir()
    print(f"  [{'ok' if real else 'warn'}]   real Chrome profile: {real or 'not found'}")
    print(f"  [ok]   strawmanus home:  {cfg.db_path.parent}")
    print(f"  [ok]   cloned profile:   {cfg.user_data_dir}")
    print(f"  [ok]   skills:           {cfg.skills_dir} "
          f"({len(SkillLibrary(cfg.skills_dir).list())} saved)")

    cache = SelectorCache(cfg.db_path)
    print(f"  [ok]   selector cache:   {len(cache.dump())} entries")
    print(f"  [ok]   runs:             {len(MemoryStore(cfg.db_path).recent_runs())} recorded")

    print("\n  attach mode needs Chrome started like this:")
    print(f'    chrome.exe --remote-debugging-port=9222 --user-data-dir="{cfg.user_data_dir}"')
    return 0 if ok else 1


async def cmd_observe(cfg: Config, url: str, screenshot: bool, no_markdown: bool) -> int:
    session = BrowserSession(cfg)
    try:
        await session.start()
        await session.page.goto(url, wait_until="domcontentloaded")
        from .browser.observe import observe
        obs = await observe(session.page, max_interactive=cfg.max_interactive,
                            screenshot=screenshot, tabs=await session.tabs())
        print(obs.render(include_markdown=not no_markdown,
                         max_md=cfg.max_markdown_chars))
        return 0
    finally:
        await session.close()


async def cmd_run(cfg: Config, args: argparse.Namespace) -> int:
    session = BrowserSession(cfg)
    try:
        await session.start()
        llm = LLM(cfg)
        with AgentLoop(cfg, session, llm) as loop:
            print(f"\n▶ {args.task}\n")
            result = await loop.run(args.task, start_url=args.url,
                                    expected_entities=args.expect)
            print("\n" + "=" * 72)
            print(result.report_md)
            print("=" * 72)
            print(f"\n{llm.usage}")
            print(f"selector cache: {loop.cache.stats}")
            if args.save_skill:
                path = loop.save_as_skill(args.save_skill, args.task, kvs(args.param))
                print(f"skill saved: {path}")
        if result.error:
            print(f"\n! {result.error}")
            return 2
        return 0
    finally:
        await session.close()


async def cmd_auth(cfg: Config, url: str) -> int:
    """Dendrite's pattern: human logs in once, cookies persist for later runs."""
    session = BrowserSession(cfg)
    try:
        await session.start()
        target = url if url.startswith("http") else "https://" + url
        await session.page.goto(target, wait_until="domcontentloaded")
        print(f"\n  Log in to {target} in the browser window that just opened.")
        print("  Press Enter here when you are signed in.")
        try:
            input("  ready> ")
        except (EOFError, KeyboardInterrupt):
            print("\n  cancelled")
            return 1
        path = await session.save_storage_state(url.replace("https://", "").split("/")[0])
        print(f"  session saved: {path}")
        print("  cookies also persist in the cloned profile, so `run` is already logged in.")
        return 0
    finally:
        await session.close()


def cmd_skills(cfg: Config, action: str, name: str | None) -> int:
    lib = SkillLibrary(cfg.skills_dir)
    if action == "list":
        skills = lib.list()
        if not skills:
            print("no skills yet — run a task with --save-skill NAME")
            return 0
        for s in skills:
            params = ",".join(s.params) or "-"
            print(f"  {s.name:<28} steps={len(s.steps):<3} runs={s.runs:<3} "
                  f"params={params:<20} domains={','.join(s.domains[:3])}")
        return 0
    if not name:
        print("skills show|delete needs a name")
        return 1
    if action == "show":
        print(lib.load(name).to_json())
        return 0
    print("deleted" if lib.delete(name) else "not found")
    return 0


async def cmd_replay(cfg: Config, args: argparse.Namespace) -> int:
    lib = SkillLibrary(cfg.skills_dir)
    skill = lib.load(args.name)
    session = BrowserSession(cfg)
    try:
        await session.start()
        try:
            llm = LLM(cfg)
            worker = llm.worker_fn()
        except LLMUnavailable:
            llm, worker = None, None   # cache-only replay is a valid mode
        from .browser.actions import BrowserTools
        cache = SelectorCache(cfg.db_path)
        tools = BrowserTools(session, cfg, SelectorResolver(cache, worker),
                             Guard(auto_approve=cfg.auto_approve,
                                   allowlist=cfg.allowlist), llm=worker)
        if args.url:
            await tools.browser_navigate(args.url)
        elif skill.domains:
            await tools.browser_navigate(skill.domains[0])
        out = await lib.replay(skill, tools, kvs(args.arg))
        print(json.dumps(out, indent=2)[:4000])
        print(f"\nselector cache: {cache.stats}")
        if llm:
            print(f"{llm.usage}")
        return 0 if not out["failures"] else 2
    finally:
        await session.close()


async def cmd_companions(cfg: Config, tasks: list[str]) -> int:
    session = BrowserSession(cfg)
    try:
        await session.start()
        llm = LLM(cfg)
        results = await run_companions(cfg, llm, session, tasks)
        for r in results:
            print("\n" + "=" * 72)
            print(r.report_md or f"! {r.error}")
        print(f"\n{llm.usage}")
        return 0
    finally:
        await session.close()


async def cmd_bench(cfg: Config, args: argparse.Namespace) -> int:
    """Strawberry's benchmark suite, minus the three tasks needing a paid seat.

    The agent never grades itself: `--judge` starts a separate model pass that
    sees only the emitted markdown.
    """
    from . import bench

    ids = [t.strip() for t in args.tasks.split(",")] if args.tasks else None
    tasks = bench.select(ids)
    if not tasks:
        print(f"no benchmarks matched {args.tasks!r}")
        return 1

    if args.list:
        for t in tasks:
            print(f"  {t['id']:<5} {t['complexity']:<7} ~{t['minutes']:>2}min  "
                  f"{t['task'][:88]}")
        return 0

    session = BrowserSession(cfg)
    rows: list[dict] = []
    try:
        await session.start()
        llm = LLM(cfg)
        for t in tasks:
            print(f"\n{'=' * 72}\n▶ {t['id']} ({t['complexity']}, ~{t['minutes']}min)"
                  f"\n  {t['task']}\n{'=' * 72}")
            with AgentLoop(cfg, session, llm) as loop:
                result = await loop.run(t["task"], expected_entities=t["expect"])
            check = bench.mechanical_check(t, result.report_md, result)
            row = check.as_row()
            for f in check.findings:
                print(f"  ! {f}")
            if args.judge:
                verdict = await bench.judge(t, result.report_md, llm)
                row["total"] = verdict.get("total")
                row["scores"] = verdict.get("scores")
                print(f"  score {row['total']}/100 — {verdict.get('notes', '')}")
            rows.append(row)
            # Reset the page between benchmarks but never the cookies — on a
            # cloned/real profile that would sign the user out. Use
            # `--profile fresh` when you want a genuinely cold browser.
            await session.page.goto("about:blank")

        print(bench.summarize(rows))
        print(f"\n{llm.usage}")
        if args.csv:
            Path(args.csv).write_text(bench.to_csv(rows), encoding="utf-8")
            print(f"csv written: {args.csv}")
        return 0
    finally:
        await session.close()


def cmd_cache(cfg: Config, domain: str | None) -> int:
    rows = SelectorCache(cfg.db_path).dump(domain)
    if not rows:
        print("selector cache is empty")
        return 0
    for r in rows:
        print(f"  {r['domain']:<24} {r['description'][:34]:<34} "
              f"hits={r['hits']:<4} misses={r['misses']:<3} {r['selector'][:50]}")
    return 0


def cmd_runs(cfg: Config) -> int:
    for r in MemoryStore(cfg.db_path).recent_runs():
        print(f"  #{r['id']:<4} {r['status']:<9} steps={r['steps'] or '-':<4} "
              f"llm={r['llm_calls'] or '-':<5} {r['task'][:52]}")
        if r["report_path"]:
            print(f"        {r['report_path']}")
    return 0


def limits_from(args: argparse.Namespace) -> "RiskLimits":
    from .trading.risk import RiskLimits
    lim = RiskLimits()
    if getattr(args, "max_stake_pct", None) is not None:
        lim.max_stake_pct = args.max_stake_pct / 100.0
    if getattr(args, "max_stake", None) is not None:
        lim.max_stake_abs = args.max_stake
    if getattr(args, "min_expiry", None) is not None:
        lim.min_expiry_s = args.min_expiry
    return lim


def cmd_serve_mcp(cfg: Config, args: argparse.Namespace) -> int:
    from . import mcp_server
    return asyncio.run(mcp_server.serve(cfg, live=args.live, budget=args.budget,
                                        limits=limits_from(args), platform_url=args.url))


async def cmd_trade(cfg: Config, args: argparse.Namespace) -> int:
    """Offline sub-actions read the journal; `calibrate` needs the browser."""
    from .browser.actions import BrowserTools
    from .trading.journal import TradeJournal
    from .trading.olymp import CONTROLS, OlympAdapter
    from .trading.risk import RiskManager

    journal = TradeJournal(cfg.db_path)
    limits = limits_from(args)

    if args.action == "stats":
        print(journal.stats(args.mode).render(limits.min_demo_trades))
        return 0

    if args.action == "journal":
        rows = journal.recent(args.limit, args.mode)
        if not rows:
            print("journal is empty")
            return 0
        for r in rows:
            print(f"#{r['id']:<4} [{r['mode']}] {r['direction']:<5} "
                  f"{r['stake']:>8.2f} @{(r['payout_pct'] or 0) * 100:.0f}% "
                  f"conf {(r['confidence'] or 0) * 100:>3.0f}% -> "
                  f"{r['result'] or '?':<8} {(r['pnl'] or 0):+8.2f}")
            if r["rationale"]:
                print(f"       why: {r['rationale'][:100]}")
        return 0

    if args.action == "status":
        rm = RiskManager(limits, journal, mode=args.mode)
        print(json.dumps(rm.status(), indent=2, default=str))
        return 0

    # --- calibrate: needs a live page and a human at the keyboard --------------
    session = BrowserSession(cfg)
    await session.start()
    cache = SelectorCache(cfg.db_path)
    try:
        worker = LLM(cfg).worker_fn()
    except LLMUnavailable:
        print("calibration needs ANTHROPIC_API_KEY to resolve controls the first time.")
        await session.close()
        return 2
    tools = BrowserTools(session, cfg, SelectorResolver(cache, worker),
                         Guard(auto_approve=True), llm=worker)
    adapter = OlympAdapter(tools, **({"url": args.url} if args.url else {}))

    async def confirm(name: str, desc: str, label: str) -> bool:
        print(f"\n  {name}\n    want: {desc}\n    got : {label}"
              f"\n    (highlighted in magenta in the browser)")
        return input("    correct? [y/N] ").strip().lower() in ("y", "yes")

    try:
        print(await adapter.open())
        print("\nLog in and select the DEMO account before continuing.")
        input("press Enter when the trade panel is visible... ")
        names = [c.strip() for c in args.controls.split(",")] if args.controls \
            else list(CONTROLS)
        results = await adapter.calibrate(confirm, controls=names)
        print("\ncalibration:")
        for name, r in results.items():
            mark = "ok  " if r.get("ok") else "FAIL"
            print(f"  {mark} {name:<15} {r.get('matched') or r.get('why')}")
        bad = [n for n, r in results.items() if not r.get("ok")]
        if bad:
            print(f"\n{len(bad)} unresolved: {', '.join(bad)}\n"
                  f"Run `strawmanus trade calibrate --controls {','.join(bad)}` with the "
                  f"relevant panel open, or use `olymp_probe` from the MCP session to see "
                  f"what the readouts look like.")
            return 1
        view = await adapter.market_view(screenshot=False)
        print("\n" + view.render())
        return 0
    finally:
        cache.close()
        journal.close()
        await session.close()


# -------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to cp1252 and web pages are full of characters it
    # cannot encode; never let a page's text kill the run.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = build_parser().parse_args(argv)
    cfg = config_from(args)

    try:
        if args.cmd == "doctor":
            return cmd_doctor(cfg)
        if args.cmd == "skills":
            return cmd_skills(cfg, args.action, args.name)
        if args.cmd == "cache":
            return cmd_cache(cfg, args.domain)
        if args.cmd == "runs":
            return cmd_runs(cfg)
        if args.cmd == "observe":
            return asyncio.run(cmd_observe(cfg, args.url, args.screenshot,
                                           args.no_markdown))
        if args.cmd == "run":
            return asyncio.run(cmd_run(cfg, args))
        if args.cmd == "auth":
            return asyncio.run(cmd_auth(cfg, args.url))
        if args.cmd == "replay":
            return asyncio.run(cmd_replay(cfg, args))
        if args.cmd == "companions":
            return asyncio.run(cmd_companions(cfg, args.tasks))
        if args.cmd == "bench":
            return asyncio.run(cmd_bench(cfg, args))
        if args.cmd == "serve-mcp":
            return cmd_serve_mcp(cfg, args)
        if args.cmd == "trade":
            return asyncio.run(cmd_trade(cfg, args))
    except SessionError as exc:
        print(f"\nsession error: {exc}", file=sys.stderr)
        return 1
    except LLMUnavailable as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    except BrokenPipeError:
        # `strawmanus observe ... | head` closes the pipe under us; that is not
        # an error worth a traceback.
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
