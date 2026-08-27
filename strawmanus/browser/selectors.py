"""Natural-language element selectors with caching and self-healing.

This is Dendrite/Strawberry's biggest structural win over Manus, and the main
cost lever in this project. Dendrite resolved a description like
`click("The new email button")` once, cached the resulting selector, and replayed
it — the cache "will self-heal when the website updates". Manus has no
equivalent: every run re-reads the DOM and re-pays the LLM cost.

Resolution order:
  1. cache hit -> verify fingerprint (tag/role/text) -> use it        (0 LLM calls)
  2. miss or fingerprint mismatch -> LLM picks from the snapshot      (1 LLM call)
  3. write back a durable selector + fresh fingerprint
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlparse

from playwright.async_api import Page

from .observe import Observation

# Build a durable selector for the element carrying data-sm-id=<idx>.
_BUILD_SELECTOR_JS = r"""
(idx) => {
  const el = document.querySelector(`[data-sm-id="${idx}"]`);
  if (!el) return null;
  const esc = (s) => (window.CSS && CSS.escape ? CSS.escape(s) : s.replace(/[^\w-]/g, '\\$&'));
  const q = (s) => s.replace(/"/g, '\\"');

  // A selector built from an element's own stable attributes, or null if it has none.
  const attrSel = (n) => {
    const tag = n.tagName.toLowerCase();
    if (n.id && !/^\d/.test(n.id)) return `#${esc(n.id)}`;
    const tid = n.getAttribute('data-testid') || n.getAttribute('data-test-id');
    if (tid) return `[data-testid="${q(tid)}"]`;
    const nm = n.getAttribute('name');
    if (nm) return `${tag}[name="${q(nm)}"]`;
    const al = n.getAttribute('aria-label');
    if (al && al.length < 60) return `${tag}[aria-label="${q(al)}"]`;
    return null;
  };

  const step = (n, kind) => {
    const tag = n.tagName.toLowerCase();
    const p = n.parentElement;
    if (!p) return tag;
    if (kind === 'child') {
      return `${tag}:nth-child(${Array.from(p.children).indexOf(n) + 1})`;
    }
    const sibs = Array.from(p.children).filter(c => c.tagName === n.tagName);
    return sibs.length > 1 ? `${tag}:nth-of-type(${sibs.indexOf(n) + 1})` : tag;
  };

  // Walk to an anchor that makes the path absolute: a stable ancestor, or <body>.
  // An unanchored relative path is the trap — `div > div > span` matches the first
  // such run anywhere in the document, which is usually somebody else's element.
  const pathFrom = (kind) => {
    const path = [];
    let node = el;
    while (node && node.nodeType === 1) {
      if (node === document.body) { path.unshift('body'); break; }
      const a = (node === el) ? null : attrSel(node);
      if (a) { path.unshift(a); break; }
      path.unshift(step(node, kind));
      if (!node.parentElement) break;
      node = node.parentElement;
    }
    return path.join(' > ');
  };

  const cands = [];
  const own = attrSel(el);
  if (own) cands.push(own);
  const ph = el.getAttribute('placeholder');
  if (ph) cands.push(`${el.tagName.toLowerCase()}[placeholder="${q(ph)}"]`);
  cands.push(pathFrom('type'));   // shorter, survives sibling churn better
  cands.push(pathFrom('child'));  // longest but positionally exact

  // Only a selector that uniquely resolves back to this element is usable. Returning
  // null beats returning a near-miss: a stored selector that points somewhere else
  // reads a wrong number forever, and here that number sizes a trade.
  let chosen = null;
  for (const c of cands) {
    try {
      const found = document.querySelectorAll(c);
      if (found.length === 1 && found[0] === el) { chosen = c; break; }
    } catch (e) { /* invalid selector, skip */ }
  }

  const text = (el.getAttribute('aria-label') || el.value || el.innerText ||
                el.getAttribute('placeholder') || '').replace(/\s+/g, ' ').trim().slice(0, 120);
  return {
    selector: chosen,
    tag: el.tagName.toLowerCase(),
    role: el.getAttribute('role') || '',
    text,
    tried: cands,
  };
}
"""

# Verify a cached selector still points at something that looks the same.
_VERIFY_JS = r"""
({selector}) => {
  let el = null;
  try { el = document.querySelector(selector); } catch (e) { return null; }
  if (!el) return null;
  const r = el.getBoundingClientRect();
  const st = getComputedStyle(el);
  const text = (el.getAttribute('aria-label') || el.value || el.innerText ||
                el.getAttribute('placeholder') || '').replace(/\s+/g, ' ').trim().slice(0, 120);
  return {
    tag: el.tagName.toLowerCase(),
    role: el.getAttribute('role') || '',
    text,
    visible: r.width > 1 && r.height > 1 && st.visibility !== 'hidden' && st.display !== 'none',
    x: Math.round(r.left + r.width / 2),
    y: Math.round(r.top + r.height / 2),
  };
}
"""


def _norm(desc: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", desc.lower()).strip()


def _text_key(text: str) -> str:
    return hashlib.sha1(_norm(text).encode()).hexdigest()[:12]


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


@dataclass
class Resolution:
    index: Optional[int]
    selector: Optional[str]
    x: Optional[int] = None
    y: Optional[int] = None
    source: str = "llm"       # "cache" | "healed" | "llm"
    llm_calls: int = 0
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.index is not None or self.selector is not None


class SelectorCache:
    """SQLite-backed (domain, description) -> selector + fingerprint store."""

    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path))
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS selectors (
                   domain TEXT, desc_norm TEXT, selector TEXT,
                   tag TEXT, role TEXT, text_key TEXT, text_sample TEXT,
                   hits INTEGER DEFAULT 0, misses INTEGER DEFAULT 0,
                   updated REAL,
                   PRIMARY KEY (domain, desc_norm))"""
        )
        self.db.commit()
        self.stats = {"hit": 0, "stale": 0, "healed": 0, "llm": 0}

    def get(self, url: str, desc: str) -> Optional[dict]:
        row = self.db.execute(
            "SELECT selector, tag, role, text_key, text_sample FROM selectors "
            "WHERE domain=? AND desc_norm=?",
            (_domain(url), _norm(desc)),
        ).fetchone()
        if not row:
            return None
        return dict(zip(("selector", "tag", "role", "text_key", "text_sample"), row))

    def put(self, url: str, desc: str, selector: str, tag: str, role: str, text: str) -> None:
        self.db.execute(
            "INSERT INTO selectors (domain, desc_norm, selector, tag, role, text_key, "
            "text_sample, hits, updated) VALUES (?,?,?,?,?,?,?,0,?) "
            "ON CONFLICT(domain, desc_norm) DO UPDATE SET selector=excluded.selector, "
            "tag=excluded.tag, role=excluded.role, text_key=excluded.text_key, "
            "text_sample=excluded.text_sample, updated=excluded.updated",
            (_domain(url), _norm(desc), selector, tag, role, _text_key(text),
             text[:120], time.time()),
        )
        self.db.commit()

    def bump(self, url: str, desc: str, field: str) -> None:
        self.db.execute(
            f"UPDATE selectors SET {field}={field}+1 WHERE domain=? AND desc_norm=?",
            (_domain(url), _norm(desc)),
        )
        self.db.commit()

    def forget(self, url: str, desc: str) -> bool:
        """Drop one entry. Needed when a human rejects a match during calibration —
        a wrong selector left in the cache would be reused forever."""
        cur = self.db.execute("DELETE FROM selectors WHERE domain=? AND desc_norm=?",
                              (_domain(url), _norm(desc)))
        self.db.commit()
        return cur.rowcount > 0

    def dump(self, domain: str | None = None) -> list[dict]:
        q = ("SELECT domain, desc_norm, selector, text_sample, hits, misses, updated "
             "FROM selectors")
        args: tuple = ()
        if domain:
            q += " WHERE domain=?"
            args = (domain,)
        cols = ("domain", "description", "selector", "text", "hits", "misses", "updated")
        return [dict(zip(cols, r)) for r in self.db.execute(q + " ORDER BY hits DESC", args)]

    def close(self) -> None:
        try:
            self.db.close()
        except Exception:
            pass

    def __enter__(self) -> "SelectorCache":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# A resolver callback: (system, user) -> str.  Injected so this module stays
# testable without network access.
LLMFn = Callable[[str, str], Awaitable[str]]

_PICK_SYSTEM = """You map a natural-language element description to an element index.
You are given a list of interactive elements in the format: index[:]<tag>text</tag>
Reply with ONLY a JSON object: {"index": <int>} or {"index": null} if no element matches.
No prose, no code fences."""


class SelectorResolver:
    def __init__(self, cache: SelectorCache, llm: LLMFn | None = None):
        self.cache = cache
        self.llm = llm

    def forget(self, url: str, desc: str) -> bool:
        """Invalidate a cached resolution for this page's domain."""
        return self.cache.forget(url, desc)

    async def resolve(self, page: Page, desc: str, obs: Observation) -> Resolution:
        # ---- 1. cache hit + fingerprint verification -------------------------
        cached = self.cache.get(page.url, desc)
        stale: Optional[Resolution] = None
        if cached and cached["selector"]:
            info = await self._verify(page, cached["selector"])
            if info and info["visible"] and info["tag"] == cached["tag"]:
                hit = Resolution(
                    index=await self._index_of(page, cached["selector"]),
                    selector=cached["selector"],
                    x=info["x"], y=info["y"], source="cache",
                )
                if _text_key(info["text"]) == cached["text_key"] or not cached["text_key"]:
                    self.cache.bump(page.url, desc, "hits")
                    self.cache.stats["hit"] += 1
                    return hit
                # Right tag, still visible, same place — but different text. For a
                # live readout (price, balance, payout, a clock) that is the normal
                # case and not a broken selector, so hold it as a fallback. Prefer a
                # fresh resolve if one is actually available; never throw the only
                # working answer away because the number moved.
                hit.source = "cache-stale"
                stale = hit
            self.cache.bump(page.url, desc, "misses")
            self.cache.stats["stale"] += 1 if stale else 0

        # ---- 2. self-heal / cold resolve via the LLM -------------------------
        if self.llm is None:
            if stale:
                return stale
            return Resolution(None, None, error="no LLM resolver configured "
                                                "and no usable cache entry")
        listing = "\n".join(e.render() for e in obs.elements) or "(none detected)"
        user = (f"Page: {obs.url}\nTitle: {obs.title}\n\nElements:\n{listing}\n\n"
                f"Description: {desc!r}\nWhich index?")
        try:
            raw = await self.llm(_PICK_SYSTEM, user)
        except Exception as exc:
            # A resolver callback that only fails when called (no API key, rate limit,
            # network) must degrade to a cache result, not take down the caller. The
            # whole point of the cache is that the common path needs no model.
            if stale:
                return stale
            return Resolution(None, None,
                              error=f"cache miss and the resolver is unavailable: {exc}")
        index = _parse_index(raw)
        healed = bool(cached)
        self.cache.stats["healed" if healed else "llm"] += 1

        if index is None:
            if stale:
                return stale
            return Resolution(None, None, source="healed" if healed else "llm",
                              llm_calls=1, error=f"no element matched {desc!r}")

        el = obs.by_index(index)
        built = await self._build(page, index)
        if built and built.get("selector"):
            self.cache.put(page.url, desc, built["selector"], built["tag"],
                           built.get("role", ""), built.get("text", ""))
        return Resolution(
            index=index,
            selector=(built or {}).get("selector"),
            x=el.x if el else None, y=el.y if el else None,
            source="healed" if healed else "llm", llm_calls=1,
        )

    # -------------------------------------------------------------- JS helpers
    async def _verify(self, page: Page, selector: str) -> Optional[dict]:
        try:
            return await page.evaluate(_VERIFY_JS, {"selector": selector})
        except Exception:
            return None

    async def _build(self, page: Page, index: int) -> Optional[dict]:
        try:
            return await page.evaluate(_BUILD_SELECTOR_JS, index)
        except Exception:
            return None

    async def _index_of(self, page: Page, selector: str) -> Optional[int]:
        """If the cached selector's element already carries a snapshot index, reuse it."""
        try:
            val = await page.evaluate(
                "(s) => { const e = document.querySelector(s); "
                "return e ? e.getAttribute('data-sm-id') : null; }", selector)
            return int(val) if val is not None else None
        except Exception:
            return None


def _parse_index(raw: str) -> Optional[int]:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        val = json.loads(raw).get("index")
        return int(val) if val is not None else None
    except Exception:
        pass
    m = re.search(r"-?\d+", raw)
    return int(m.group()) if m else None
