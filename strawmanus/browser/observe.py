"""Perception: the hybrid observation triple.

This is the core of the Manus/Strawberry fusion.

Manus's browser rules say: only the visible viewport is returned, interactive
elements are formatted `index[:]<tag>text</tag>`, element detection is imperfect
so coordinates remain available as a fallback, and page content is separately
auto-extracted to markdown that "includes text beyond viewport but omits links
and images" — so if the markdown suffices, the agent never scrolls.

We return all three layers from a single snapshot:
  1. [interactive]  indexed, viewport-visible, hit-tested, with bboxes
  2. [markdown]     whole page, links/images stripped, cheap to read
  3. [screenshot]   opt-in / on-failure only (vision costs tokens)
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any, Optional

from playwright.async_api import Page

from ..config import SECRET_HINTS

# --------------------------------------------------------------------------
# Injected JS. Collects interactive elements in the viewport, hit-tests them so
# covered/occluded controls don't get an index, stamps a stable data-sm-id, and
# separately walks the whole document to build link/image-free markdown.
# --------------------------------------------------------------------------
_SNAPSHOT_JS = r"""
(opts) => {
  const MAX = opts.maxInteractive;
  const SEL = [
    'a[href]', 'button', 'input:not([type=hidden])', 'select', 'textarea',
    'summary', '[role=button]', '[role=link]', '[role=checkbox]', '[role=radio]',
    '[role=tab]', '[role=menuitem]', '[role=combobox]', '[role=switch]',
    '[role=option]', '[role=searchbox]', '[role=textbox]', '[onclick]',
    '[contenteditable=""]', '[contenteditable="true"]', '[tabindex]:not([tabindex="-1"])'
  ].join(',');

  const vw = window.innerWidth, vh = window.innerHeight;
  const seen = new Set();
  const out = [];

  const label = (el) => {
    const pick = (s) => (s || '').replace(/\s+/g, ' ').trim();
    let t = pick(el.getAttribute('aria-label'));
    if (!t) t = pick(el.innerText).slice(0, 120);
    if (!t) t = pick(el.getAttribute('placeholder'));
    if (!t) t = pick(el.getAttribute('title'));
    if (!t) t = pick(el.getAttribute('alt'));
    if (!t) t = pick(el.value);
    if (!t) t = pick(el.getAttribute('name'));
    if (!t && el.tagName === 'A') t = pick(el.getAttribute('href')).slice(0, 80);
    return t;
  };

  let idx = 0;
  for (const el of document.querySelectorAll(SEL)) {
    if (out.length >= MAX) break;
    if (seen.has(el)) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    if (r.bottom < 0 || r.top > vh || r.right < 0 || r.left > vw) continue;  // viewport only
    const st = getComputedStyle(el);
    if (st.visibility === 'hidden' || st.display === 'none' || parseFloat(st.opacity) === 0) continue;
    if (el.disabled) continue;

    // hit test: skip controls buried under overlays
    const cx = Math.min(Math.max(r.left + r.width / 2, 1), vw - 1);
    const cy = Math.min(Math.max(r.top + r.height / 2, 1), vh - 1);
    const top = document.elementFromPoint(cx, cy);
    if (top && top !== el && !el.contains(top) && !top.contains(el)) continue;

    seen.add(el);
    el.setAttribute('data-sm-id', String(idx));
    const tag = el.tagName.toLowerCase();
    const type = el.getAttribute('type') || '';
    const isSecret = /pass|otp|cvv|card|pin|secret|token/i.test(
      (el.getAttribute('name') || '') + (el.getAttribute('id') || '') + type);

    out.push({
      index: idx,
      tag,
      type,
      role: el.getAttribute('role') || '',
      text: isSecret ? '' : label(el),
      value: (tag === 'input' || tag === 'textarea') && !isSecret ? (el.value || '') : '',
      secret: isSecret,
      href: tag === 'a' ? (el.getAttribute('href') || '') : '',
      options: tag === 'select'
        ? Array.from(el.options).slice(0, 40).map(o => (o.textContent || '').trim())
        : [],
      x: Math.round(r.left + r.width / 2),
      y: Math.round(r.top + r.height / 2),
      w: Math.round(r.width),
      h: Math.round(r.height),
    });
    idx++;
  }

  // ---- full-page markdown: text beyond the viewport, links/images stripped ----
  const SKIP = new Set(['SCRIPT','STYLE','NOSCRIPT','SVG','CANVAS','IFRAME','NAV','FOOTER','ASIDE','TEMPLATE']);
  const lines = [];
  const walk = (node, depth) => {
    if (depth > 40 || lines.length > 4000) return;
    for (const child of node.childNodes) {
      if (child.nodeType === 3) {
        const t = child.textContent.replace(/\s+/g, ' ').trim();
        if (t) lines.push({ kind: 'text', t });
        continue;
      }
      if (child.nodeType !== 1) continue;
      const el = child;
      if (SKIP.has(el.tagName)) continue;
      const st = getComputedStyle(el);
      if (st.display === 'none' || st.visibility === 'hidden') continue;
      const tag = el.tagName;
      if (/^H[1-6]$/.test(tag)) {
        const t = el.innerText.replace(/\s+/g, ' ').trim();
        if (t) lines.push({ kind: 'h', level: +tag[1], t });
        continue;
      }
      if (tag === 'LI') {
        const t = el.innerText.replace(/\s+/g, ' ').trim();
        if (t) lines.push({ kind: 'li', t });
        continue;
      }
      if (tag === 'TR') {
        const cells = Array.from(el.children).map(c => c.innerText.replace(/\s+/g,' ').trim());
        if (cells.length) lines.push({ kind: 'tr', t: cells.join(' | ') });
        continue;
      }
      if (tag === 'P' || tag === 'BLOCKQUOTE' || tag === 'PRE') {
        const t = el.innerText.replace(/\s+/g, ' ').trim();
        if (t) lines.push({ kind: 'p', t });
        continue;
      }
      walk(el, depth + 1);
    }
  };
  walk(document.body, 0);

  const md = [];
  let last = '';
  for (const l of lines) {
    let s;
    if (l.kind === 'h') s = '#'.repeat(l.level) + ' ' + l.t;
    else if (l.kind === 'li') s = '- ' + l.t;
    else if (l.kind === 'tr') s = '| ' + l.t + ' |';
    else s = l.t;
    if (s && s !== last) { md.push(s); last = s; }
  }

  const doc = document.documentElement;
  return {
    interactive: out,
    markdown: md.join('\n'),
    state: {
      url: location.href,
      title: document.title,
      scrollY: Math.round(window.scrollY),
      scrollH: Math.round(doc.scrollHeight),
      viewportH: vh,
      viewportW: vw,
      page: Math.floor(window.scrollY / Math.max(vh, 1)) + 1,
      pages: Math.max(1, Math.ceil(doc.scrollHeight / Math.max(vh, 1))),
      truncated: out.length >= MAX,
    },
  };
}
"""


@dataclass
class Element:
    index: int
    tag: str
    text: str
    x: int
    y: int
    w: int = 0
    h: int = 0
    type: str = ""
    role: str = ""
    value: str = ""
    href: str = ""
    secret: bool = False
    options: list[str] = field(default_factory=list)

    def render(self) -> str:
        """Manus's serialization: index[:]<tag>text</tag>."""
        tag = self.tag
        if self.tag == "input" and self.type:
            tag = f"input type={self.type}"
        body = self.text
        if self.secret:
            body = "<redacted secret field>"
        elif self.value and self.value != self.text:
            body = f"{self.text} (value: {self.value[:40]})" if self.text else self.value[:40]
        if self.options:
            body += " [" + ", ".join(self.options[:8]) + "]"
        return f"{self.index}[:]<{tag}>{body}</{self.tag}>"


@dataclass
class Observation:
    url: str = ""
    title: str = ""
    elements: list[Element] = field(default_factory=list)
    markdown: str = ""
    state: dict[str, Any] = field(default_factory=dict)
    tabs: list[dict] = field(default_factory=list)
    screenshot_b64: Optional[str] = None
    note: str = ""
    error: str = ""

    def by_index(self, index: int) -> Optional[Element]:
        for e in self.elements:
            if e.index == index:
                return e
        return None

    def render(self, include_markdown: bool = True, max_md: int = 12_000) -> str:
        s = self.state
        head = (
            f"[page] url={self.url} | title={self.title!r} | "
            f"viewport {s.get('page', 1)}/{s.get('pages', 1)} | "
            f"tabs={len(self.tabs) or 1}"
        )
        if self.note:
            head += f" | note={self.note}"
        if self.error:
            head += f" | ERROR={self.error}"
        parts = [head]

        if self.tabs and len(self.tabs) > 1:
            parts.append("[tabs]\n" + "\n".join(
                f"  {t['index']}{'*' if t['active'] else ' '} {t['title'][:60]} — {t['url'][:80]}"
                for t in self.tabs))

        if self.elements:
            listing = "\n".join("  " + e.render() for e in self.elements)
            parts.append("[interactive] (viewport only; use index, or "
                         "coordinate_x/coordinate_y for anything missing)\n" + listing)
            if self.state.get("truncated"):
                parts.append("  ...element list truncated; scroll or use browser_find")
        else:
            parts.append("[interactive] none detected — use coordinates or "
                         "browser_console_exec")

        if include_markdown and self.markdown:
            md = self.markdown[:max_md]
            if len(self.markdown) > max_md:
                md += f"\n...[{len(self.markdown) - max_md} more chars truncated]"
            parts.append("[markdown] (whole page, links/images stripped — if this "
                         "answers the question, do not scroll)\n" + md)
        if self.screenshot_b64:
            parts.append("[screenshot] attached")
        return "\n\n".join(parts)


def _redact(text: str) -> str:
    low = text.lower()
    for hint in SECRET_HINTS:
        if hint in low:
            return "<redacted>"
    return text


async def observe(
    page: Page,
    *,
    max_interactive: int = 120,
    screenshot: bool = False,
    tabs: list[dict] | None = None,
    note: str = "",
) -> Observation:
    """Take one hybrid snapshot of the current page."""
    try:
        await page.wait_for_load_state("domcontentloaded", timeout=8000)
    except Exception:
        pass

    try:
        raw = await page.evaluate(_SNAPSHOT_JS, {"maxInteractive": max_interactive})
    except Exception as exc:
        return Observation(url=page.url, error=f"snapshot failed: {exc}", note=note)

    elements = [
        Element(
            index=e["index"], tag=e["tag"], text=_redact(e["text"]), x=e["x"], y=e["y"],
            w=e["w"], h=e["h"], type=e.get("type", ""), role=e.get("role", ""),
            value=e.get("value", ""), href=e.get("href", ""),
            secret=e.get("secret", False), options=e.get("options", []) or [],
        )
        for e in raw["interactive"]
    ]

    obs = Observation(
        url=raw["state"]["url"],
        title=raw["state"]["title"],
        elements=elements,
        markdown=raw["markdown"],
        state=raw["state"],
        tabs=tabs or [],
        note=note,
    )

    if screenshot:
        try:
            png = await page.screenshot(type="jpeg", quality=60, full_page=False)
            obs.screenshot_b64 = base64.b64encode(png).decode()
        except Exception:
            pass
    return obs
