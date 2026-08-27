"""Citation ledger — the anti-hallucination contract.

Two research findings converge here.

Manus's info rules: "authoritative data from datasource API > web search > model's
internal knowledge", search results "are not valid sources" so the original page
must be opened, and multiple URLs should be consulted "for comprehensive
information or cross-validation".

Strawberry's published benchmark rubric turns that into scoring: −20 per
hallucinated data point, −10..−15 for unsourced claims, minimum 2 source URLs per
fact, and three confidence tiers (High = 2+ official sources, Medium = 1,
Low = inferred).

We enforce it at runtime instead of grading it afterwards: a fact with zero
sources cannot be rendered into a report at all.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable
from urllib.parse import urlparse

# Domains that only ever yield snippets — never acceptable as a source of record.
SNIPPET_DOMAINS = (
    "google.com", "bing.com", "duckduckgo.com", "search.brave.com",
    "baidu.com", "yandex.com", "ecosia.org", "startpage.com",
)

# Aggregators are usable but rank below a primary/official source.
AGGREGATOR_DOMAINS = ("stackshare.io", "crunchbase.com", "similarweb.com",
                      "statista.com", "wikipedia.org", "g2.com", "reddit.com")

NOT_FOUND = "Not disclosed"


def host(url: str) -> str:
    try:
        return (urlparse(url).netloc or "").lower().removeprefix("www.")
    except Exception:
        return ""


def is_snippet_source(url: str) -> bool:
    h = host(url)
    return any(h == d or h.endswith("." + d) for d in SNIPPET_DOMAINS)


def is_official(url: str, entity: str = "") -> bool:
    """Crude but useful: official = not an aggregator, and ideally the entity's own host."""
    h = host(url)
    if any(h == d or h.endswith("." + d) for d in AGGREGATOR_DOMAINS):
        return False
    if entity:
        token = "".join(c for c in entity.lower() if c.isalnum())[:12]
        if token and token in h.replace("-", ""):
            return True
    return True


@dataclass
class Source:
    url: str
    title: str = ""
    official: bool = True
    at: float = field(default_factory=time.time)


@dataclass
class Fact:
    key: str
    value: Any
    sources: list[Source] = field(default_factory=list)
    entity: str = ""

    @property
    def confidence(self) -> str:
        official = [s for s in self.sources if s.official]
        if len(official) >= 2:
            return "High"
        if len(self.sources) >= 1:
            return "Medium"
        return "Low"

    @property
    def sourced(self) -> bool:
        return len(self.sources) > 0

    def render_value(self) -> str:
        if self.value in (None, "", [], {}):
            return NOT_FOUND
        return str(self.value)


class UnsourcedFactError(RuntimeError):
    """Raised rather than emitting a claim with no source."""


class CitationLedger:
    def __init__(self, min_sources: int = 2, reject_snippets: bool = True):
        self.min_sources = min_sources
        self.reject_snippets = reject_snippets
        self.facts: dict[str, Fact] = {}
        self.rejected: list[dict] = []

    # ------------------------------------------------------------------ record
    def record(self, key: str, value: Any, url: str, title: str = "",
               entity: str = "") -> Fact:
        """Attach a value plus the page it actually came from."""
        if self.reject_snippets and is_snippet_source(url):
            self.rejected.append({"key": key, "url": url,
                                  "why": "search engine result page is not a valid source"})
            url = ""

        fact = self.facts.get(key)
        if fact is None:
            fact = Fact(key=key, value=value, entity=entity)
            self.facts[key] = fact
        elif fact.value in (None, "", [], {}):
            fact.value = value

        if url and not any(s.url == url for s in fact.sources):
            fact.sources.append(Source(url=url, title=title,
                                       official=is_official(url, entity or fact.entity)))
        return fact

    def corroborate(self, key: str, url: str, title: str = "") -> None:
        if key in self.facts:
            self.record(key, self.facts[key].value, url, title)

    # ------------------------------------------------------------------ verdict
    def under_sourced(self) -> list[Fact]:
        return [f for f in self.facts.values() if len(f.sources) < self.min_sources]

    def unsourced(self) -> list[Fact]:
        return [f for f in self.facts.values() if not f.sourced]

    def assert_renderable(self) -> None:
        bad = self.unsourced()
        if bad:
            raise UnsourcedFactError(
                "refusing to render facts with zero sources: "
                + ", ".join(f.key for f in bad[:8])
            )

    def table(self) -> list[dict]:
        rows = []
        for f in self.facts.values():
            rows.append({
                "fact": f.key,
                "value": f.render_value(),
                "confidence": f.confidence,
                "sources": [s.url for s in f.sources],
            })
        return rows

    def merge(self, others: Iterable["CitationLedger"]) -> "CitationLedger":
        for other in others:
            for key, fact in other.facts.items():
                for s in fact.sources:
                    self.record(key, fact.value, s.url, s.title, fact.entity)
                if key not in self.facts:
                    self.facts[key] = fact
            self.rejected.extend(other.rejected)
        return self
