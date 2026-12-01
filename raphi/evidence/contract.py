"""The one evidence contract. Every source, whatever its shape, becomes Evidence before
the reasoning loop sees it."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

OK, STALE, METADATA_ONLY, UNAVAILABLE = "ok", "stale", "metadata_only", "unavailable"
STATUSES = (OK, STALE, METADATA_ONLY, UNAVAILABLE)

# Precedence (D3). Lower wins.
T1_COMPANY = 1      # company-reported: SEC filing text, XBRL
T2_REGULATOR = 2    # regulators, .gov, company investor relations
T3_WIRE = 3         # Reuters, AP, Bloomberg, WSJ, FT
T4_OTHER = 4        # everything else, including market-data vendors


@dataclass
class Fact:
    name: str        # canonical snake_case, e.g. "total_debt"
    value: float
    unit: str
    period: str      # "2025-12-31", "FY2025-12-31", "2026-11-30" ...


@dataclass
class Source:
    url: str
    publisher: str
    doc_type: str
    tier: int


@dataclass
class Evidence:
    id: str
    kind: str
    subject: str
    passage: str     # verbatim text shown to the brain
    facts: list[Fact] = field(default_factory=list)
    source: Source = field(default_factory=lambda: Source("", "", "", T4_OTHER))
    published_at: str = ""
    retrieved_at: str = ""
    status: str = OK
    content_hash: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"invalid evidence status: {self.status!r}")
        if not self.content_hash:
            self.content_hash = content_hash(self.passage)


def content_hash(text: str) -> str:
    return hashlib.sha256(" ".join((text or "").lower().split()).encode()).hexdigest()[:24]


_EDGAR = re.compile(r"sec\.gov/Archives/edgar/data/\d+/(\d{18})", re.I)


def document_key(source: Source) -> str:
    """What makes two items the same underlying document: an EDGAR accession (its text,
    exhibits and XBRL are one document), else the address without query or fragment."""
    m = _EDGAR.search(source.url or "")
    if m:
        return m.group(1)
    return re.split(r"[?#]", source.url or "")[0].rstrip("/").lower() or source.publisher.lower()


# ── precedence ───────────────────────────────────────────────────────────────

WIRES = {"reuters.com": "Reuters", "apnews.com": "AP", "bloomberg.com": "Bloomberg",
         "wsj.com": "The Wall Street Journal", "ft.com": "Financial Times"}
_WIRE_NAMES = {"reuters", "ap", "associated press", "ap news", "the associated press", "bloomberg", "bloomberg news",
               "the wall street journal", "wall street journal", "wsj", "financial times", "ft"}


def tier_of(url: str, *, company: dict | None = None, publisher: str = "") -> int:
    """The tier of the ORIGINAL: a page reached through RAPHI's citation index, or a wire
    story carried by Yahoo, has the tier of whoever published it."""
    from backend import web_research
    host = web_research._host(url)
    if not host:
        return T4_OTHER
    if re.search(r"(^|\.)sec\.gov$", host) and "/archives/edgar/" in url.lower():
        return T1_COMPANY
    trusted = web_research.source_tier(url, company or {"domain": "", "ir_hosts": set()})
    if trusted == 1:
        return T2_REGULATOR
    # source_tier refuses the paid and press-release areas of a wire's own site.
    if trusted == 2 and any(web_research._under(host, d) for d in WIRES):
        return T3_WIRE
    if web_research._under(host, "yahoo.com") and publisher.strip().lower() in _WIRE_NAMES:
        return T3_WIRE
    return T4_OTHER
