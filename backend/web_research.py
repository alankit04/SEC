"""Trusted web evidence for the reasoning loop, through Firecrawl search and scrape.

Allow-list, not block-list: a page is used only if its host is tier 1 (SEC, government,
regulators, the company's investor relations) or tier 2 (major news agencies). Every
other domain is refused before it is read, so forums, social media and content farms
need no list of their own. A page must also carry a credible published date, name the
company, speak to the focus, and contain nothing aimed at the AI reading it.
"""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from urllib.parse import urlparse

import httpx

from backend import firecrawl_client
from backend.retrieval_guardrail import screen_retrieval_result

logger = logging.getLogger("raphi.web_research")

MAX_AGE_DAYS = 548          # 18 months
MAX_PAGES = 4
MAX_RESULTS = 3
SEARCH_TIMEOUT_S, SCRAPE_TIMEOUT_S = 18.0, 10.0   # both fit the 30 s evidence limit
_API = "https://api.firecrawl.dev/v2"

TIER2 = {"reuters.com": "Reuters", "apnews.com": "AP", "bloomberg.com": "Bloomberg",
         "wsj.com": "The Wall Street Journal", "ft.com": "Financial Times", "cnbc.com": "CNBC"}
# Regulators and public-utility commissions outside .gov.
REGULATORS = ("finra.org", "nerc.com", "floridapsc.com", "europa.eu", "fca.org.uk", "ofgem.gov.uk",
              "sedarplus.ca", "osc.ca", "gov.uk", "gc.ca", "canada.ca", "gov.au")
# Paid, sponsored or public-submission areas on otherwise trusted hosts.
_UNTRUSTED_PATHS = re.compile(r"/(press-releases?|select|sponsored|brand-?content|partner-?content|comments?)(/|$)", re.I)
_IR_SUBDOMAINS = ("ir.", "investor.", "investors.", "news.", "newsroom.")
_TWO_PART_SUFFIX = re.compile(r"\.(co|com|org|net|gov|ac)\.[a-z]{2}$")


def is_available() -> bool:
    return firecrawl_client.is_available()


# ── which sources are trusted ────────────────────────────────────────────────

def _host(url: str) -> str:
    try:
        parsed = urlparse(str(url or ""))
        if parsed.scheme != "https" or parsed.username or parsed.password:
            return ""
        return (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def _under(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def _registrable(host: str) -> str:
    return ".".join(host.split(".")[-(3 if _TWO_PART_SUFFIX.search(host) else 2):])


def company_hosts(website: str | None, ir_website: str | None = None) -> dict:
    host = (urlparse(str(website or "")).hostname or "").lower()
    domain = _registrable(host) if "." in host else ""
    ir = (urlparse(str(ir_website or "")).hostname or "").lower()
    # Only on the company's own domain: a shared investor-page host serves many companies.
    exact = {ir} if domain and _under(ir, domain) and ir not in (domain, "www." + domain) else set()
    return {"domain": domain, "ir_hosts": exact}


def _is_investor_page(host: str, path: str, company: dict) -> bool:
    domain = company.get("domain")
    if not domain or not _under(host, domain):
        return False
    return (host in company["ir_hosts"] or any(host == sub + domain for sub in _IR_SUBDOMAINS)
            or bool(re.match(r"/(\w+/)?investors?([-/]|$)", path, re.I)))


def source_tier(url: str, company: dict) -> int | None:
    """1, 2, or None (not trusted)."""
    host = _host(url)
    if not host:
        return None
    path = urlparse(url).path or "/"
    if _UNTRUSTED_PATHS.search(path):
        return None
    if (_under(host, "gov") or re.search(r"\.state\.[a-z]{2}\.us$", host)
            or any(_under(host, r) for r in REGULATORS) or _is_investor_page(host, path, company)):
        return 1
    return 2 if any(_under(host, d) for d in TIER2) else None


def publisher_of(url: str) -> str:
    host = _host(url)
    return next((name for d, name in TIER2.items() if _under(host, d)), host.removeprefix("www."))


# ── when it was published ────────────────────────────────────────────────────

_PUBLISHED_KEYS = ("publishedTime", "article:published_time", "datePublished", "published_time",
                   "parsely-pub-date", "dcDate", "dcDateCreated", "dcTermsCreated", "date")
_WRITTEN = re.compile(r"\b([A-Z][a-z]{2,8})\.? (\d{1,2}),? (20\d\d)\b|\b(\d{1,2}) ([A-Z][a-z]{2,8}) (20\d\d)\b")
_HEAD_CHARS = 1500


def _ymd(y, m, d) -> date | None:
    try:
        return date(int(y), int(m), int(d))
    except ValueError:
        return None


def _parse_date(raw, today: date) -> date | None:
    if isinstance(raw, list):
        raw = raw[0] if raw else ""
    text = str(raw or "").strip()
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", text)
    if m:
        return _ymd(*m.groups())
    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})", text)
    if m:
        a, b, y = (int(x) for x in m.groups())
        if a > 12:
            return _ymd(y, b, a)
        return _ymd(y, a, b) if b > 12 else None   # 05/11/2026 could be either: no date
    m = re.match(r"(\d+) (minute|hour|day|week|month)s? ago", text)
    if m:
        days = {"minute": 0, "hour": 0, "day": 1, "week": 7, "month": 30}[m.group(2)] * int(m.group(1))
        return today - timedelta(days=days)
    m = _WRITTEN.search(text)
    if not m:
        return None
    month, day, year = (m.group(1), m.group(2), m.group(3)) if m.group(1) else (m.group(5), m.group(4), m.group(6))
    for form in ("%B", "%b"):
        try:
            return _ymd(year, datetime.strptime(month[:3] if form == "%b" else month, form).month, day)
        except ValueError:
            continue
    return None


def published_date(meta: dict, page: str, today: date) -> date | None:
    """Published, never modified: page metadata, then the address, then a dateline near
    the top. A future date is not credible."""
    candidates = [_parse_date(meta.get(k), today) for k in _PUBLISHED_KEYS if meta.get(k)]
    m = re.search(r"(20\d\d)[-/](\d\d)[-/](\d\d)", urlparse(str(meta.get("url") or "")).path)
    if m:
        candidates.append(_ymd(*m.groups()))
    if not any(candidates):
        candidates.append(_parse_date(page[:_HEAD_CHARS], today) if _WRITTEN.search(page[:_HEAD_CHARS]) else None)
    return next((d for d in candidates if d and d <= today), None)


_YEAR = re.compile(r"(?<![\d$€£.,])((?:19|20)\d\d)(?!\d|[.,]\d|\s*(?:million|billion|trillion))")


def is_historical(focus: str, today: date) -> bool:
    text = focus or ""
    if re.search(r"\b(histor(y|ical|ically)|past decade|years ago|long-term record)\b", text, re.I):
        return True
    oldest = today - timedelta(days=MAX_AGE_DAYS)
    return any(date(int(y), 12, 31) < oldest for y in _YEAR.findall(text))


# ── Firecrawl ────────────────────────────────────────────────────────────────

def _post(path: str, body: dict, timeout: float) -> dict:
    with httpx.Client(timeout=timeout) as client:
        r = client.post(f"{_API}/{path}", json=body,
                        headers={"Authorization": f"Bearer {firecrawl_client._API_KEY}"})
        r.raise_for_status()
        return r.json()


def search(query: str, *, include_domains=None, limit: int = 6, sources=("web",), tbs=None) -> list[dict]:
    """Discovery only (no page content), so untrusted pages are never read."""
    body = {"query": query, "limit": limit, "sources": list(sources)}
    if include_domains:
        body["includeDomains"] = include_domains
    if tbs:
        body["tbs"] = tbs
    data = _post("search", body, SEARCH_TIMEOUT_S).get("data") or {}
    return [{"url": i.get("url", ""), "date": i.get("date")} for kind in ("web", "news") for i in data.get(kind) or []]


def scrape(url: str) -> dict:
    data = _post("scrape", {"url": url, "formats": ["markdown"], "onlyMainContent": True},
                 SCRAPE_TIMEOUT_S).get("data") or {}
    meta = data.get("metadata") or {}
    return {"url": url, "text": data.get("markdown") or "", "meta": meta,
            "final_url": meta.get("url") or meta.get("sourceURL") or url}


def company_profile(ticker: str) -> dict:
    from raphi.memory.ticker_registry import validate_ticker
    name = str(validate_ticker(ticker).get("company_name") or ticker)
    info = {}
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info or {}
    except Exception as exc:
        logger.warning("company website lookup failed: %s", type(exc).__name__)
    return {"name": name, "hosts": company_hosts(info.get("website"), info.get("irWebsite"))}


_SUFFIX = re.compile(r"[\s,]+(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|plc|ag|sa|nv|se|"
                     r"holdings?|group)\.?$", re.I)


def _short_name(name: str) -> str:
    name = re.sub(r"\s*/[^/]*/?\s*$", "", name).strip()
    while _SUFFIX.search(name):
        name = _SUFFIX.sub("", name)
    return name


def _plain(markdown: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", markdown)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"[*_`#>|]+", " ", text)


# ── the research call ────────────────────────────────────────────────────────

def _failed(reason: str, not_used: list, message: str = "no usable web results") -> dict:
    return {"error": message, "reason": reason, "not_used": not_used}


def _choose(found: list[dict], company: dict, *, oldest: date | None, today: date, reject) -> list[dict]:
    """At most MAX_PAGES trusted addresses: tier 1 first, two places kept for tier 2."""
    tiers: dict[int, list[dict]] = {1: [], 2: []}
    seen = set()
    for item in found:
        url = item.get("url", "")
        if url in seen:
            continue
        seen.add(url)
        tier = source_tier(url, company)
        if tier is None:
            reject(url, "not a trusted source")
            continue
        known = _parse_date(item.get("date"), today)
        if known and oldest and known < oldest:
            reject(url, "older than 18 months")
            continue
        tiers[tier].append({**item, "tier": tier})
    first = tiers[1][:MAX_PAGES - min(2, len(tiers[2]))]
    chosen = first + tiers[2][:MAX_PAGES - len(first)]
    return chosen


def research(ticker: str, focus: str, *, today: date | None = None) -> dict:
    """{"results": [...], "not_used": [...]} or {"error", "reason", "not_used"}."""
    from raphi.orchestrators.evidence_resolver import _find_passages, _focus_patterns

    today = today or date.today()
    not_used: list[dict] = []

    def reject(url: str, reason: str) -> None:
        entry = {"source": (urlparse(str(url)).hostname or "unknown"), "reason": reason}
        if entry not in not_used:
            not_used.append(entry)

    if not is_available():
        return _failed("not_configured", not_used, "web research is not configured")
    profile = company_profile(ticker)
    name, company = _short_name(profile["name"]), profile["hosts"]
    historical = is_historical(focus, today)
    oldest = None if historical else today - timedelta(days=MAX_AGE_DAYS)
    tbs = "sbd:0" if historical else f"cdr:1,cd_min:{oldest:%m/%d/%Y},cd_max:{today:%m/%d/%Y}"
    query = f"{name} {' '.join((focus or '').split())}"[:250]
    searches = [dict(query=f"{query} site:gov"),
                dict(query=query, include_domains=list(TIER2), sources=("web", "news"))]
    if company.get("domain"):
        searches.append(dict(query=query, include_domains=[company["domain"]]))

    def run(kw):
        try:
            return search(kw.pop("query"), tbs=tbs, **kw)
        except Exception as exc:
            logger.warning("web search failed: %s", type(exc).__name__)
            return None

    with ThreadPoolExecutor(len(searches)) as pool:
        found = list(pool.map(run, searches))
    if all(f is None for f in found):
        return _failed("search_failed", not_used, "web search failed")
    chosen = _choose([i for f in found if f for i in f], company, oldest=oldest, today=today, reject=reject)

    def read(item):
        try:
            return scrape(item["url"])
        except Exception as exc:
            logger.warning("web page read failed: %s", type(exc).__name__)
            return None

    with ThreadPoolExecutor(MAX_PAGES) as pool:
        pages = list(pool.map(read, chosen))

    terms = len(_focus_patterns(focus)[0])
    mentions = re.compile(rf"\b({re.escape(name)}|{re.escape(ticker)})\b", re.I)
    results = []
    for item, page in zip(chosen, pages):
        url = item["url"]
        if not page or not page["text"].strip():
            reject(url, "could not be read")
            continue
        if source_tier(page["final_url"], company) is None:
            reject(url, "redirected to an untrusted site")
            continue
        raw = {"url": url, "title": str(page["meta"].get("title") or ""), "text": page["text"],
               "site": str(page["meta"].get("ogSiteName") or "")}
        if screen_retrieval_result("web_research", raw) != raw:
            reject(url, "removed: contained instructions aimed at the AI")
            continue
        text = _plain(page["text"])
        published = published_date({"date": item.get("date"), **page["meta"], "url": url}, text, today)
        if published is None:
            reject(url, "no published date")
        elif oldest and published < oldest:
            reject(url, "older than 18 months")
        elif not mentions.search(text) and not mentions.search(raw["title"]):
            reject(url, "does not mention the company")
        else:
            score, passages = _find_passages(text, focus, max_passages=2)
            if score < min(2, max(terms, 1)):
                reject(url, "nothing about the focus")
                continue
            results.append({"ticker": ticker, "url": url, "publisher": publisher_of(url), "title": raw["title"],
                            "published": published.isoformat(), "tier": source_tier(url, company),
                            "source_type": "web", "raw_excerpt": passages})
    results.sort(key=lambda r: r["published"], reverse=True)
    results.sort(key=lambda r: r["tier"])
    if not results:
        return _failed("no_web_results", not_used)
    return {"results": results[:MAX_RESULTS], "not_used": not_used}
