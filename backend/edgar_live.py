"""
edgar_live.py — Real-time SEC EDGAR data via public APIs (no API key required).

Endpoints used:
  - data.sec.gov/submissions/CIK{cik}.json  → all filings for a company
  - efts.sec.gov/LATEST/search-index        → full-text search (8-K, Form 4, etc.)
  - www.sec.gov/Archives/edgar/data/...     → actual filing document text

All requests are rate-limited to ≤10 req/s per SEC EDGAR guidelines.
"""

from __future__ import annotations

import html
import re
import time
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional
from functools import lru_cache

import httpx

logger = logging.getLogger("raphi.edgar_live")

# SEC guidelines: max 10 requests/second, User-Agent required
_HEADERS = {
    "User-Agent": "RAPHI-Investment-Platform contact@raphi.ai",
    "Accept-Encoding": "gzip, deflate",
}
_RATE_LIMIT_SLEEP = 0.12   # 120 ms between requests → ~8 req/s (under 10 limit)

# Cache TTLs (seconds)
_SUBMISSION_TTL   = 300    # 5 minutes — always fetch near-fresh filings
_FILING_TEXT_TTL  = 600    # 10 minutes — filing prose is stable but respect server load
_SEARCH_TTL       = 120    # 2 minutes

_MAX_RETRIES = 3
_RETRY_BASE  = 1.0   # seconds; doubled each retry on 429

_cache: dict[str, tuple[float, object]] = {}
_last_request_ts = 0.0
_rate_lock = __import__("threading").Lock()


def _rate_limit() -> None:
    global _last_request_ts
    with _rate_lock:
        elapsed = time.monotonic() - _last_request_ts
        if elapsed < _RATE_LIMIT_SLEEP:
            time.sleep(_RATE_LIMIT_SLEEP - elapsed)
        _last_request_ts = time.monotonic()


def _cached(key: str, ttl: int):
    entry = _cache.get(key)
    if entry and (time.time() - entry[0]) < ttl:
        return entry[1]
    return None


def _store(key: str, value) -> None:
    _cache[key] = (time.time(), value)


def _get(url: str, params: dict | None = None, timeout: float = 30.0) -> dict | list | None:
    """GET with rate limiting, 429 back-off retry, and error handling. Returns parsed JSON or None."""
    for attempt in range(_MAX_RETRIES):
        _rate_limit()
        try:
            with httpx.Client(headers=_HEADERS, timeout=timeout, follow_redirects=True) as client:
                resp = client.get(url, params=params)
                if resp.status_code == 429:
                    wait = float(resp.headers.get("Retry-After", _RETRY_BASE * (2 ** attempt)))
                    logger.warning("EDGAR 429 — waiting %.1fs (attempt %d/%d): %s", wait, attempt + 1, _MAX_RETRIES, url)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            logger.warning("EDGAR HTTP %s for %s", exc.response.status_code, url)
            return None
        except Exception as exc:
            logger.warning("EDGAR request failed: %s — %s", url, exc)
            return None
    logger.warning("EDGAR gave up after %d retries (429): %s", _MAX_RETRIES, url)
    return None


# ---------------------------------------------------------------------------
# CIK resolution
# ---------------------------------------------------------------------------

def _cik_from_ticker(ticker: str) -> str | None:
    """
    Try to resolve a CIK from ticker via local company_tickers.json or EDGAR search.
    Returns zero-padded 10-digit CIK string or None.
    """
    from pathlib import Path
    try:
        from paths import COMPANY_TICKERS_FILE
    except ImportError:
        from backend.paths import COMPANY_TICKERS_FILE

    # 1. Local company_tickers.json (fast path)
    ticker_upper = ticker.strip().upper()
    try:
        with open(COMPANY_TICKERS_FILE, "r") as f:
            data = json.load(f)
        for entry in data.values():
            if str(entry.get("ticker", "")).upper() == ticker_upper:
                return str(entry["cik_str"]).zfill(10)
    except Exception:
        pass

    # 2. EDGAR full-text company search (fallback)
    result = _get(
        "https://efts.sec.gov/LATEST/search-index",
        params={"q": f'"{ticker_upper}"', "dateRange": "custom",
                "startdt": "2020-01-01", "forms": "10-K", "hits.hits._source": "entity_name,file_num"},
    )
    if result:
        hits = (result.get("hits") or {}).get("hits") or []
        if hits:
            src = hits[0].get("_source") or {}
            entity_id = hits[0].get("_id", "")
            # _id format: {cik}-{accession}
            cik_part = entity_id.split("-")[0] if "-" in entity_id else ""
            if cik_part.isdigit():
                return cik_part.zfill(10)

    return None


# ---------------------------------------------------------------------------
# Recent filings from company submissions
# ---------------------------------------------------------------------------

_COMPANY_FACTS_TTL = 6 * 60 * 60   # facts change only when a company files


def get_company_facts(ticker: str, *, cik: str | None = None) -> dict | None:
    """All XBRL facts a company has filed (data.sec.gov companyfacts). Every fact
    carries its own `filed` date, which is what makes point-in-time reads possible."""
    cache_key = f"companyfacts:{ticker.upper()}"
    cached = _cached(cache_key, _COMPANY_FACTS_TTL)
    if cached is not None:
        return cached  # type: ignore[return-value]
    resolved_cik = cik or _cik_from_ticker(ticker)
    if not resolved_cik:
        return None
    data = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{resolved_cik}.json")
    if isinstance(data, dict):
        _store(cache_key, data)
        return data
    return None


def _older_submission_pages(data: dict, start: str, end: str) -> list[dict]:
    """EDGAR keeps only a company's newest filings in `filings.recent`; older ones
    live in extra page files listed under `filings.files`, each with the date range
    it covers. Fetch only the pages whose range overlaps [start, end]."""
    pages = []
    for entry in (data.get("filings") or {}).get("files") or []:
        name = str(entry.get("name") or "")
        page_from = str(entry.get("filingFrom") or "")
        page_to = str(entry.get("filingTo") or "")
        if not name or page_to < start or (page_from and page_from > end):
            continue
        page = _get(f"https://data.sec.gov/submissions/{name}")
        if isinstance(page, dict):
            pages.append(page)
    return pages


def get_recent_filings(
    ticker: str,
    *,
    cik: str | None = None,
    forms: list[str] | None = None,
    days: int = 90,
    limit: int = 20,
    as_of: str | None = None,
) -> list[dict]:
    """
    Return recent SEC filings for a ticker from EDGAR's submissions API.

    Args:
        ticker: Stock ticker (e.g. "NVDA")
        cik: Optional pre-resolved CIK (10-digit padded). Resolved from ticker if not given.
        forms: List of form types to filter (e.g. ["10-Q", "8-K", "4"]). None = all.
        days: Look back this many days from today (or from as_of when given).
        limit: Max filings to return.
        as_of: Point-in-time bound (YYYY-MM-DD). When given, only filings filed on or
            before this date and within `days` before it are returned, and the older
            submission pages EDGAR keeps outside `filings.recent` are read when they
            overlap that window. Results are newest first.

    Returns:
        List of filing dicts with keys: form, filed, accession, description, cik, ticker,
        sec_url, documents_url.
    """
    cache_key = f"submissions:{ticker}:{','.join(forms or [])}:{days}:{as_of or ''}"
    cached = _cached(cache_key, _SUBMISSION_TTL)
    if cached is not None:
        return cached  # type: ignore[return-value]

    resolved_cik = cik or _cik_from_ticker(ticker)
    if not resolved_cik:
        logger.warning("Could not resolve CIK for %s", ticker)
        return []

    data = _get(f"https://data.sec.gov/submissions/CIK{resolved_cik}.json")
    if not data:
        return []

    filings_data = data.get("filings", {}).get("recent", {})
    if not filings_data:
        return []

    if as_of:
        end = datetime.strptime(as_of, "%Y-%m-%d").date()
        cutoff = (end - timedelta(days=days)).isoformat()
        blocks = [filings_data] + _older_submission_pages(data, cutoff, as_of)
    else:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()
        blocks = [filings_data]

    rows = []
    for block in blocks:
        rows.extend(zip(
            block.get("form", []),
            block.get("filingDate", []),
            block.get("accessionNumber", []),
            block.get("primaryDocument", []),
            block.get("reportDate", []),
        ))
    if as_of:
        # Pages are separate files; merge them newest first before applying limit.
        rows.sort(key=lambda row: row[1], reverse=True)

    results = []

    for form, filed, adsh, primary_doc, report_date in rows:
        if filed < cutoff:
            continue
        if as_of and filed > as_of:
            continue
        if forms and form not in forms:
            continue

        clean_adsh = str(adsh).replace("-", "")
        cik_clean  = str(resolved_cik).lstrip("0")
        documents_url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik_clean}/{clean_adsh}/"
        )
        sec_filing_url = (
            f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
            f"&CIK={resolved_cik}&type={form}&dateb=&owner=include&count=5"
        )

        results.append({
            "ticker":        ticker.upper(),
            "cik":           resolved_cik,
            "form":          form,
            "filed":         filed,
            "report_date":   str(report_date or ""),
            "accession":     str(adsh),
            "primary_doc":   str(primary_doc or ""),
            "documents_url": documents_url,
            "sec_url":       sec_filing_url,
        })

        if len(results) >= limit:
            break

    _store(cache_key, results)
    return results


# ---------------------------------------------------------------------------
# 8-K real-time events
# ---------------------------------------------------------------------------

def get_recent_8k(ticker: str, *, cik: str | None = None, days: int = 30) -> list[dict]:
    """Return the most recent 8-K filings (material events) for a ticker."""
    return get_recent_filings(ticker, cik=cik, forms=["8-K"], days=days, limit=10)


# ---------------------------------------------------------------------------
# Form 4 insider transactions
# ---------------------------------------------------------------------------

def get_form4_transactions(ticker: str, *, cik: str | None = None, days: int = 90) -> list[dict]:
    """Return recent Form 4 insider transactions for a ticker."""
    return get_recent_filings(ticker, cik=cik, forms=["4"], days=days, limit=20)


# ---------------------------------------------------------------------------
# Full-text filing retrieval (risk factors, MD&A prose)
# ---------------------------------------------------------------------------

_HIDDEN_BLOCKS = re.compile(
    r"<(ix:header|style|script|head)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_TAG = re.compile(r"<[^>]+>")


def clean_filing_html(raw: str) -> str:
    """Readable prose from an EDGAR HTML/text document.

    Drops what a reader never sees: the hidden inline-XBRL header (the source of
    `http://fasb.org/us-gaap/...` noise at the top of every iXBRL filing), styles,
    scripts and the <head>. Decodes every HTML entity (named and numeric, e.g.
    &#160; &#8217;) and collapses whitespace."""
    text = _HIDDEN_BLOCKS.sub(" ", raw or "")
    text = _TAG.sub(" ", text)
    text = html.unescape(text).replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


def _get_text(url: str) -> str | None:
    """GET a document body with rate limiting and 429 back-off. None on failure."""
    for attempt in range(_MAX_RETRIES):
        _rate_limit()
        try:
            with httpx.Client(headers=_HEADERS, timeout=30.0, follow_redirects=True) as client:
                resp = client.get(url)
                if resp.status_code == 429:
                    wait = float(resp.headers.get("Retry-After", _RETRY_BASE * (2 ** attempt)))
                    logger.warning("EDGAR 429 — waiting %.1fs (attempt %d/%d): %s",
                                   wait, attempt + 1, _MAX_RETRIES, url)
                    time.sleep(wait)
                    continue
                if resp.status_code == 200:
                    return resp.text
                return None
        except Exception as exc:
            logger.debug("Filing text fetch failed for %s: %s", url, exc)
            return None
    return None


def _archive_base(accession: str, cik: str) -> str:
    clean_adsh = accession.replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{str(cik).lstrip('0')}/{clean_adsh}/"


def _truncate(text: str, max_chars: int | None) -> str:
    if max_chars is None or len(text) <= max_chars:
        return text
    cutoff = text.rfind(". ", 0, max_chars)
    return text[:cutoff + 1] if cutoff > 0 else text[:max_chars]


def get_filing_text(
    accession: str,
    cik: str,
    *,
    primary_doc: str | None = None,
    max_chars: int | None = 8000,
) -> str | None:
    """
    Fetch the text of a filing's main document.
    Returns up to max_chars of clean text (the full text when max_chars is None),
    or None if unavailable. Tries the primary document, then the accession-named
    .htm, then the full-submission .txt.
    """
    cache_key = f"text:{accession}:{primary_doc or ''}"
    text = _cached(cache_key, _FILING_TEXT_TTL)
    if text is None:
        base_url = _archive_base(accession, cik)
        clean_adsh = accession.replace("-", "")
        urls_to_try = [
            base_url + (primary_doc or f"{clean_adsh}.htm"),
            base_url + clean_adsh + ".htm",
            base_url + clean_adsh + ".txt",
        ]
        for url in urls_to_try:
            raw = _get_text(url)
            if raw:
                text = clean_filing_html(raw)
                if text:
                    break
        if not text:
            return None
        _store(cache_key, text)   # full text cached; length is applied per request
    return _truncate(text, max_chars)


def get_document_text(accession: str, cik: str, name: str) -> str | None:
    """Full clean text of one named document in a filing (e.g. an exhibit).
    No fallback to other documents: an exhibit is either read or it is not."""
    cache_key = f"doc:{accession}:{name}"
    cached = _cached(cache_key, _FILING_TEXT_TTL)
    if cached is not None:
        return cached  # type: ignore[return-value]
    raw = _get_text(_archive_base(accession, cik) + name)
    if not raw:
        return None
    text = clean_filing_html(raw)
    _store(cache_key, text)
    return text


def get_filing_documents(accession: str, cik: str) -> list[dict]:
    """Every document in a filing, from its index.json: [{name, size, url}]."""
    base_url = _archive_base(accession, cik)
    index = _get(base_url + "index.json")
    if not isinstance(index, dict):
        return []
    items = (index.get("directory") or {}).get("item") or []
    docs = []
    for item in items:
        name = str(item.get("name") or "")
        if not name:
            continue
        try:
            size = int(item.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        docs.append({"name": name, "size": size, "url": base_url + name})
    return docs


_TEXT_DOC = re.compile(r"\.(htm|html|txt)$", re.IGNORECASE)
_NOT_SUBSTANTIVE = re.compile(
    r"(index|filingsummary|^r\d+\.htm$|consent|certif|sox|power.?of.?attorney"
    r"|ex-?2[34]|exhibit-?2[34]|ex-?3[12]|exhibit-?3[12])",
    re.IGNORECASE,
)
MAX_EXHIBITS_SEARCHED = 3


def substantive_exhibits(documents: list[dict], primary_doc: str | None,
                         *, limit: int = MAX_EXHIBITS_SEARCHED) -> list[dict]:
    """Exhibits that carry disclosure text — annual information forms, MD&A,
    annual-report exhibits (EX-13), press releases (EX-99) — largest first.
    Skips the main document, the full-submission .txt, index and XBRL viewer
    pages (R1.htm...), consents (EX-23), powers of attorney (EX-24),
    certifications (EX-31/32), images, spreadsheets and archives."""
    primary = (primary_doc or "").lower()
    keep = []
    for doc in documents:
        name = doc["name"]
        low = name.lower()
        if low == primary or not _TEXT_DOC.search(name) or _NOT_SUBSTANTIVE.search(low):
            continue
        if low.endswith(".txt") and re.match(r"^\d{10}-\d{2}-\d{6}\.txt$", low):
            continue   # the full submission: every document concatenated
        keep.append(doc)
    keep.sort(key=lambda d: d.get("size") or 0, reverse=True)
    return keep[:limit]


# ---------------------------------------------------------------------------
# EFTS full-text search (searches content of all EDGAR filings)
# ---------------------------------------------------------------------------

def search_filings_fulltext(
    query: str,
    *,
    ticker: str | None = None,
    forms: list[str] | None = None,
    days: int = 90,
    limit: int = 10,
) -> list[dict]:
    """
    Search the full text of SEC filings via EDGAR's EFTS search API.

    Args:
        query: Search query string (e.g. "artificial intelligence risk factors")
        ticker: Optional ticker to restrict results to one company
        forms: Optional list of form types (e.g. ["10-Q", "8-K"])
        days: Look back this many calendar days
        limit: Max results

    Returns:
        List of dicts with: entity_name, form, filed, report_date, accession, cik, document,
        url, documents_url, excerpt (EDGAR's own description; the search returns no text)
    """
    cache_key = f"efts:{query}:{ticker}:{','.join(forms or [])}:{days}:{limit}"
    cached = _cached(cache_key, _SEARCH_TTL)
    if cached is not None:
        return cached  # type: ignore[return-value]

    today = datetime.now(timezone.utc).date()
    phrase = " ".join(str(query or "").split()).replace('"', "")
    params: dict = {"dateRange": "custom", "startdt": (today - timedelta(days=days)).isoformat(),
                    "enddt": today.isoformat()}
    if ticker:
        cik = _cik_from_ticker(ticker)
        if not cik:
            return []
        params["ciks"] = cik
    if forms:
        params["forms"] = ",".join(forms)

    hits: list[dict] = []
    # The exact phrase first; if nothing uses it, filings containing all of its words.
    for q in ([f'"{phrase}"', phrase] if " " in phrase else [phrase]):
        data = _get("https://efts.sec.gov/LATEST/search-index", params={**params, "q": q})
        hits = (((data or {}).get("hits") or {}).get("hits") or []) if isinstance(data, dict) else []
        if hits:
            break

    results = []
    for hit in hits[:limit]:
        src = hit.get("_source") or {}
        accession, _, document = str(hit.get("_id", "")).partition(":")   # accession:document
        ciks = src.get("ciks") or []
        cik_str = params["ciks"] if params.get("ciks") in ciks else (ciks[0] if ciks else "")
        names = src.get("display_names") or []
        name = next((n for n in names if cik_str and cik_str in n), names[0] if names else "")
        folder = _archive_base(accession, cik_str) if accession and cik_str else ""
        results.append({
            "entity_name":   name,
            "ticker":        ticker.upper() if ticker else "",
            "form":          src.get("form", ""),
            "filed":         src.get("file_date", ""),
            "report_date":   src.get("period_ending") or "",
            "period":        src.get("period_ending") or "",
            "accession":     accession,
            "cik":           cik_str,
            "document":      document,
            "file_type":     src.get("file_type", ""),
            "documents_url": folder,
            "url":           folder + document if folder and document else folder,
            "excerpt":       src.get("file_description") or "",
        })

    _store(cache_key, results)
    return results


# ---------------------------------------------------------------------------
# Convenience: get structured recent-activity summary for a ticker
# ---------------------------------------------------------------------------

def get_ticker_live_summary(
    ticker: str,
    *,
    cik: str | None = None,
    days: int = 60,
    as_of: str | None = None,
) -> dict:
    """
    One-call method: returns a structured dict with recent 8-Ks, insider Form 4s,
    and the most recent 10-Q/10-K filings for a ticker.

    Used by the chat pipeline to inject real-time SEC evidence into LLM context.
    With as_of, every list is bounded to the `days` before that date.
    """
    resolved_cik = cik or _cik_from_ticker(ticker)

    # All three in sequence (rate-limited inside each call)
    # Foreign private issuers file 20-F / 40-F annual reports and 6-K current reports.
    annual_quarterly = get_recent_filings(
        ticker, cik=resolved_cik, forms=["10-K", "10-Q", "20-F", "40-F"], days=days, limit=5,
        as_of=as_of,
    )
    events_8k = get_recent_filings(
        ticker, cik=resolved_cik, forms=["8-K", "6-K"], days=days, limit=10, as_of=as_of
    )
    form4_list = get_recent_filings(
        ticker, cik=resolved_cik, forms=["4"], days=days, limit=20, as_of=as_of
    )

    return {
        "ticker":            ticker.upper(),
        "cik":               resolved_cik or "unknown",
        "period_days":       days,
        "filings":           annual_quarterly,
        "material_events":   events_8k,
        "insider_transactions": form4_list,
        "retrieved_at":      datetime.now(timezone.utc).isoformat(),
    }
