"""One adapter per tool: retrieve, nothing else. Each returns the tool's own payload (or
why there is none); the normalizer turns it into Evidence. `call_tool` is passed in."""
from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor

from raphi.evidence.passages import _find_passages, _is_strong_match
from raphi.evidence.result import EvidenceUnavailable, Retrieved

logger = logging.getLogger(__name__)

# Point-in-time lookback windows (days before state.as_of). 400 days reaches the
# last annual report before the date; 90 days matches the live material-events view.
AS_OF_FILING_DAYS = 400
AS_OF_EVENT_DAYS = 90


def _none(request, reason: str, detail: str = "", not_used=()) -> Retrieved:
    return Retrieved(request.kind, request.subject, request.focus, not_used=list(not_used),
                     unavailable=EvidenceUnavailable(request.kind, request.subject, reason, detail))


# ── filings ──────────────────────────────────────────────────────────────────

def _pick_filing(filings: list[dict]) -> dict | None:
    # Annual reports first (domestic 10-K, foreign 20-F / 40-F), then interim, then
    # current reports.
    for form in ("10-K", "20-F", "40-F", "10-Q", "8-K", "6-K"):
        for f in filings:
            if str(f.get("form", "")).upper() == form and f.get("accession"):
                return f
    for f in filings:
        if f.get("accession"):
            return f
    return filings[0] if filings else None


def filing_text(request, as_of, call_tool) -> Retrieved:
    """sec_filings + the filing document (and its exhibits) -> passages on the focus."""
    kind, subject = "filing_disclosure", request.subject
    if as_of:
        # Periodic reports only (domestic 10-K/10-Q, foreign 20-F/40-F): 8-Ks and
        # 6-Ks are material_events, and including them lets a burst of current
        # reports push the annual report out of the newest-N window.
        result = call_tool("sec_filings", ticker=subject, as_of=as_of,
                           days=AS_OF_FILING_DAYS, forms=["10-K", "10-Q", "20-F", "40-F"])
    else:
        result = call_tool("sec_filings", ticker=subject)
    if isinstance(result, list):
        filings = [f for f in result if isinstance(f, dict) and not f.get("error")]
    elif isinstance(result, dict) and not result.get("error"):
        filings = [result]
    else:
        filings = []
    if not filings:
        detail = ""
        if isinstance(result, dict) and result.get("error"):
            detail = str(result["error"])
        elif isinstance(result, list):
            errors = [str(f["error"]) for f in result if isinstance(f, dict) and f.get("error")]
            detail = errors[0] if errors else ""
        return _none(request, "no_filings",
                            detail or "the filing search returned no filings")

    chosen = _pick_filing(filings)
    if not (chosen and chosen.get("accession") and chosen.get("cik")):
        return _none(request, "filing_not_identifiable",
                            "the filing record carries no accession number or CIK")

    from backend import edgar_live

    accession, cik = str(chosen["accession"]), str(chosen["cik"])
    try:
        # The whole main document is searched: risk factors and MD&A often sit far
        # past any fixed character limit.
        text = edgar_live.get_filing_text(
            accession, cik, primary_doc=chosen.get("primary_doc"), max_chars=None)
    except Exception as exc:
        logger.warning("filing text fetch failed for %s: %r", subject, exc)
        return _none(request, "fetch_failed", f"{type(exc).__name__}: {exc}")

    any_text = bool(text)
    score, passages = _find_passages(text, request.focus) if text else (0, "")
    exhibit = None
    if not _is_strong_match(score, request.focus):
        # No match, or only a weak one (some focus words, not the phrase). A 40-F /
        # 6-K main document is a cover, and some 10-Ks put the MD&A in EX-13: search
        # the exhibits and keep whichever document holds the strongest passage.
        ex_score, ex_passages, ex_doc, exhibit_text = _search_exhibits(
            edgar_live, accession, cik, chosen.get("primary_doc"), request.focus, subject)
        any_text = any_text or exhibit_text
        if ex_score > score:
            score, passages, exhibit = ex_score, ex_passages, ex_doc

    if not any_text:
        return _none(request, "no_filing_text",
                            "the filing and its exhibits returned no text")
    if not passages:
        return _none(request, "no_matching_passage",
                            f"no passage in the filing or its exhibits mentions the focus "
                            f"{request.focus!r}")

    return Retrieved(kind, subject, request.focus,
                     {"filing": chosen, "passages": passages, "exhibit": exhibit})


def _search_exhibits(edgar_live, accession: str, cik: str, primary_doc, focus: str,
                     subject: str) -> tuple[int, str, dict | None, bool]:
    """Search the filing's substantive exhibits, largest first, for the focus.
    Returns (best score, its passages, its exhibit or None, whether any exhibit had
    text). Stops early on a strong match. An exhibit that fails to load is skipped,
    never fatal."""
    try:
        exhibits = edgar_live.substantive_exhibits(
            edgar_live.get_filing_documents(accession, cik), primary_doc)
    except Exception as exc:
        logger.warning("exhibit listing failed for %s: %r", subject, exc)
        return 0, "", None, False
    best = (0, "", None)
    had_text = False
    for exhibit in exhibits:
        try:
            text = edgar_live.get_document_text(accession, cik, exhibit["name"])
        except Exception as exc:
            logger.warning("exhibit fetch failed for %s %s: %r", subject, exhibit["name"], exc)
            continue
        if not text:
            continue
        had_text = True
        score, passages = _find_passages(text, focus)
        if score > best[0]:
            best = (score, passages, exhibit)
        if _is_strong_match(score, focus):
            break
    return best[0], best[1], best[2], had_text


# ── single-call tools ────────────────────────────────────────────────────────

def _single(tool: str):
    """A tool called with the subject (and the date bound, when there is one)."""
    def retrieve(request, as_of, call_tool) -> Retrieved:
        bound = {"as_of": as_of, "days": AS_OF_EVENT_DAYS} if as_of else {}
        return Retrieved(request.kind, request.subject, request.focus,
                         call_tool(tool, ticker=request.subject, **bound))
    return retrieve


def _dated(live_tool: str, dated_tool: str):
    """Live figures now; a point-in-time source when the question is dated."""
    def retrieve(request, as_of, call_tool) -> Retrieved:
        payload = (call_tool(dated_tool, ticker=request.subject, as_of=as_of) if as_of
                   else call_tool(live_tool, ticker=request.subject))
        return Retrieved(request.kind, request.subject, request.focus, payload)
    return retrieve


financial_fundamentals = _dated("stock_detail", "xbrl_fundamentals")
market_state = _dated("stock_detail", "price_history")
material_events = _single("edgar_live_summary")
model_signal = _single("ml_signal")
portfolio_context = _single("portfolio_snapshot")


# ── debt and leverage (XBRL) ─────────────────────────────────────────────────

_PERIODIC = ["10-K", "10-Q", "20-F", "40-F"]


def latest_periods(call_tool, subject: str) -> dict:
    """{form: report date of the newest one}; {} when the filing list is unavailable."""
    filings = call_tool("sec_filings", ticker=subject, forms=_PERIODIC, days=AS_OF_FILING_DAYS)
    newest: dict[str, str] = {}
    for f in filings if isinstance(filings, list) else []:
        if isinstance(f, dict) and f.get("form") and f.get("report_date"):
            newest[f["form"]] = max(newest.get(f["form"], ""), f["report_date"])
    return newest


def debt_and_leverage(request, as_of, call_tool) -> Retrieved:
    payload = call_tool("debt_and_leverage", ticker=request.subject, **({"as_of": as_of} if as_of else {}))
    latest = {} if as_of else latest_periods(call_tool, request.subject)
    return Retrieved(request.kind, request.subject, request.focus, {"result": payload, "latest": latest})


# ── full-text filing search ──────────────────────────────────────────────────

MAX_FILING_HITS = 3


def filing_search(request, as_of, call_tool) -> Retrieved:
    """EDGAR full-text search finds which filings (and exhibits) speak to the focus; each
    one's own text is then read for the passages."""
    hits = call_tool("edgar_search_fulltext", query=request.focus, ticker=request.subject,
                     forms=["10-K", "10-Q", "8-K"], days=AS_OF_FILING_DAYS, limit=10)
    if isinstance(hits, dict) and hits.get("error"):
        return _none(request, "tool_error", str(hits["error"]))
    chosen, seen = [], set()
    for hit in sorted(hits or [], key=lambda h: str(h.get("filed") or ""), reverse=True):
        # Exhibits that are contracts or certifications hold no disclosure.
        usable = re.match(r"(10-[KQ]|8-K|EX-99|EX-13)", str(hit.get("file_type") or hit.get("form") or ""), re.I)
        form = str(hit.get("form") or "").upper()
        # Periodic reports repeat their wording: only the newest of each kind is read.
        key = form if form[:3] == "10-" else hit.get("accession")
        if usable and hit.get("accession") and hit.get("document") and key not in seen:
            seen.add(key)
            chosen.append(hit)
    if not chosen:
        return _none(request, "no_matching_passage", f"no filing in the last {AS_OF_FILING_DAYS} days "
                                                     f"mentions {request.focus!r}")
    from backend import edgar_live

    def read(hit):
        try:
            return edgar_live.get_document_text(hit["accession"], hit["cik"], hit["document"]) or ""
        except Exception as exc:
            logger.warning("filing read failed for %s: %r", request.subject, exc)
            return ""

    chosen = chosen[:MAX_FILING_HITS]
    with ThreadPoolExecutor(len(chosen)) as pool:
        texts = list(pool.map(read, chosen))
    found = []
    for hit, text in zip(chosen, texts):
        _, passages = _find_passages(text, request.focus, max_passages=2) if text else (0, "")
        if passages:
            found.append({**hit, "passages": passages})
    if not found:
        return _none(request, "no_matching_passage", f"no passage on {request.focus!r} could be read")
    return Retrieved(request.kind, request.subject, request.focus,
                     {"hits": found, "latest": latest_periods(call_tool, request.subject)})


# ── news ─────────────────────────────────────────────────────────────────────

def news(request, as_of, call_tool) -> Retrieved:
    return Retrieved(request.kind, request.subject, request.focus,
                     call_tool("stock_news", ticker=request.subject, limit=8))


# ── trusted web ──────────────────────────────────────────────────────────────

def firecrawl_enabled() -> bool:
    """Paid per call, so off unless switched on."""
    return os.environ.get("RAPHI_FIRECRAWL", "").strip().lower() in {"1", "true", "yes", "on"}


def web_research(request, as_of, call_tool, *, day: str) -> Retrieved:
    """RAPHI's own citation index first (a cache); Firecrawl only if it has nothing."""
    focus = " ".join((request.focus or "").lower().split())
    index = call_tool("web_citations", query=focus, ticker=request.subject)
    rows = index.get("results") if isinstance(index, dict) else None
    on_focus = []
    for row in rows or []:
        score, passages = _find_passages(str(row.get("text") or ""), focus, max_passages=2)
        if score and str(row.get("url") or "").startswith("https://"):
            on_focus.append({**row, "passages": passages})
    if on_focus:
        return Retrieved(request.kind, request.subject, request.focus, {"index": on_focus})
    if not firecrawl_enabled():
        return _none(request, "no_matching_passage",
                     "nothing on this focus in the citation index, and live web search is switched off")
    # Cached per subject, focus and day (see tool_executor).
    payload = call_tool("web_research", ticker=request.subject, focus=focus, day=day)
    return Retrieved(request.kind, request.subject, request.focus, payload)
