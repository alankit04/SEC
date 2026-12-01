"""One adapter per tool: retrieve, nothing else. Each returns the tool's own payload (or
why there is none); the normalizer turns it into Evidence. `call_tool` is passed in."""
from __future__ import annotations

import logging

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


# ── trusted web ──────────────────────────────────────────────────────────────

def web_research(request, as_of, call_tool, *, day: str) -> Retrieved:
    # Cached per subject, focus and day (see tool_executor).
    payload = call_tool("web_research", ticker=request.subject,
                        focus=" ".join((request.focus or "").lower().split()), day=day)
    return Retrieved(request.kind, request.subject, request.focus, payload)
