"""Maps an EvidenceRequest (the brain's evidence-ontology action) to concrete
backend tool calls and returns focused, cited evidence. The brain never sees a
tool name — only an evidence kind. 'Nothing more': returns focus-relevant passages,
not document dumps.

Retrieval fails loudly: when no evidence could be retrieved, the result carries a
typed EvidenceUnavailable and an explicit observation saying so — never metadata
or a cover page dressed up as evidence."""
from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import date

from raphi.orchestrators.tool_executor import call_tool

logger = logging.getLogger(__name__)

EVIDENCE_KINDS = {
    "filing_disclosure", "financial_fundamentals", "material_events",
    "market_state", "model_signal", "portfolio_context", "web_research",
}

# The kinds the reasoning brain may request. model_signal is excluded: it makes a
# hidden extra Claude call (the filing classifier) and returns a directional
# signal, which is not evidence about a disclosure.
BRAIN_OFFERED_KINDS = EVIDENCE_KINDS - {"model_signal"}
# Training and exam runs (fixed answers, usually dated) keep the kinds they were built
# with; today's web would also leak what happened after the question's date.
FIXED_ANSWER_KINDS = BRAIN_OFFERED_KINDS - {"web_research"}

# kind -> backend tool name (filing_disclosure is handled specially below)
_KIND_TO_TOOL = {
    "filing_disclosure":      "sec_filings",
    "financial_fundamentals": "stock_detail",
    "material_events":        "edgar_live_summary",
    "market_state":           "stock_detail",
    "model_signal":           "ml_signal",
    "portfolio_context":      "portfolio_snapshot",
}

# Fields worth surfacing to the brain as observation text (when present).
_SUMMARY_KEYS = (
    "ticker", "name", "sector", "industry", "price", "market_cap", "pe_ratio",
    "forward_pe", "revenue", "revenue_growth", "net_income", "eps", "week52_high",
    "week52_low", "beta", "short_summary", "summary", "direction", "confidence",
    "filing_signal", "filing_reason", "raw_excerpt", "title", "form", "filed",
)

# Keys that only identify a result; a result carrying nothing else is empty.
_IDENTIFIER_KEYS = frozenset({
    "ticker", "name", "source_type", "provider", "retrieved_at", "source",
    "source_name", "symbol", "cik", "company", "company_name", "url",
    "canonical_url", "query_used", "timestamp", "period_days", "days", "as_of",
})

_RECORDS_SHOWN = 5
_RECORDS_NOTE = "Records are filing metadata only; filing text was not retrieved."

UNAVAILABLE_REASONS = frozenset({
    "no_filings", "filing_not_identifiable", "fetch_failed", "no_filing_text",
    "no_matching_passage", "tool_error", "empty_result", "unknown_kind",
    "not_point_in_time", "timed_out",
})

# Point-in-time lookback windows (days before state.as_of). 400 days reaches the
# last annual report before the date; 90 days matches the live material-events view.
AS_OF_FILING_DAYS = 400
AS_OF_EVENT_DAYS = 90

# For an as_of query, numbers come from point-in-time sources: XBRL facts filed by
# as_of, and daily closes ending at as_of (ratios only).
_AS_OF_KIND_TO_TOOL = {
    "financial_fundamentals": "xbrl_fundamentals",
    "market_state":           "price_history",
}

# Kinds that only have a CURRENT data source (the user's live portfolio, the live
# model signal). For an as_of query they fail loudly instead of leaking
# post-as_of information.
NO_POINT_IN_TIME_SOURCE = frozenset({"portfolio_context", "model_signal", "web_research"})

_PASSAGE_LIMIT = 700
_DETAIL_LIMIT = 200


@dataclass
class EvidenceUnavailable:
    kind: str
    subject: str
    reason: str
    detail: str = ""


@dataclass
class ResolvedEvidence:
    observation_text: str
    packets: list = field(default_factory=list)
    unavailable: EvidenceUnavailable | None = None
    # True when the result is only filing-record metadata (form, filed date,
    # accession, ...) with no event or filing text: it may guide the next
    # request but can never ground a hypothesis status change.
    metadata_only: bool = False
    # Found but not shown to the brain: [{"source", "reason"}].
    not_used: list = field(default_factory=list)


_SENTENCE_END = re.compile(r"[.?!](?=\s)|\n")


def _clip_to_sentences(text: str, limit: int) -> str:
    """Clip ``text`` to at most ``limit`` characters without cutting a word.

    Prefers the last complete sentence (terminator ". ", "? ", "! " or newline)
    within the limit; otherwise the last whitespace; only hard-cuts when the
    text has no whitespace at all."""
    text = text or ""
    if len(text) <= limit:
        return text
    # Look one character past the limit so a terminator sitting exactly at the
    # limit (followed by whitespace) still counts as a sentence end.
    window = text[:limit + 1]
    sentence_end = -1
    for m in _SENTENCE_END.finditer(window):
        end = m.end() if m.group() != "\n" else m.start()
        if end <= limit:
            sentence_end = end
    if sentence_end > 0:
        return text[:sentence_end].rstrip()
    ws = max(window.rfind(" "), window.rfind("\t"), window.rfind("\n"))
    if ws > 0:
        return text[:ws].rstrip()
    return text[:limit]


def unavailable_observation(unavailable: EvidenceUnavailable) -> str:
    detail = _clip_to_sentences(" ".join((unavailable.detail or "").split()), _DETAIL_LIMIT)
    detail = detail.rstrip(".")
    return (f"[EVIDENCE UNAVAILABLE | {unavailable.kind} | {unavailable.subject}] "
            f"reason: {unavailable.reason}. {detail}. "
            "No evidence was retrieved by this request; do not draw conclusions from it.")


def _unavailable(kind: str, subject: str, reason: str, detail: str = "") -> ResolvedEvidence:
    marker = EvidenceUnavailable(kind=kind, subject=subject, reason=reason, detail=detail)
    return ResolvedEvidence(observation_text=unavailable_observation(marker),
                            packets=[], unavailable=marker)


def _is_record(item) -> bool:
    return isinstance(item, dict) and ("form" in item or "filed" in item)


def _format_record(rec: dict) -> str:
    form = str(rec.get("form") or "").strip() or "filing"
    text = form
    filed = str(rec.get("filed") or "").strip()
    if filed:
        text += f" filed {filed}"
    report_date = str(rec.get("report_date") or "").strip()
    if report_date:
        text += f" (report date {report_date})"
    accession = str(rec.get("accession") or "").strip()
    if accession:
        text += f", accession {accession}"
    return text


def _record_lines(result: dict) -> list[str]:
    """One line per list-valued field holding filing records (dicts with a
    ``form`` or ``filed`` key), in the dict's key order. Empty list fields are
    listed as zero records only when some other field carries records."""
    record_fields = [k for k, v in result.items()
                     if isinstance(v, list) and v and any(_is_record(i) for i in v)]
    if not record_fields:
        return []
    window = result.get("period_days", result.get("days"))
    window_text = f" in the last {window} days" if window not in (None, "") else ""
    lines = []
    for k, v in result.items():
        if not isinstance(v, list):
            continue
        if not v:
            lines.append(f"{k}: 0 records{window_text}")
            continue
        if k not in record_fields:
            continue
        records = [i for i in v if _is_record(i)]
        shown = "; ".join(_format_record(r) for r in records[:_RECORDS_SHOWN])
        line = f"{k}: {len(records)} record(s){window_text}: {shown}"
        if len(records) > _RECORDS_SHOWN:
            line += f" (+{len(records) - _RECORDS_SHOWN} more)"
        lines.append(line)
    lines.append(_RECORDS_NOTE)
    return lines


def _summarize(kind: str, focus: str, result) -> str:
    """Compact, focused observation text — never the whole payload."""
    head = f"[{kind} | focus: {focus}] "
    if isinstance(result, dict):
        if result.get("error"):
            return head + f"error: {result['error']}"
        parts = []
        for k in _SUMMARY_KEYS:
            if k in result and result[k] not in (None, ""):
                value = result[k]
                if k == "raw_excerpt":
                    value = _clip_to_sentences(str(value), 600)
                parts.append(f"{k}={value}")
        records = _record_lines(result)
        if records:
            return head + "\n".join(["; ".join(parts)] + records if parts else records)
        return head + "; ".join(parts) if parts else head + _clip_to_sentences(str(result), 600)
    if isinstance(result, list):
        rows = []
        for item in result[:3]:
            if isinstance(item, dict):
                if item.get("raw_excerpt"):
                    rows.append(_clip_to_sentences(str(item["raw_excerpt"]), 300))
                elif item.get("title"):
                    rows.append(_clip_to_sentences(str(item["title"]), 300))
                else:
                    rows.append(_clip_to_sentences(str(item), 300))
        return head + " | ".join(rows)
    return head + _clip_to_sentences(str(result), 600)


def _sentence_start(text: str, i: int) -> int:
    """Index just after the sentence boundary preceding position ``i``."""
    start = 0
    for m in _SENTENCE_END.finditer(text, 0, i):
        start = m.end()
    return start


def _sentence_end(text: str, i: int) -> int:
    """Index just after the sentence terminator at or following position ``i``."""
    m = _SENTENCE_END.search(text, i)
    if m is None:
        return len(text)
    return m.end() if m.group() != "\n" else m.start()


# A passage containing the whole focus phrase outranks any passage that only holds
# some of its words; otherwise a passage scores one point per distinct focus word.
PHRASE_SCORE = 10
_MAX_HITS_PER_TERM = 200


def _stem(term: str) -> str:
    """Crude singular form so 'losses'/'loss' and 'risks'/'risk' match each other."""
    if term.endswith("ies") and len(term) > 5:
        return term[:-3]
    if term.endswith("es") and len(term) > 5:
        return term[:-2]
    if term.endswith("s") and len(term) > 4 and not term.endswith("ss"):
        return term[:-1]
    return term


def _focus_patterns(focus: str):
    terms = [t.strip().lower() for t in re.split(r"[\s,;]+", focus) if len(t.strip()) >= 4]
    stems = list(dict.fromkeys(_stem(re.sub(r"[^\w-]", "", t)) for t in terms))
    stems = [s for s in stems if s]
    term_res = [re.compile(rf"\b{re.escape(s)}\w*", re.IGNORECASE) for s in stems]
    phrase_re = (re.compile(r"\b" + r"\w*\W+".join(re.escape(s) for s in stems) + r"\w*",
                            re.IGNORECASE)
                 if len(stems) > 1 else None)
    return term_res, phrase_re


def _passage_at(text: str, i: int, length: int, window: int) -> str:
    a = _sentence_start(text, i)
    if i - a > window // 2:
        # The sentence lead-in is too long to keep the hit inside the capped
        # passage: start at a word boundary near the hit instead.
        ws = text.find(" ", i - window // 2, i)
        a = ws + 1 if ws != -1 else i
    b = _sentence_end(text, i + length)
    return _clip_to_sentences(re.sub(r"\s+", " ", text[a:b]).strip(), _PASSAGE_LIMIT)


def _find_passages(text: str, focus: str, *, window: int = 500,
                   max_passages: int = 4) -> tuple[int, str]:
    """Rank whole-sentence passages around focus matches by relevance.

    Returns (best score, passages joined best-first). Score: PHRASE_SCORE when the
    passage holds the whole focus phrase (singular/plural-insensitive), plus one
    per distinct focus word it contains. (0, "") when no focus word occurs —
    there is no cover-page fallback."""
    term_res, phrase_re = _focus_patterns(focus)
    if not text or not term_res:
        return 0, ""
    hits: list[tuple[int, int]] = []
    if phrase_re is not None:
        hits += [(m.start(), m.end() - m.start())
                 for m in list(phrase_re.finditer(text))[:_MAX_HITS_PER_TERM]]
    for term_re in term_res:
        for n, m in enumerate(term_re.finditer(text)):
            if n >= _MAX_HITS_PER_TERM:
                break
            hits.append((m.start(), m.end() - m.start()))

    candidates = []
    seen_positions: set[int] = set()
    for i, length in sorted(hits):
        if i in seen_positions:
            continue
        seen_positions.add(i)
        passage = _passage_at(text, i, length, window)
        score = sum(1 for term_re in term_res if term_re.search(passage))
        if phrase_re is not None and phrase_re.search(passage):
            score += PHRASE_SCORE
        candidates.append((score, i, passage))

    candidates.sort(key=lambda c: (-c[0], c[1]))
    chosen, used = [], []
    for score, i, passage in candidates:
        if all(abs(i - u) > window for u in used) and passage not in chosen:
            chosen.append(passage)
            used.append(i)
        if len(chosen) >= max_passages:
            break
    if not chosen:
        return 0, ""
    return candidates[0][0], " ... ".join(chosen)


def _is_strong_match(score: int, focus: str) -> bool:
    """Whole phrase for a multi-word focus; any hit for a one-word focus."""
    term_res, phrase_re = _focus_patterns(focus)
    return score >= (PHRASE_SCORE if phrase_re is not None else 1)


def _extract_passages(text: str, focus: str, *, window: int = 500, max_passages: int = 4) -> str:
    """Best-ranked passages for the focus, or "" when no focus word occurs."""
    return _find_passages(text, focus, window=window, max_passages=max_passages)[1]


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


def _filing_url(record: dict) -> str:
    """The filing document itself; else its folder; else EDGAR's filing list."""
    folder = str(record.get("documents_url") or "")
    doc = str(record.get("primary_doc") or "")
    if folder and doc:
        return folder.rstrip("/") + "/" + doc
    return folder or str(record.get("sec_url") or "")


def evidence_sources(packets: list) -> list[dict]:
    """[{label, url}] a reader can open to check the evidence (https only)."""
    sources: list[dict] = []

    def add(label: str, url) -> None:
        url = str(url or "")
        if url.startswith("https://") and all(s["url"] != url for s in sources):
            sources.append({"label": label.strip(), "url": url})

    def add_record(rec: dict, ticker: str) -> None:
        label = f"{rec.get('ticker') or ticker} {_format_record({'form': rec.get('form'), 'filed': rec.get('filed')})}"
        if rec.get("document"):
            label += f", {rec['document']}"
        add(label, rec.get("url") or _filing_url(rec))

    for packet in packets or []:
        if not isinstance(packet, dict):
            continue
        ticker = str(packet.get("ticker") or "")
        if packet.get("source_type") == "web":
            add(f"{packet.get('publisher')}, {packet.get('published')}", packet.get("url"))
            if sources and sources[-1]["url"] == packet.get("url"):
                sources[-1].update({k: packet.get(k) for k in ("publisher", "published", "tier")})
            continue
        if _is_record(packet):
            add_record(packet, ticker)
        if packet.get("quote_url"):
            add(f"{ticker} on Yahoo Finance", packet["quote_url"])
        for value in packet.values():
            if _is_record_list(value):
                for rec in value[:_RECORDS_SHOWN]:
                    add_record(rec, ticker)
    return sources


def _resolve_filing(request, as_of: str | None = None) -> ResolvedEvidence:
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
        return _unavailable(kind, subject, "no_filings",
                            detail or "the filing search returned no filings")

    chosen = _pick_filing(filings)
    if not (chosen and chosen.get("accession") and chosen.get("cik")):
        return _unavailable(kind, subject, "filing_not_identifiable",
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
        return _unavailable(kind, subject, "fetch_failed", f"{type(exc).__name__}: {exc}")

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
        return _unavailable(kind, subject, "no_filing_text",
                            "the filing and its exhibits returned no text")
    if not passages:
        return _unavailable(kind, subject, "no_matching_passage",
                            f"no passage in the filing or its exhibits mentions the focus "
                            f"{request.focus!r}")

    meta = f"{chosen.get('form', '')} filed {chosen.get('filed', '')}".strip()
    if exhibit:
        meta += f", exhibit {exhibit['name']}"
    obs = f"[filing_disclosure | focus: {request.focus}] {meta}\n{passages}"
    packet = {
        "ticker": subject, "form": chosen.get("form"),
        "filed": chosen.get("filed"), "accession": chosen.get("accession"),
        "url": exhibit["url"] if exhibit else _filing_url(chosen),
        "source_type": "sec", "raw_excerpt": passages,
    }
    if exhibit:
        packet["document"] = exhibit["name"]
    return ResolvedEvidence(observation_text=obs, packets=[packet])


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


def _today() -> str:
    return date.today().isoformat()


def _resolve_web(request) -> ResolvedEvidence:
    kind, subject = "web_research", request.subject
    # Cached per subject, focus and day (see tool_executor).
    result = call_tool(kind, ticker=subject, focus=" ".join((request.focus or "").lower().split()), day=_today())
    result = result if isinstance(result, dict) else {"error": "no result"}
    not_used = list(result.get("not_used") or [])
    if result.get("error"):
        # Nothing on this focus: another focus may still work. A failed search may not.
        reason = "no_matching_passage" if result.get("reason") == "no_web_results" else "tool_error"
        out = _unavailable(kind, subject, reason, str(result["error"]))
        out.not_used = not_used
        return out
    packets = result.get("results") or []
    parts = [f"Source {i}: {p['publisher']} (tier {p['tier']}), published {p['published']}, {p['url']}\n{p['raw_excerpt']}"
             for i, p in enumerate(packets, 1)]
    return ResolvedEvidence(
        observation_text=f"[web_research | focus: {request.focus}] {len(packets)} source(s)\n" + "\n\n".join(parts),
        packets=packets, not_used=not_used)


def _is_substantive_value(value) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def _is_substantive_dict(item: dict) -> bool:
    return any(k not in _IDENTIFIER_KEYS and _is_substantive_value(v)
               for k, v in item.items())


def _is_empty_result(result) -> bool:
    if result is None:
        return True
    if isinstance(result, dict):
        return not _is_substantive_dict(result)
    if isinstance(result, list):
        for item in result:
            if isinstance(item, dict):
                if _is_substantive_dict(item):
                    return False
            elif _is_substantive_value(item):
                return False
        return True
    if isinstance(result, str):
        return not result.strip()
    return False


def _is_record_list(value) -> bool:
    return isinstance(value, list) and bool(value) and all(_is_record(i) for i in value)


def _is_metadata_only(result) -> bool:
    """A dict whose only substantive content is filing-record lists.

    Identifier keys are ignored; any other substantive value (a scalar such as
    price or summary text, or a non-record list/dict) means real content."""
    if not isinstance(result, dict):
        return False
    has_records = False
    for k, v in result.items():
        if k in _IDENTIFIER_KEYS or not _is_substantive_value(v):
            continue
        if _is_record_list(v):
            has_records = True
            continue
        return False
    return has_records


DEFAULT_TIMEOUT_S = 30.0


def evidence_timeout_s() -> float:
    try:
        value = float(os.environ.get("RAPHI_EVIDENCE_TIMEOUT_S", "") or DEFAULT_TIMEOUT_S)
    except ValueError:
        return DEFAULT_TIMEOUT_S
    return value if value > 0 else DEFAULT_TIMEOUT_S


def resolve(request, state) -> ResolvedEvidence:
    """Fetch the evidence, bounded in time: a hung source becomes EVIDENCE UNAVAILABLE.
    The abandoned fetch is left on a daemon thread, which cannot block shutdown."""
    limit, box = evidence_timeout_s(), {}

    def work() -> None:
        try:
            box["result"] = _resolve(request, state)
        except BaseException as exc:   # re-raised below, on the caller's thread
            box["error"] = exc

    worker = threading.Thread(target=work, name=f"evidence-{request.kind}", daemon=True)
    worker.start()
    worker.join(limit)
    if "error" in box:
        raise box["error"]
    if "result" in box:
        return box["result"]
    return _unavailable(request.kind, request.subject, "timed_out",
                        f"the source did not answer within {limit:g} seconds")


def _resolve(request, state) -> ResolvedEvidence:
    if request.kind not in EVIDENCE_KINDS:
        return _unavailable(request.kind, request.subject, "unknown_kind",
                            f"evidence type {request.kind!r} is not in the evidence ontology")
    as_of = getattr(state, "as_of", None)
    if request.kind == "filing_disclosure":
        return _resolve_filing(request, as_of)
    if as_of and request.kind in NO_POINT_IN_TIME_SOURCE:
        return _unavailable(request.kind, request.subject, "not_point_in_time",
                            f"no source for {request.kind} as of {as_of} exists yet; "
                            "current data would leak information from after that date")
    if request.kind == "web_research":
        return _resolve_web(request)
    tool_name = _KIND_TO_TOOL[request.kind]
    if as_of and request.kind in _AS_OF_KIND_TO_TOOL:
        result = call_tool(_AS_OF_KIND_TO_TOOL[request.kind], ticker=request.subject,
                           as_of=as_of)
    elif as_of:
        result = call_tool(tool_name, ticker=request.subject, as_of=as_of,
                           days=AS_OF_EVENT_DAYS)
    else:
        result = call_tool(tool_name, ticker=request.subject)
    if isinstance(result, dict) and result.get("error"):
        return _unavailable(request.kind, request.subject, "tool_error", str(result["error"]))
    if _is_empty_result(result):
        return _unavailable(request.kind, request.subject, "empty_result",
                            f"the {request.kind} lookup returned no substantive content")
    packets = result if isinstance(result, list) else [result]
    packets = [p for p in packets if isinstance(p, dict)]
    return ResolvedEvidence(
        observation_text=_summarize(request.kind, request.focus, result),
        packets=packets,
        metadata_only=_is_metadata_only(result),
    )
