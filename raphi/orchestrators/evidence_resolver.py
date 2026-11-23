"""Maps an EvidenceRequest (the brain's evidence-ontology action) to concrete
backend tool calls and returns focused, cited evidence. The brain never sees a
tool name — only an evidence kind. 'Nothing more': returns focus-relevant passages,
not document dumps.

Retrieval fails loudly: when no evidence could be retrieved, the result carries a
typed EvidenceUnavailable and an explicit observation saying so — never metadata
or a cover page dressed up as evidence."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from raphi.orchestrators.tool_executor import call_tool

logger = logging.getLogger(__name__)

EVIDENCE_KINDS = {
    "filing_disclosure", "financial_fundamentals", "material_events",
    "market_state", "model_signal", "portfolio_context",
}

# The kinds the reasoning brain may request. model_signal is excluded: it makes a
# hidden extra Claude call (the filing classifier) and returns a directional
# signal, which is not evidence about a disclosure.
BRAIN_OFFERED_KINDS = EVIDENCE_KINDS - {"model_signal"}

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
    "canonical_url", "query_used", "timestamp", "period_days", "days",
})

_RECORDS_SHOWN = 5
_RECORDS_NOTE = "Records are filing metadata only; filing text was not retrieved."

UNAVAILABLE_REASONS = frozenset({
    "no_filings", "filing_not_identifiable", "fetch_failed", "no_filing_text",
    "no_matching_passage", "tool_error", "empty_result", "unknown_kind",
})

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


def _extract_passages(text: str, focus: str, *, window: int = 500, max_passages: int = 4) -> str:
    """Pull whole-sentence passages around focus terms — substantive but scoped.
    Returns "" when no focus term is found (there is no cover-page fallback)."""
    terms = [t.strip().lower() for t in re.split(r"[\s,;]+", focus) if len(t.strip()) >= 4]
    low = text.lower()
    spans: list[str] = []
    used: list[int] = []
    for term in terms:
        start = 0
        while len(spans) < max_passages:
            i = low.find(term, start)
            if i == -1:
                break
            if all(abs(i - u) > window for u in used):
                a = _sentence_start(text, i)
                if i - a > window // 2:
                    # The sentence lead-in is too long to keep the hit inside the
                    # capped passage: start at a word boundary near the hit instead.
                    ws = text.find(" ", i - window // 2, i)
                    a = ws + 1 if ws != -1 else i
                b = _sentence_end(text, i + len(term))
                passage = re.sub(r"\s+", " ", text[a:b]).strip()
                spans.append(_clip_to_sentences(passage, _PASSAGE_LIMIT))
                used.append(i)
            start = i + len(term)
    return " ... ".join(spans[:max_passages])


def _pick_filing(filings: list[dict]) -> dict | None:
    for form in ("10-K", "10-Q", "8-K"):
        for f in filings:
            if str(f.get("form", "")).upper() == form and f.get("accession"):
                return f
    for f in filings:
        if f.get("accession"):
            return f
    return filings[0] if filings else None


def _resolve_filing(request) -> ResolvedEvidence:
    kind, subject = "filing_disclosure", request.subject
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

    try:
        from backend.edgar_live import get_filing_text
        text = get_filing_text(
            str(chosen["accession"]), str(chosen["cik"]),
            primary_doc=chosen.get("primary_doc"), max_chars=120000)
    except Exception as exc:
        logger.warning("filing text fetch failed for %s: %r", subject, exc)
        return _unavailable(kind, subject, "fetch_failed", f"{type(exc).__name__}: {exc}")

    if not text:
        return _unavailable(kind, subject, "no_filing_text",
                            "the filing document returned no text")

    passages = _extract_passages(text, request.focus)
    if not passages:
        return _unavailable(kind, subject, "no_matching_passage",
                            f"no passage in the filing mentions the focus {request.focus!r}")

    meta = f"{chosen.get('form', '')} filed {chosen.get('filed', '')}".strip()
    obs = f"[filing_disclosure | focus: {request.focus}] {meta}\n{passages}"
    packet = {
        "ticker": subject, "form": chosen.get("form"),
        "filed": chosen.get("filed"), "accession": chosen.get("accession"),
        "url": chosen.get("sec_url") or chosen.get("documents_url", ""),
        "source_type": "sec", "raw_excerpt": passages,
    }
    return ResolvedEvidence(observation_text=obs, packets=[packet])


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


def resolve(request, state) -> ResolvedEvidence:
    if request.kind not in EVIDENCE_KINDS:
        return _unavailable(request.kind, request.subject, "unknown_kind",
                            f"evidence type {request.kind!r} is not in the evidence ontology")
    if request.kind == "filing_disclosure":
        return _resolve_filing(request)
    tool_name = _KIND_TO_TOOL[request.kind]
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
