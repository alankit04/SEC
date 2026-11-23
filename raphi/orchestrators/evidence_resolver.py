"""Maps an EvidenceRequest (the brain's evidence-ontology action) to concrete
backend tool calls and returns focused, cited evidence. The brain never sees a
tool name — only an evidence kind. 'Nothing more': returns focus-relevant passages,
not document dumps."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from raphi.orchestrators.tool_executor import call_tool

EVIDENCE_KINDS = {
    "filing_disclosure", "financial_fundamentals", "material_events",
    "market_state", "model_signal", "portfolio_context",
}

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


@dataclass
class ResolvedEvidence:
    observation_text: str
    packets: list = field(default_factory=list)


def _summarize(kind: str, focus: str, result) -> str:
    """Compact, focused observation text — never the whole payload."""
    head = f"[{kind} | focus: {focus}] "
    if isinstance(result, dict):
        if result.get("error"):
            return head + f"error: {result['error']}"
        parts = [f"{k}={result[k]}" for k in _SUMMARY_KEYS
                 if k in result and result[k] not in (None, "")]
        return head + "; ".join(parts) if parts else head + str(result)[:600]
    if isinstance(result, list):
        rows = []
        for item in result[:3]:
            if isinstance(item, dict):
                rows.append(item.get("raw_excerpt") or item.get("title") or str(item)[:300])
        return head + " | ".join(rows)
    return head + str(result)[:600]


def _extract_passages(text: str, focus: str, *, window: int = 500, max_passages: int = 4) -> str:
    """Pull windows of text around focus terms — substantive but scoped. Falls back
    to the document's opening prose if no focus term is found."""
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
                a = max(0, i - window // 2)
                b = min(len(text), i + window // 2)
                spans.append(re.sub(r"\s+", " ", text[a:b]).strip())
                used.append(i)
            start = i + len(term)
    if not spans:
        return re.sub(r"\s+", " ", text[:1500]).strip()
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
    result = call_tool("sec_filings", ticker=request.subject)
    if isinstance(result, list):
        filings = [f for f in result if isinstance(f, dict)]
    elif isinstance(result, dict):
        filings = [result]
    else:
        filings = []
    chosen = _pick_filing(filings)

    text = None
    if chosen and chosen.get("accession") and chosen.get("cik"):
        try:
            from backend.edgar_live import get_filing_text
            text = get_filing_text(
                str(chosen["accession"]), str(chosen["cik"]),
                primary_doc=chosen.get("primary_doc"), max_chars=120000)
        except Exception:
            text = None

    if text:
        passages = _extract_passages(text, request.focus)
        meta = f"{chosen.get('form', '')} filed {chosen.get('filed', '')}".strip()
        obs = f"[filing_disclosure | focus: {request.focus}] {meta}\n{passages}"
        packet = {
            "ticker": request.subject, "form": chosen.get("form"),
            "filed": chosen.get("filed"), "accession": chosen.get("accession"),
            "url": chosen.get("sec_url") or chosen.get("documents_url", ""),
            "source_type": "sec", "raw_excerpt": passages,
        }
        return ResolvedEvidence(observation_text=obs, packets=[packet])

    # Fallback: no document text (e.g. metadata-only result or fetch failure).
    return ResolvedEvidence(
        observation_text=_summarize("filing_disclosure", request.focus, result),
        packets=filings)


def resolve(request, state) -> ResolvedEvidence:
    if request.kind not in EVIDENCE_KINDS:
        return ResolvedEvidence(observation_text=f"evidence type {request.kind!r} unavailable")
    if request.kind == "filing_disclosure":
        return _resolve_filing(request)
    tool_name = _KIND_TO_TOOL[request.kind]
    result = call_tool(tool_name, ticker=request.subject)
    packets = result if isinstance(result, list) else [result]
    packets = [p for p in packets if isinstance(p, dict)]
    return ResolvedEvidence(
        observation_text=_summarize(request.kind, request.focus, result),
        packets=packets,
    )
