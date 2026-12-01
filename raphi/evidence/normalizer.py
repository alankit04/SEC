"""Retrieved -> Evidence: wording, figures, source, tier and date. No fetching."""
from __future__ import annotations

import re
from datetime import datetime, timezone

from raphi.evidence.contract import (
    METADATA_ONLY, OK, T1_COMPANY, T4_OTHER, Evidence, Fact, Source,
)
from raphi.evidence.passages import _clip_to_sentences
from raphi.evidence.result import ResolvedEvidence, Retrieved, unavailable_result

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


# ── to Evidence ──────────────────────────────────────────────────────────────

# Structured figures worth carrying as facts: tool field -> (fact name, unit).
_FIELD_FACTS = {
    "price": ("price", ""), "market_cap": ("market_cap", ""), "pe_ratio": ("pe_ratio", "x"),
    "forward_pe": ("forward_pe", "x"), "revenue": ("revenue", ""), "revenue_growth": ("revenue_growth", "%"),
    "net_income": ("net_income", ""), "eps": ("eps", ""), "beta": ("beta", ""),
    "week52_high": ("week52_high", ""), "week52_low": ("week52_low", ""),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _field_facts(payload: dict) -> list[Fact]:
    day = str(payload.get("retrieved_at") or _now())[:10]
    return [Fact(name, float(payload[key]), unit, day) for key, (name, unit) in _FIELD_FACTS.items()
            if isinstance(payload.get(key), (int, float)) and not isinstance(payload.get(key), bool)]


def _xbrl_facts(payload: dict) -> list[Fact]:
    return [Fact(_snake(c["concept"]), float(c["value"]), "", c["period_end"])
            for c in payload.get("citations") or []
            if isinstance(c, dict) and isinstance(c.get("value"), (int, float)) and c.get("period_end")]


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()


def _payload_source(kind: str, packets: list) -> Source:
    found = evidence_sources(packets)
    first = packets[0] if packets else {}
    sec = first.get("source_type") == "sec"
    publisher = "SEC EDGAR" if sec else str(first.get("provider") or first.get("source") or "")
    return Source(found[0]["url"] if found else "", publisher, kind, T1_COMPANY if sec else T4_OTHER)


def _has_tool_error(payload) -> bool:
    return isinstance(payload, dict) and bool(payload.get("error"))


def normalize_tool(got: Retrieved) -> ResolvedEvidence:
    """Any single-payload tool result."""
    result = got.payload
    if _has_tool_error(result):
        return unavailable_result(got.kind, got.subject, "tool_error", str(result["error"]))
    if _is_empty_result(result):
        return unavailable_result(got.kind, got.subject, "empty_result",
                                  f"the {got.kind} lookup returned no substantive content")
    packets = result if isinstance(result, list) else [result]
    packets = [p for p in packets if isinstance(p, dict)]
    text = _summarize(got.kind, got.focus, result)
    metadata_only = _is_metadata_only(result)
    head = packets[0] if packets else {}
    facts = [] if metadata_only else (_xbrl_facts(head) or _field_facts(head))
    item = Evidence(
        id="", kind=got.kind, subject=got.subject, passage=text.split("] ", 1)[-1],
        facts=facts, source=_payload_source(got.kind, packets),
        published_at=str(head.get("as_of") or head.get("retrieved_at") or "")[:10],
        retrieved_at=str(head.get("retrieved_at") or _now()),
        status=METADATA_ONLY if metadata_only else OK)
    return ResolvedEvidence(observation_text=text, packets=packets, metadata_only=metadata_only, items=[item])


def normalize_filing(got: Retrieved) -> ResolvedEvidence:
    if got.unavailable is not None:
        u = got.unavailable
        return unavailable_result(u.kind, u.subject, u.reason, u.detail)
    chosen, passages, exhibit = got.payload["filing"], got.payload["passages"], got.payload["exhibit"]
    meta = f"{chosen.get('form', '')} filed {chosen.get('filed', '')}".strip()
    if exhibit:
        meta += f", exhibit {exhibit['name']}"
    packet = {
        "ticker": got.subject, "form": chosen.get("form"),
        "filed": chosen.get("filed"), "accession": chosen.get("accession"),
        "url": exhibit["url"] if exhibit else _filing_url(chosen),
        "source_type": "sec", "raw_excerpt": passages,
    }
    if exhibit:
        packet["document"] = exhibit["name"]
    item = Evidence(id="", kind=got.kind, subject=got.subject, passage=passages,
                    source=Source(packet["url"], "SEC EDGAR", str(chosen.get("form") or ""), T1_COMPANY),
                    published_at=str(chosen.get("filed") or ""), retrieved_at=_now())
    return ResolvedEvidence(
        observation_text=f"[filing_disclosure | focus: {got.focus}] {meta}\n{passages}",
        packets=[packet], items=[item])


def normalize_web(got: Retrieved) -> ResolvedEvidence:
    result = got.payload if isinstance(got.payload, dict) else {"error": "no result"}
    not_used = list(result.get("not_used") or [])
    if result.get("error"):
        # Nothing on this focus: another focus may still work. A failed search may not.
        reason = "no_matching_passage" if result.get("reason") == "no_web_results" else "tool_error"
        return unavailable_result(got.kind, got.subject, reason, str(result["error"]), not_used)
    packets = result.get("results") or []
    parts = [f"Source {i}: {p['publisher']} (tier {p['tier']}), published {p['published']}, {p['url']}\n{p['raw_excerpt']}"
             for i, p in enumerate(packets, 1)]
    return ResolvedEvidence(
        observation_text=f"[web_research | focus: {got.focus}] {len(packets)} source(s)\n" + "\n\n".join(parts),
        packets=packets, not_used=not_used)
