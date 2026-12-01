"""Between the normalizer and the brain: what may be shown, how current it is, whether it
is already known, and where items disagree. Deterministic; no model."""
from __future__ import annotations

from dataclasses import replace
from datetime import date

from backend.retrieval_guardrail import screen_retrieval_result
from raphi.evidence.contract import OK, STALE, Evidence, content_hash

NEWS_MAX_AGE_DAYS = 90
WEB_MAX_AGE_DAYS = 548      # 18 months
EVENT_MAX_AGE_DAYS = 90     # 8-K: an event, not a period


def guard_text(kind: str, text: str) -> str:
    """The text with anything aimed at the AI reading it redacted."""
    return screen_retrieval_result(kind, {"text": text}).get("text", text)


# ── freshness ────────────────────────────────────────────────────────────────

def _today() -> date:
    return date.today()


def dated_status(published: str, max_age_days: int) -> str:
    """Undated means it cannot be shown to be current."""
    try:
        age = (_today() - date.fromisoformat(published)).days
    except ValueError:
        return STALE
    return OK if 0 <= age <= max_age_days else STALE


def filing_status(form: str, report_date: str, latest: dict, *, filed: str = "") -> str:
    """Stale = not the latest period of its kind. An annual report stays current until the
    next annual report; an interim figure until any newer period is reported. An event
    report (8-K) ages like news. With no filing list to compare to, nothing is stale."""
    base = form.upper().removesuffix("/A")
    if base in ("8-K", "6-K"):
        return dated_status(filed, EVENT_MAX_AGE_DAYS)
    if not report_date or not latest:
        return OK
    newest = latest.get(base, "") if base in ("10-K", "20-F", "40-F") else max(latest.values())
    return STALE if newest and report_date < newest else OK


# ── duplicates ───────────────────────────────────────────────────────────────

def find_duplicate(known: dict, item: Evidence) -> str | None:
    """The id of evidence already held with the same text or the same address."""
    if item.status == "unavailable":
        return None
    for obs_id, held in known.items():
        if held.status != item.status or held.subject != item.subject:   # text never changes standing by merging
            continue
        if held.content_hash == item.content_hash or (item.source.url and held.source.url == item.source.url):
            return obs_id
    return None


def merge(held: Evidence, item: Evidence) -> tuple[Evidence, str]:
    """(held with anything new from item, the text that was new or "")."""
    new = "" if item.passage in held.passage else item.passage
    facts = held.facts + [f for f in item.facts if f not in held.facts]
    passage = f"{held.passage}\n{new}" if new else held.passage
    return replace(held, passage=passage, facts=facts, content_hash=content_hash(passage)), new


# ── disagreement between figures ─────────────────────────────────────────────

TOLERANCE = 0.01


def _period_type(period: str) -> str:
    return period[:2] if period[:2] in ("FY", "Q1", "Q2", "Q3", "Q4") else ""


def numeric_conflicts(evidence: dict) -> list[dict]:
    """Every figure two items disagree on, and which one stands (D3): the higher tier; in
    the same tier the later period; same tier and period is unresolved. Figures for
    different kinds of period (a year, a balance-sheet date) are not comparable."""
    seen, out = [], []
    for obs_id, item in evidence.items():
        if item.status not in (OK, STALE):
            continue
        seen += [(obs_id, item, f) for f in item.facts]
    for i, (id_a, a, fa) in enumerate(seen):
        for id_b, b, fb in seen[i + 1:]:
            if (id_a == id_b or a.subject != b.subject or fa.name != fb.name
                    or _period_type(fa.period) != _period_type(fb.period)
                    or (fa.unit and fb.unit and fa.unit != fb.unit)):
                continue
            if abs(fa.value - fb.value) <= TOLERANCE * max(abs(fa.value), abs(fb.value)):
                continue
            if a.source.tier != b.source.tier:
                winner, why = (id_a if a.source.tier < b.source.tier else id_b), "higher_tier"
            elif fa.period != fb.period:
                winner, why = (id_a if fa.period > fb.period else id_b), "later_period"
            else:
                winner, why = None, "unresolved"
            out.append({"subject": a.subject, "fact": fa.name, "evidence": [id_a, id_b],
                        "values": [fa.value, fb.value], "periods": [fa.period, fb.period],
                        "winner": winner, "resolved_by": why})
    return out
