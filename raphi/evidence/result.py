"""What travels between the layers: adapter -> Retrieved -> normalizer -> ResolvedEvidence."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from raphi.evidence.contract import Evidence
from raphi.evidence.passages import _clip_to_sentences

UNAVAILABLE_REASONS = frozenset({
    "no_filings", "filing_not_identifiable", "fetch_failed", "no_filing_text",
    "no_matching_passage", "tool_error", "empty_result", "unknown_kind",
    "not_point_in_time", "timed_out",
})

_DETAIL_LIMIT = 200


@dataclass
class EvidenceUnavailable:
    kind: str
    subject: str
    reason: str
    detail: str = ""


@dataclass
class Retrieved:
    """One adapter call: the tool's own payload, or why there is none."""
    kind: str
    subject: str
    focus: str
    payload: Any = None
    unavailable: EvidenceUnavailable | None = None
    # Found but not used: [{"source", "reason"}].
    not_used: list = field(default_factory=list)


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
    # The same result as contract items (one per source).
    items: list[Evidence] = field(default_factory=list)


def unavailable_observation(unavailable: EvidenceUnavailable) -> str:
    detail = _clip_to_sentences(" ".join((unavailable.detail or "").split()), _DETAIL_LIMIT)
    detail = detail.rstrip(".")
    return (f"[EVIDENCE UNAVAILABLE | {unavailable.kind} | {unavailable.subject}] "
            f"reason: {unavailable.reason}. {detail}. "
            "No evidence was retrieved by this request; do not draw conclusions from it.")


def unavailable_result(kind: str, subject: str, reason: str, detail: str = "", not_used=()) -> ResolvedEvidence:
    marker = EvidenceUnavailable(kind=kind, subject=subject, reason=reason, detail=detail)
    text = unavailable_observation(marker)
    return ResolvedEvidence(observation_text=text, packets=[], unavailable=marker, not_used=list(not_used),
                            items=[Evidence(id="", kind=kind, subject=subject, passage=text, status="unavailable")])
