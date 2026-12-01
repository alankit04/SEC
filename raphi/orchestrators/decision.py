"""The final decision for live questions (D6). Deterministic, and the only place it is made.

CONCLUDED     one explanation left, and at least one valid elimination
WEIGHED       several left; exactly one has two or more independent tier 1-2 supports,
              one of them a figure, and nothing unresolved contradicts it
INSUFFICIENT  everything else"""
from __future__ import annotations

import re
from dataclasses import dataclass

from raphi.evidence.contract import OK, STALE, T2_REGULATOR, document_key
from raphi.orchestrators.validity import span_families

CONCLUDED, WEIGHED, INSUFFICIENT = "CONCLUDED", "WEIGHED", "INSUFFICIENT"
MIN_SUPPORTS = 2
_FIGURE = re.compile(r"[$€£]\s?\d|\d[\d,.]*\s?(%|percent|million|billion|trillion|times|USD|EUR|basis points)|"
                     r"(debt|equity|coverage|expense|income|revenue)[^.]{0,60}\d", re.I)


@dataclass
class Decision:
    status: str
    reason: str
    winner: object = None


def supports(state, hypothesis) -> list[tuple[str, str]]:
    """[(evidence id, quote)] that count: tier 1-2, about what the hypothesis is about."""
    spans = state.grounding_spans.get(hypothesis.id, {}).get("strengthened", {})
    out = []
    for obs_id, span in spans.items():
        item = state.evidence.get(obs_id)
        if (item is not None and item.status in (OK, STALE) and item.source.tier <= T2_REGULATOR
                and set(hypothesis.needs) & set(span_families(span))):
            out.append((obs_id, span))
    return out


def well_supported(state, hypothesis) -> bool:
    found = supports(state, hypothesis)
    documents = {document_key(state.evidence[o].source) for o, _ in found}
    return (len(documents) >= MIN_SUPPORTS
            and any(_FIGURE.search(span) for _, span in found)
            and any(state.evidence[o].status == OK for o, _ in found))


def unresolved(state, hypothesis) -> bool:
    return (any(c["winner"] is None and c["fact"] in hypothesis.needs for c in state.conflicts)
            or any(not c["resolved"] and c["hypothesis"] == hypothesis.id for c in state.contradictions))


def decide(state) -> Decision:
    left = [h for h in state.hypotheses if h.status != "eliminated"]
    eliminated = [h for h in state.hypotheses if h.status == "eliminated"]
    if not left:
        return Decision(INSUFFICIENT, "no_survivors" if eliminated else "no_hypotheses")
    if len(left) == 1:
        return Decision(CONCLUDED, "single_survivor", left[0]) if eliminated else Decision(INSUFFICIENT, "nothing_eliminated")
    strong = [h for h in left if well_supported(state, h)]
    if len(strong) != 1:
        return Decision(INSUFFICIENT, "several_well_supported" if strong else "not_enough_support")
    if unresolved(state, strong[0]):
        return Decision(INSUFFICIENT, "unresolved_contradiction")
    return Decision(WEIGHED, "best_supported", strong[0])
