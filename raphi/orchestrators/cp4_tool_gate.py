"""Control Plane 4 — the tool gate for the owned ReAct loop. Deny-by-default,
evidence-aware. Enforces the four 'nothing more' rules: known kind, validated
subject, request must discriminate an OPEN hypothesis, and per-kind/total budgets.
Ported in spirit from a2a_executor_v2._scoped_tool_guard."""
from __future__ import annotations

from raphi.orchestrators.evidence_resolver import BRAIN_OFFERED_KINDS, FIXED_ANSWER_KINDS

MAX_PER_KIND = 3
MAX_TOTAL_REQUESTS = 10
# Slower and paid per call.
MAX_PER_KIND_OVERRIDES = {"web_research": 2, "news": 2, "debt_and_leverage": 1}


def check_request(request, state, counts: dict) -> tuple[bool, str]:
    offered = FIXED_ANSWER_KINDS if getattr(state, "fixed_hypotheses", False) else BRAIN_OFFERED_KINDS
    if request.kind not in offered:
        return False, f"evidence type {request.kind!r} unavailable"

    if request.subject and request.subject not in state.validated_tickers:
        return False, f"subject {request.subject!r} not validated"

    if not request.discriminates:
        return False, "request must discriminate at least one open hypothesis (nothing more)"

    # A strengthened hypothesis is still live: more evidence may still separate it
    # from its rivals. Only eliminated hypotheses are settled.
    live_ids = {h.id for h in state.hypotheses if h.status != "eliminated"}
    if not any(d in live_ids for d in request.discriminates):
        return False, "request does not discriminate any live (not eliminated) hypothesis"

    if counts.get("__total__", 0) >= MAX_TOTAL_REQUESTS:
        return False, "evidence budget exhausted (total)"
    if counts.get(request.kind, 0) >= MAX_PER_KIND_OVERRIDES.get(request.kind, MAX_PER_KIND):
        return False, f"evidence budget exhausted for kind {request.kind!r}"

    return True, ""
