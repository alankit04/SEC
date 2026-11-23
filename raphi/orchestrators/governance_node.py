"""Post-loop governance. The brain synthesises the answer, but it never has the
last word on safety: a recommendation with no model/governance provenance is
downgraded to research_only and prefixed, regardless of what the brain wrote.
Lifted from research_workflow.py steps 6 + 8 so the guarantee is preserved."""
from __future__ import annotations

from raphi.orchestrators.state import Recommendation


def apply_governance(state):
    if state.intent == "recommendation":
        has_signals = bool(state.model_signals)
        if not has_signals:
            downgrade_reason = "missing_model_or_governance_provenance"
            rationale = ["No model signal provenance for recommendation"]
        else:
            downgrade_reason = "missing_governance_approval"
            rationale = [f"Model signal available ({len(state.model_signals)}) "
                         "but no governance approval gate configured"]
        state.recommendation = Recommendation(
            decision="research_only", confidence=None, confidence_source="",
            rationale=rationale, risk_framing=["High risk: unsupported recommendation"],
            allowed=False, downgrade_reason=downgrade_reason)
        state.governance_status = {"status": "downgraded",
                                   "reason": downgrade_reason, "allowed": False}
        state.final_answer = (
            "Research-only: I cannot provide a buy/sell/long/short recommendation "
            "because structured model provenance, evidence support, or governance "
            "approval is missing.\n\n" + state.final_answer)
    elif state.intent == "model_signal":
        state.governance_status = {"status": "research_only",
                                   "reason": "model signal is informational, not a trade instruction",
                                   "allowed": True}
    return state
