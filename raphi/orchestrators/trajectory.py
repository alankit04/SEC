"""Serialise a WorkflowState reasoning transcript into plain dicts — observability
now, Qwen training data later. Model-agnostic by construction (text ReAct)."""
from __future__ import annotations


def serialize_trajectory(state) -> list[dict]:
    out = []
    for s in state.transcript:
        row = {"kind": s.kind, "raw_text": s.raw_text, "need": s.need,
               "updates": list(s.updates), "answer": s.answer,
               "citations": list(s.citations),
               "hypotheses": [{"id": h.id, "claim": h.claim, "status": h.status}
                              for h in s.hypotheses]}
        if s.action is not None:
            row["action"] = {"kind": s.action.kind, "subject": s.action.subject,
                             "focus": s.action.focus, "discriminates": list(s.action.discriminates)}
        out.append(row)
    return out
