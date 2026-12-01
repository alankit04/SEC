"""Between the normalizer and the brain: what may be shown, and in what state."""
from __future__ import annotations

from backend.retrieval_guardrail import screen_retrieval_result


def guard_text(kind: str, text: str) -> str:
    """The text with anything aimed at the AI reading it redacted."""
    return screen_retrieval_result(kind, {"text": text}).get("text", text)
