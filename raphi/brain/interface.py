"""The brain boundary. The single most important line of code in the system:
the loop talks ONLY to this. No model SDK type may cross this boundary — not a
return value, not an exception, not metadata. Claude, Qwen, and a scripted test
double all satisfy `Brain` identically.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class BrainOutput:
    text: str
    stop_reason: str   # "stop_sequence" | "max_tokens" | "end"


class BrainError(Exception):
    """Every model/transport failure surfaces as this. No anthropic.* escapes."""


@runtime_checkable
class Brain(Protocol):
    descriptor: str    # neutral logging tag, e.g. "anthropic/claude-opus-4-x" — NOT behavior

    def generate(self, prompt: str, stops: list[str], *,
                 max_tokens: int = 1024, temperature: float = 0.0) -> BrainOutput:
        ...
