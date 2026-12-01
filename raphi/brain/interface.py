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
    # Plain numbers when the backend reports them: input_tokens, output_tokens,
    # cache_read_tokens, cache_write_tokens.
    usage: dict | None = None


class CacheablePrompt(str):
    """A prompt whose leading segments never change within a run, so a backend that can
    reuse a prompt prefix may. It IS the full prompt text; other backends ignore the rest."""
    segments: tuple[str, ...]
    tail: str

    def __new__(cls, segments, tail: str):
        self = super().__new__(cls, "".join(segments) + tail)
        self.segments, self.tail = tuple(segments), tail
        return self

    def with_suffix(self, text: str) -> "CacheablePrompt":
        return CacheablePrompt(self.segments, self.tail + text)


class BrainError(Exception):
    """Every model/transport failure surfaces as this. No anthropic.* escapes."""


@runtime_checkable
class Brain(Protocol):
    descriptor: str    # neutral logging tag, e.g. "anthropic/claude-opus-4-x" — NOT behavior

    def generate(self, prompt: str, stops: list[str], *,
                 max_tokens: int = 1024, temperature: float = 0.0) -> BrainOutput:
        ...
