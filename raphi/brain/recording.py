"""A Brain wrapper that keeps every exact (prompt, reply) pair.

Teaching examples for a student brain must be the prompts the loop really sent and
the replies the teacher really gave, not a reconstruction after the fact. This
wrapper satisfies `Brain` by delegating to any inner brain and appending each call
to `calls`; it adds no behaviour of its own."""
from __future__ import annotations

from raphi.brain.interface import Brain, BrainOutput


class RecordingBrain:
    def __init__(self, inner: Brain):
        self._inner = inner
        self.descriptor = getattr(inner, "descriptor", "")
        self.calls: list[dict] = []

    def generate(self, prompt: str, stops: list[str], *,
                 max_tokens: int = 1024, temperature: float = 0.0) -> BrainOutput:
        out = self._inner.generate(prompt, stops, max_tokens=max_tokens, temperature=temperature)
        self.calls.append({"prompt": prompt, "stops": list(stops or []),
                           "output": out.text, "stop_reason": out.stop_reason})
        return out
