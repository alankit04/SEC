"""Concrete brain: Claude via the anthropic SDK. anthropic is imported INSIDE
generate() so merely importing this module does not load the SDK. Every anthropic
exception is re-raised as BrainError — no SDK type crosses the boundary."""
from __future__ import annotations

import os

from raphi.brain.interface import BrainOutput, BrainError


class ClaudeBrain:
    def __init__(self, model: str = "claude-opus-4-8",
                 descriptor: str = "anthropic/claude-opus-4-8"):
        self._model = model
        self.descriptor = descriptor

    def generate(self, prompt: str, stops: list[str], *,
                 max_tokens: int = 1024, temperature: float = 0.0) -> BrainOutput:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
            # `temperature` is kept in the Brain interface for other backends, but
            # claude-opus-4-8 deprecates it — sending it returns a 400. So it is
            # intentionally not forwarded to the Anthropic API here.
            msg = client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                stop_sequences=stops or None,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(getattr(block, "text", "") for block in msg.content)
            reason = "stop_sequence" if msg.stop_reason == "stop_sequence" else (
                "max_tokens" if msg.stop_reason == "max_tokens" else "end")
            return BrainOutput(text=text, stop_reason=reason)
        except Exception as exc:   # no anthropic.* type escapes the boundary
            raise BrainError(str(exc)) from exc
