"""Concrete brain: Claude via the anthropic SDK. anthropic is imported INSIDE
generate() so merely importing this module does not load the SDK. Every anthropic
exception is re-raised as BrainError — no SDK type crosses the boundary.

Every call is bounded: the SDK default (10 minutes, retried twice) would let one
stalled connection freeze the reasoning loop for ~30 minutes. A 120 s timeout with
2 retries fails a dead connection fast and retries it; RAPHI_CLAUDE_TIMEOUT_S
overrides the timeout."""
from __future__ import annotations

import os

from raphi.brain.interface import BrainOutput, BrainError, CacheablePrompt

DEFAULT_TIMEOUT_S = 120.0
DEFAULT_MAX_RETRIES = 2


def _timeout_s() -> float:
    raw = os.environ.get("RAPHI_CLAUDE_TIMEOUT_S", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_TIMEOUT_S
    except ValueError:
        value = DEFAULT_TIMEOUT_S
    return value if value > 0 else DEFAULT_TIMEOUT_S


def _usage(msg) -> dict | None:
    u = getattr(msg, "usage", None)
    if u is None:
        return None
    return {"input_tokens": int(getattr(u, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(u, "output_tokens", 0) or 0),
            "cache_read_tokens": int(getattr(u, "cache_read_input_tokens", 0) or 0),
            "cache_write_tokens": int(getattr(u, "cache_creation_input_tokens", 0) or 0)}


def _content(prompt: str):
    """Content blocks with cache markers: the static instructions, and everything up to
    the newest observation. Later turns only append, so each reads the previous prefix.
    (Below the model's minimum prefix the API ignores a marker.)"""
    if not isinstance(prompt, CacheablePrompt) or os.environ.get("RAPHI_PROMPT_CACHE", "1") == "0":
        return str(prompt)
    blocks = [{"type": "text", "text": s} for s in prompt.segments]
    for i in {0, len(blocks) - 1}:
        blocks[i]["cache_control"] = {"type": "ephemeral"}
    return blocks + [{"type": "text", "text": prompt.tail}]


class ClaudeBrain:
    def __init__(self, model: str = "claude-opus-4-8",
                 descriptor: str = "anthropic/claude-opus-4-8", effort: str | None = None):
        self._model = model
        self._effort = effort
        self.descriptor = descriptor

    def generate(self, prompt: str, stops: list[str], *,
                 max_tokens: int = 1024, temperature: float = 0.0) -> BrainOutput:
        try:
            import anthropic
            client = anthropic.Anthropic(
                api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
                timeout=_timeout_s(),
                max_retries=DEFAULT_MAX_RETRIES,
            )
            # `temperature` is kept in the Brain interface for other backends, but
            # claude-opus-4-8 deprecates it — sending it returns a 400. So it is
            # intentionally not forwarded to the Anthropic API here.
            msg = client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                stop_sequences=stops or None,
                messages=[{"role": "user", "content": _content(prompt)}],
                **({"output_config": {"effort": self._effort}} if self._effort else {}),
            )
            text = "".join(getattr(block, "text", "") for block in msg.content)
            reason = "stop_sequence" if msg.stop_reason == "stop_sequence" else (
                "max_tokens" if msg.stop_reason == "max_tokens" else "end")
            return BrainOutput(text=text, stop_reason=reason, usage=_usage(msg))
        except Exception as exc:   # no anthropic.* type escapes the boundary
            raise BrainError(str(exc)) from exc
