"""A model-free Brain for tests. It lets us inject exact (including pathological)
reasoning transcripts deterministically, so reasoning-integrity tests never touch
the network and never import anthropic."""
from __future__ import annotations

from raphi.brain.interface import BrainOutput


class ScriptedBrain:
    descriptor = "scripted/test"

    def __init__(self, outputs: list[str], descriptor: str = "scripted/test"):
        self._outputs = list(outputs)
        self._i = 0
        self.descriptor = descriptor
        self.prompts: list[str] = []

    def generate(self, prompt: str, stops: list[str], *,
                 max_tokens: int = 1024, temperature: float = 0.0) -> BrainOutput:
        self.prompts.append(prompt)
        if self._i < len(self._outputs):
            text = self._outputs[self._i]
            self._i += 1
            return BrainOutput(text=text, stop_reason="stop_sequence")
        # Exhausted: emit a terminal answer so the loop can never hang on the double.
        return BrainOutput(text="Answer: (scripted brain exhausted)\nCites:",
                           stop_reason="end")

    def was_reprompted_with(self, substring: str) -> bool:
        return any(substring in p for p in self.prompts)
