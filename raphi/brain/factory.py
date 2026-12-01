"""The single place in the codebase where model choice exists. The loop imports
get_brain() and Brain — never a concrete brain. Concrete brains are lazy-imported
so importing this module never pulls a model SDK into the process."""
from __future__ import annotations

import os

from raphi.brain.interface import Brain


def get_brain(name: str | None = None) -> Brain:
    name = (name or os.environ.get("RAPHI_BRAIN", "claude")).strip().lower()
    if name == "scripted":
        from raphi.brain.scripted import ScriptedBrain
        return ScriptedBrain(outputs=[])
    if name == "claude":
        from raphi.brain.claude import ClaudeBrain   # lazy: anthropic only loads here
        return ClaudeBrain()
    if name == "qwen":
        from raphi.brain.qwen import QwenBrain   # lazy: httpx only loads on construction
        return QwenBrain()
    raise ValueError(f"Unknown RAPHI_BRAIN value: {name!r}")
