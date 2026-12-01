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


DEFAULT_VERIFIER_MODEL = "claude-haiku-5-5"


def get_verifier_brain() -> Brain:
    """The small model that checks eliminations. Follows RAPHI_BRAIN, so a local-only
    setup never makes a paid call; RAPHI_VERIFIER_MODEL picks another Claude model."""
    name = os.environ.get("RAPHI_BRAIN", "claude").strip().lower()
    if name != "claude":
        return get_brain(name)
    from raphi.brain.claude import ClaudeBrain
    model = os.environ.get("RAPHI_VERIFIER_MODEL", "").strip() or DEFAULT_VERIFIER_MODEL
    return ClaudeBrain(model=model, descriptor=f"anthropic/{model}", effort="high")
