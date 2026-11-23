import importlib, sys
from raphi.brain.factory import get_brain
from raphi.brain.scripted import ScriptedBrain


def test_factory_returns_scripted_when_env_set(monkeypatch):
    monkeypatch.setenv("RAPHI_BRAIN", "scripted")
    b = get_brain()
    assert isinstance(b, ScriptedBrain)


def test_importing_factory_does_not_import_anthropic(monkeypatch):
    # Importing the factory must NOT pull anthropic into sys.modules.
    for m in list(sys.modules):
        if m == "anthropic" or m.startswith("anthropic."):
            del sys.modules[m]
    importlib.reload(importlib.import_module("raphi.brain.factory"))
    assert "anthropic" not in sys.modules
