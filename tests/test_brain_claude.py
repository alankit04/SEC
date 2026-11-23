import sys, types
from raphi.brain.interface import Brain, BrainOutput, BrainError


def _install_fake_anthropic(monkeypatch, *, raise_exc=None, text="Answer: ok"):
    fake = types.ModuleType("anthropic")
    class _Msg:
        def __init__(self):
            self.content = [types.SimpleNamespace(text=text)]
            self.stop_reason = "end_turn"
    class _Messages:
        def create(self, **kw):
            if raise_exc:
                raise raise_exc
            return _Msg()
    class Anthropic:
        def __init__(self, **kw):
            self.messages = _Messages()
    fake.Anthropic = Anthropic
    fake.APIError = type("APIError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "anthropic", fake)


def test_claude_brain_returns_brainoutput(monkeypatch):
    _install_fake_anthropic(monkeypatch, text="Answer: done")
    from raphi.brain.claude import ClaudeBrain
    b = ClaudeBrain()
    assert isinstance(b, Brain)
    out = b.generate("prompt", ["Observation:"])
    assert isinstance(out, BrainOutput)
    assert out.text == "Answer: done"


def test_claude_brain_wraps_errors_as_brainerror(monkeypatch):
    boom = RuntimeError("network down")
    _install_fake_anthropic(monkeypatch, raise_exc=boom)
    from raphi.brain.claude import ClaudeBrain
    import pytest
    with pytest.raises(BrainError):
        ClaudeBrain().generate("p", [])
