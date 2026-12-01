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


def _capture_client_kwargs(monkeypatch):
    seen = {}
    fake = types.ModuleType("anthropic")

    class _Messages:
        def create(self, **kw):
            return types.SimpleNamespace(content=[types.SimpleNamespace(text="ok")],
                                         stop_reason="end_turn")

    class Anthropic:
        def __init__(self, **kw):
            seen.update(kw)
            self.messages = _Messages()

    fake.Anthropic = Anthropic
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    return seen


def test_claude_brain_bounds_every_call_with_a_timeout(monkeypatch):
    # The SDK default is 10 minutes x 3 attempts: one stalled connection would
    # freeze the loop for half an hour instead of failing fast and retrying.
    monkeypatch.delenv("RAPHI_CLAUDE_TIMEOUT_S", raising=False)
    seen = _capture_client_kwargs(monkeypatch)
    from raphi.brain.claude import ClaudeBrain, DEFAULT_TIMEOUT_S, DEFAULT_MAX_RETRIES
    ClaudeBrain().generate("p", [])
    assert seen["timeout"] == DEFAULT_TIMEOUT_S == 120.0
    assert seen["max_retries"] == DEFAULT_MAX_RETRIES == 2


def test_claude_brain_timeout_is_configurable(monkeypatch):
    monkeypatch.setenv("RAPHI_CLAUDE_TIMEOUT_S", "45")
    seen = _capture_client_kwargs(monkeypatch)
    from raphi.brain.claude import ClaudeBrain
    ClaudeBrain().generate("p", [])
    assert seen["timeout"] == 45.0
