from raphi.brain.interface import Brain, BrainOutput, BrainError


def test_brainoutput_is_frozen_and_neutral():
    out = BrainOutput(text="Answer: done", stop_reason="end")
    assert out.text == "Answer: done"
    assert out.stop_reason == "end"


def test_brainerror_is_exception():
    assert issubclass(BrainError, Exception)


def test_brain_is_runtime_checkable_protocol():
    class Dummy:
        descriptor = "dummy/x"
        def generate(self, prompt, stops, *, max_tokens=1024, temperature=0.0):
            return BrainOutput(text="", stop_reason="end")
    assert isinstance(Dummy(), Brain)
