from raphi.brain.interface import Brain, BrainOutput
from raphi.brain.scripted import ScriptedBrain


def test_scripted_brain_returns_outputs_in_order():
    b = ScriptedBrain(outputs=["one", "two"])
    assert isinstance(b, Brain)
    assert b.generate("p1", []).text == "one"
    assert b.generate("p2", []).text == "two"


def test_scripted_brain_records_prompts_and_reprompt_helper():
    b = ScriptedBrain(outputs=["x"])
    b.generate("please fix: quoted span not found in Observation", [])
    assert b.was_reprompted_with("span not found")
    assert b.prompts == ["please fix: quoted span not found in Observation"]


def test_scripted_brain_runs_dry_when_exhausted():
    b = ScriptedBrain(outputs=["only"])
    b.generate("p", [])
    out = b.generate("p", [])   # exhausted -> terminal answer, never raises
    assert "Answer:" in out.text
