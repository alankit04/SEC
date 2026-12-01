"""A rejected step is discarded whole — and the brain is told so.

When one update in a reasoning step is rejected, nothing in that step is applied
(no half-applied steps). The reprompt must say which valid parts were discarded so
the brain can resend them, and when an elimination fails verification it should
suggest recording the span as support for the rival answer instead.
"""
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators.grounding import SemanticVerifier
from raphi.orchestrators.react_loop import run_react_loop
import raphi.orchestrators.evidence_resolver as er

QUERY = "As of 2021-12-31, does META face a material downside risk over the next 12 months?"
ANSWERS = [
    {"id": "H1", "label": "MATERIAL",
     "claim": "META faces a material downside risk over the next 12 months"},
    {"id": "H2", "label": "NOT_MATERIAL",
     "claim": "META does not face a material downside risk over the next 12 months"},
]
RISK = "Platform changes negatively impacted our advertising revenue."


def _ctx():
    return {"validated_tickers": ["META"], "as_of": "2021-12-31", "fixed_hypotheses": ANSWERS}


def _tools(monkeypatch):
    monkeypatch.setattr(er, "call_tool",
                        lambda name, **kw: {"ticker": "META", "raw_excerpt": RISK})


ASK = ("Need: decide\nThought: events\nAction: material_events\n"
       "Action Input: subject=META; focus=advertising; discriminates=H1,H2\n")
BOTH = (f'Update:\nH1 [strengthened] obs=ev_1 span="{RISK}"\n'
        f'H2 [eliminated] obs=ev_1 span="{RISK}"\nAnswer: material.\nCites: ev_1\n')


def test_the_reprompt_lists_the_valid_updates_that_were_discarded(monkeypatch):
    _tools(monkeypatch)
    brain = ScriptedBrain(outputs=[ASK, BOTH, "Answer: done\nCites:\n"])
    state = run_react_loop(QUERY, brain=brain, verifier=SemanticVerifier(ScriptedBrain(["INSUFFICIENT"])),
                           user_context=_ctx())
    assert next(h for h in state.hypotheses if h.id == "H1").status == "open"   # nothing half-applied
    assert brain.was_reprompted_with("This whole step was discarded")
    assert brain.was_reprompted_with("H1 [strengthened] obs=ev_1")


def test_a_failed_elimination_suggests_supporting_the_rival_answer(monkeypatch):
    _tools(monkeypatch)
    brain = ScriptedBrain(outputs=[ASK, BOTH, "Answer: done\nCites:\n"])
    run_react_loop(QUERY, brain=brain, verifier=SemanticVerifier(ScriptedBrain(["INSUFFICIENT"])),
                   user_context=_ctx())
    assert brain.was_reprompted_with("record it as strengthening H1 instead")


def test_resending_the_support_alone_is_applied(monkeypatch):
    _tools(monkeypatch)
    resend = f'Update:\nH1 [strengthened] obs=ev_1 span="{RISK}"\nAnswer: material.\nCites: ev_1\n'
    state = run_react_loop(QUERY, brain=ScriptedBrain(outputs=[ASK, BOTH, resend]),
                           verifier=SemanticVerifier(ScriptedBrain(["INSUFFICIENT"])),
                           user_context=_ctx())
    assert next(h for h in state.hypotheses if h.id == "H1").status == "strengthened"


def test_no_discarded_list_when_the_rejected_update_was_the_only_one(monkeypatch):
    _tools(monkeypatch)
    only = f'Update:\nH2 [eliminated] obs=ev_1 span="{RISK}"\nAnswer: material.\nCites: ev_1\n'
    brain = ScriptedBrain(outputs=[ASK, only, "Answer: done\nCites:\n"])
    run_react_loop(QUERY, brain=brain, verifier=SemanticVerifier(ScriptedBrain(["INSUFFICIENT"])),
                   user_context=_ctx())
    assert not brain.was_reprompted_with("This whole step was discarded")
    assert brain.was_reprompted_with("record it as strengthening H1 instead")
