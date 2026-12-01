"""Gate on live hypotheses, and weighed verdicts for fixed-answer questions.

A hypothesis that has gathered support is still live: evidence that tests it must
not be refused just because it is no longer "open". For a forward-looking yes/no
question no past document can strictly rule an answer out, so when exactly one
answer has grounded support and the other has none, the run concludes with a
WEIGHED verdict — reported apart from verdicts reached by elimination.
"""
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators.cp4_tool_gate import check_request
from raphi.orchestrators.react_loop import run_react_loop
from raphi.orchestrators.state import EvidenceRequest, Hypothesis, WorkflowState
import raphi.orchestrators.evidence_resolver as er

QUERY = "As of 2019-06-30, does AAPL face a material downside risk over the next 12 months?"
ANSWERS = [
    {"id": "H1", "label": "MATERIAL",
     "claim": "AAPL faces a material downside risk over the next 12 months"},
    {"id": "H2", "label": "NOT_MATERIAL",
     "claim": "AAPL does not face a material downside risk over the next 12 months"},
]


def _ctx(fixed=True):
    ctx = {"validated_tickers": ["AAPL"], "as_of": "2019-06-30"}
    if fixed:
        ctx["fixed_hypotheses"] = ANSWERS
    return ctx


def _tools(monkeypatch):
    def fake_call_tool(name, **kw):
        if name == "xbrl_fundamentals":
            return {"ticker": "AAPL", "as_of": "2019-06-30",
                    "summary": "Net margin (fiscal year ended 2018-09-29): 22.4%"}
        if name == "edgar_live_summary":
            return {"ticker": "AAPL",
                    "raw_excerpt": "A single-source supplier failure halted production for six weeks."}
        raise AssertionError(f"unexpected tool {name}")
    monkeypatch.setattr(er, "call_tool", fake_call_tool)


def _ask(kind, focus="scale"):
    return (f"Need: decide materiality\nThought: x\nAction: {kind}\n"
            f"Action Input: subject=AAPL; focus={focus}; discriminates=H1,H2\n")


SUPPORT_H2_WITH_NUMBERS = ('Update:\nH2 [strengthened] obs=ev_1 '
                           'span="Net margin (fiscal year ended 2018-09-29): 22.4%"\n')


# ── the gate admits evidence for any hypothesis not yet eliminated ───────────

def _gate_state(statuses):
    state = WorkflowState(run_id="r", user_query="q", intent="agentic", risk_class="medium",
                          entities=[], tickers=["AAPL"], validated_tickers=["AAPL"])
    state.hypotheses = [Hypothesis(id=i, claim=i, status=s) for i, s in statuses.items()]
    return state


def test_gate_admits_a_request_testing_strengthened_hypotheses():
    req = EvidenceRequest(kind="filing_disclosure", subject="AAPL", focus="risk",
                          discriminates=["H1", "H2"])
    ok, why = check_request(req, _gate_state({"H1": "strengthened", "H2": "strengthened"}), {})
    assert ok, why


def test_gate_refuses_a_request_testing_only_eliminated_hypotheses():
    req = EvidenceRequest(kind="filing_disclosure", subject="AAPL", focus="risk",
                          discriminates=["H2"])
    ok, why = check_request(req, _gate_state({"H1": "strengthened", "H2": "eliminated"}), {})
    assert not ok
    assert why == "request does not discriminate any live (not eliminated) hypothesis"


# ── weighed verdicts ─────────────────────────────────────────────────────────

def test_one_supported_answer_and_one_unsupported_gives_a_weighed_verdict(monkeypatch):
    _tools(monkeypatch)
    out = [_ask("financial_fundamentals"), SUPPORT_H2_WITH_NUMBERS + "Answer: H2.\nCites: ev_1\n"]
    state = run_react_loop(QUERY, brain=ScriptedBrain(outputs=out), user_context=_ctx())
    assert state.outcome["status"] == "CONCLUDED"
    assert state.outcome["reason"] == "weighed"
    assert state.outcome["basis"] == "weighed"
    assert state.outcome["verdict"] == "NOT_MATERIAL"
    assert "uncertain:weighed_verdict" not in state.uncertainty_flags
    assert "weighed_verdict" in state.uncertainty_flags
    assert state.final_answer.startswith(
        "Weighed conclusion (no answer was ruled out): "
        "AAPL does not face a material downside risk over the next 12 months")
    assert "ev_1" in state.final_answer


def test_both_answers_supported_stays_uncertain(monkeypatch):
    _tools(monkeypatch)
    both = (SUPPORT_H2_WITH_NUMBERS.rstrip("\n")
            + '\nH1 [strengthened] obs=ev_2 span="single-source supplier failure halted production"\n'
            + "Answer: mixed.\nCites: ev_1, ev_2\n")
    out = [_ask("financial_fundamentals"),
           "Thought: events\nAction: material_events\n"
           "Action Input: subject=AAPL; focus=supplier; discriminates=H1,H2\n",
           both]
    state = run_react_loop(QUERY, brain=ScriptedBrain(outputs=out), user_context=_ctx())
    assert state.outcome["status"] == "UNCERTAIN"
    assert state.outcome["verdict"] is None


def test_a_weighed_materiality_verdict_still_needs_a_number(monkeypatch):
    _tools(monkeypatch)
    words_only = ('Update:\nH1 [strengthened] obs=ev_1 '
                  'span="single-source supplier failure halted production"\nAnswer: H1.\nCites: ev_1\n')
    out = [_ask("material_events", "supplier"), words_only]
    state = run_react_loop(QUERY, brain=ScriptedBrain(outputs=out), user_context=_ctx())
    assert state.outcome["status"] == "UNCERTAIN"
    assert state.outcome["reason"] == "no_quantitative_anchor"
    assert state.outcome["verdict"] is None


def test_free_form_questions_never_get_a_scored_verdict(monkeypatch):
    _tools(monkeypatch)
    own = ("Need: decide\nHypotheses:\nH1 concentrated [status: open]\nH2 diversified [status: open]\n"
           + "Thought: x\nAction: financial_fundamentals\n"
             "Action Input: subject=AAPL; focus=scale; discriminates=H1,H2\n")
    out = [own, SUPPORT_H2_WITH_NUMBERS + "Answer: H2.\nCites: ev_1\n"]
    state = run_react_loop(QUERY, brain=ScriptedBrain(outputs=out), user_context=_ctx(fixed=False))
    # A free-form question still gets a weighed answer, but never a scored verdict.
    assert state.outcome["status"] == "CONCLUDED"
    assert state.outcome["verdict"] is None


def test_a_verdict_by_elimination_is_labelled_as_such(monkeypatch):
    _tools(monkeypatch)
    out = [_ask("financial_fundamentals"),
           SUPPORT_H2_WITH_NUMBERS + "Thought: events\nAction: material_events\n"
           "Action Input: subject=AAPL; focus=supplier; discriminates=H1,H2\n",
           'Update:\nH1 [eliminated] obs=ev_2 span="single-source supplier failure halted production"\n'
           "Answer: H2 holds.\nCites: ev_1, ev_2\n"]
    state = run_react_loop(QUERY, brain=ScriptedBrain(outputs=out), user_context=_ctx())
    assert state.outcome["status"] == "CONCLUDED"
    assert state.outcome["basis"] == "eliminated"
    assert state.outcome["verdict"] == "NOT_MATERIAL"
