"""Answer-citation rule (grounding set), quantitative anchor for materiality
conclusions, the ungrounded_strengthening reason code, and model_signal not
being offered to the brain. Offline: ScriptedBrain + monkeypatched call_tool."""
import raphi.orchestrators.evidence_resolver as er
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators.cp4_tool_gate import check_request
from raphi.orchestrators.grounding import grounding_set, validate_answer
from raphi.orchestrators.prompt_assembler import build_prompt
from raphi.orchestrators.react_loop import run_react_loop
from raphi.orchestrators.state import (
    EvidenceRequest, Hypothesis, ReasonStep, WorkflowState,
)

DISCLOSURE_EXCERPT = ("Several components are currently obtained from single or "
                      "limited sources and the supplier base is not diversified.")
FUNDAMENTALS_EXCERPT = ("Products sourced from single suppliers account for over "
                        "half of total net sales.")

MATERIALITY_QUERY = "Is AAPL's supply-chain concentration a material risk?"
COMPARE_QUERY = "Compare NVDA and AMD revenue trends"


def _fake_call_tool(name, **kw):
    if name == "edgar_live_summary":
        return {"ticker": kw.get("ticker"), "raw_excerpt": DISCLOSURE_EXCERPT}
    if name == "stock_detail":
        return {"ticker": kw.get("ticker"), "revenue": 391_000_000_000,
                "raw_excerpt": FUNDAMENTALS_EXCERPT}
    if name == "ml_signal":
        return {"ticker": kw.get("ticker"), "direction": "up", "confidence": 0.6}
    return {"error": f"unexpected tool {name}"}


def _setup(subject="AAPL", need="decide whether AAPL supply-chain concentration is a material risk"):
    return (f"Need: {need}\n"
            "Hypotheses:\n"
            "H1 concentrated single-source exposure [status: open]\n"
            "H2 diversified supplier base [status: open]\n"
            "H3 concentration exists but is negligible in scale [status: open]\n"
            "Thought: the disclosure separates H1/H2/H3\n"
            "Action: material_events\n"
            f"Action Input: subject={subject}; focus=supplier concentration; "
            "discriminates=H1,H2,H3\n")


def _ctx(*tickers):
    return {"validated_tickers": list(tickers or ["AAPL"])}


def _run(query, outputs, monkeypatch, tickers=("AAPL",)):
    monkeypatch.setattr(er, "call_tool", _fake_call_tool)
    brain = ScriptedBrain(outputs=outputs)
    state = run_react_loop(query, brain=brain, user_context=_ctx(*tickers))
    return state, brain


def _hyp(state, hyp_id):
    return next(h for h in state.hypotheses if h.id == hyp_id)


# 1. ungrounded_strengthening --------------------------------------------------

def test_fabricated_strengthening_is_rejected_with_its_own_reason(monkeypatch):
    fabricated = 'Update:\nH1 [strengthened] obs=ev_1 span="all suppliers are in one city"\n'
    state, brain = _run(MATERIALITY_QUERY, [_setup(), fabricated], monkeypatch)

    h1 = _hyp(state, "H1")
    assert h1.status == "open" and h1.supporting_ev == []
    assert {"reason": "ungrounded_strengthening", "target": "H1"} in state.rejections
    assert not any(r["reason"] == "ungrounded_elimination" for r in state.rejections)
    assert brain.was_reprompted_with("quoted span not found in Observation")


def test_grounded_strengthening_is_accepted(monkeypatch):
    grounded = 'Update:\nH1 [strengthened] obs=ev_1 span="obtained from single or limited sources"\n'
    state, _ = _run(MATERIALITY_QUERY, [_setup(), grounded], monkeypatch)

    h1 = _hyp(state, "H1")
    assert h1.status == "strengthened" and h1.supporting_ev == ["ev_1"]
    assert not any(r["reason"] == "ungrounded_strengthening" for r in state.rejections)


# 2. validate_answer uses the grounding set ------------------------------------

def _answer_state(citations):
    st = WorkflowState(run_id="r", user_query="q", intent="agentic",
                       risk_class="low", entities=[], tickers=["AAPL"])
    st.observations = {"ev_1": "disclosure", "ev_2": "strengthening text",
                       "ev_3": "neutral text", "ev_4": "fundamentals text"}
    st.evidence_status = {"ev_4": {"status": "ok", "kind": "financial_fundamentals",
                                   "subject": "AAPL"}}
    h1 = Hypothesis(id="H1", claim="concentrated")
    h1.transition_to("strengthened", "ev_2")
    h2 = Hypothesis(id="H2", claim="diversified")
    h2.transition_to("eliminated", "ev_1")
    st.hypotheses = [h1, h2, Hypothesis(id="H3", claim="negligible")]
    st.transcript.append(ReasonStep(kind="answer", raw_text="", answer="x",
                                    citations=citations))
    return st


def test_grounding_set_is_eliminating_plus_strengthening_evidence():
    st = _answer_state([])
    assert grounding_set(st) == {"ev_1", "ev_2"}


def test_answer_citing_the_eliminating_observation_passes():
    assert validate_answer(_answer_state(["ev_1"])) == (True, "")


def test_answer_citing_a_status_neutral_observation_fails():
    ok, why = validate_answer(_answer_state(["ev_3"]))
    assert ok is False
    assert why == "answer cites non-discriminating evidence: ['ev_3']"


def test_answer_citing_the_strengthening_observation_passes():
    assert validate_answer(_answer_state(["ev_2"])) == (True, "")


def test_answer_citing_only_fundamentals_that_changed_nothing_fails():
    ok, why = validate_answer(_answer_state(["ev_4"]))
    assert ok is False and "ev_4" in why


def test_supporting_evidence_of_an_eliminated_hypothesis_is_not_grounding():
    st = _answer_state(["ev_2"])
    # H1 was strengthened on ev_2, then eliminated on ev_1: ev_2 no longer grounds anything.
    st.hypotheses[0].transition_to("eliminated", "ev_1")
    assert "ev_2" not in grounding_set(st)
    assert validate_answer(st)[0] is False


# 3. quantitative anchor for materiality conclusions ---------------------------

ELIMINATE_BOTH_ON_DISCLOSURE = (
    'Update:\n'
    'H2 [eliminated] obs=ev_1 span="supplier base is not diversified"\n'
    'H3 [eliminated] obs=ev_1 span="single or limited sources"\n'
    'Answer: Yes - material: H1 concentrated single-source exposure.\n'
    'Cites: ev_1\n')


def test_materiality_answer_on_disclosure_alone_is_uncertain(monkeypatch):
    state, _ = _run(MATERIALITY_QUERY, [_setup(), ELIMINATE_BOTH_ON_DISCLOSURE], monkeypatch)

    assert _hyp(state, "H2").status == "eliminated"
    assert _hyp(state, "H3").status == "eliminated"
    assert state.outcome["status"] == "UNCERTAIN"
    assert state.outcome["reason"] == "no_quantitative_anchor"
    assert state.outcome["withheld_answer"] == "Yes - material: H1 concentrated single-source exposure."
    assert state.outcome["reason"] == "no_quantitative_anchor" and "UNCERTAIN" not in state.final_answer
    assert "Yes - material" not in state.final_answer
    assert "uncertain:no_quantitative_anchor" in state.uncertainty_flags


def test_materiality_answer_anchored_on_fundamentals_concludes(monkeypatch):
    eliminate_h2 = ('Update:\n'
                    'H2 [eliminated] obs=ev_1 span="supplier base is not diversified"\n'
                    'Thought: size the exposure to separate H1 from H3\n'
                    'Action: financial_fundamentals\n'
                    'Action Input: subject=AAPL; focus=revenue concentration; discriminates=H1,H3\n')
    eliminate_h3 = ('Update:\n'
                    'H3 [eliminated] obs=ev_2 span="account for over half of total net sales"\n'
                    'Answer: Yes - material: H1 concentrated single-source exposure.\n'
                    'Cites: ev_1, ev_2\n')
    state, _ = _run(MATERIALITY_QUERY, [_setup(), eliminate_h2, eliminate_h3], monkeypatch)

    assert state.evidence_status["ev_2"]["kind"] == "financial_fundamentals"
    assert state.evidence_status["ev_2"]["status"] == "ok"
    assert state.outcome["status"] == "CONCLUDED"
    assert state.outcome["reason"] == "single_survivor"
    assert state.final_answer.startswith("Yes - material:") and "concentrated single-source exposure" in state.final_answer


def test_materiality_answer_anchored_by_strengthening_concludes(monkeypatch):
    eliminate_h2 = ('Update:\n'
                    'H2 [eliminated] obs=ev_1 span="supplier base is not diversified"\n'
                    'H3 [eliminated] obs=ev_1 span="single or limited sources"\n'
                    'Thought: size the exposure for H1\n'
                    'Action: financial_fundamentals\n'
                    'Action Input: subject=AAPL; focus=revenue concentration; discriminates=H1\n')
    strengthen_h1 = ('Update:\n'
                     'H1 [strengthened] obs=ev_2 span="over half of total net sales"\n'
                     'Answer: Yes - material: H1 concentrated single-source exposure.\n'
                     'Cites: ev_1, ev_2\n')
    state, _ = _run(MATERIALITY_QUERY, [_setup(), eliminate_h2, strengthen_h1], monkeypatch)

    assert _hyp(state, "H1").supporting_ev == ["ev_2"]
    assert state.outcome["status"] == "CONCLUDED"


def test_non_materiality_question_concludes_without_anchor(monkeypatch):
    setup = _setup(subject="NVDA", need="decide which company has the stronger revenue trend")
    answer = ELIMINATE_BOTH_ON_DISCLOSURE.replace("Yes - material: ", "")
    state, _ = _run(COMPARE_QUERY, [setup, answer], monkeypatch, tickers=("NVDA", "AMD"))

    assert state.outcome["status"] == "CONCLUDED"
    assert state.outcome["reason"] == "single_survivor"
    assert "concentrated single-source exposure" in state.final_answer


def test_lone_survivor_synthesis_without_anchor_is_uncertain(monkeypatch):
    eliminate = ('Update:\n'
                 'H2 [eliminated] obs=ev_1 span="supplier base is not diversified"\n'
                 'H3 [eliminated] obs=ev_1 span="single or limited sources"\n')
    forever = ("Action: market_state\n"
               "Action Input: subject=AAPL; focus=x; discriminates=H2\n")
    # After the eliminations only H1 is open; requests for H2 are gate-denied, so the
    # loop runs to the iteration cap with no brain Answer.
    state, _ = _run(MATERIALITY_QUERY, [_setup(), eliminate] + [forever] * 10, monkeypatch)

    assert state.outcome["status"] == "UNCERTAIN"
    assert state.outcome["reason"] == "no_quantitative_anchor"
    assert state.outcome["withheld_answer"] is None


def test_lone_survivor_synthesis_with_anchor_in_grounding_set_concludes(monkeypatch):
    eliminate_h2 = ('Update:\n'
                    'H2 [eliminated] obs=ev_1 span="supplier base is not diversified"\n'
                    'Action: financial_fundamentals\n'
                    'Action Input: subject=AAPL; focus=revenue concentration; discriminates=H1,H3\n')
    eliminate_h3 = 'Update:\nH3 [eliminated] obs=ev_2 span="over half of total net sales"\n'
    forever = ("Action: market_state\n"
               "Action Input: subject=AAPL; focus=x; discriminates=H2\n")
    state, _ = _run(MATERIALITY_QUERY,
                    [_setup(), eliminate_h2, eliminate_h3] + [forever] * 10, monkeypatch)

    assert "ev_2" in grounding_set(state)
    assert state.outcome["status"] == "CONCLUDED"
    assert state.final_answer.startswith("Conclusion: concentrated single-source exposure")


# 4. model_signal is not offered to the brain ----------------------------------

def _gate_state():
    st = WorkflowState(run_id="r", user_query="q", intent="agentic", risk_class="low",
                       entities=[], tickers=["AAPL"], validated_tickers=["AAPL"])
    st.hypotheses = [Hypothesis(id="H1", claim="c1")]
    return st


def test_brain_offered_kinds_exclude_model_signal():
    assert "model_signal" in er.EVIDENCE_KINDS
    assert "model_signal" not in er.BRAIN_OFFERED_KINDS
    assert er.BRAIN_OFFERED_KINDS == er.EVIDENCE_KINDS - {"model_signal"}


def test_prompt_does_not_list_model_signal():
    prompt = build_prompt(_gate_state())
    kinds_line = next(l for l in prompt.splitlines() if l.startswith("Available evidence kinds:"))
    assert "model_signal" not in kinds_line
    assert "financial_fundamentals" in kinds_line
    assert "model signal" not in prompt.lower()


def test_gate_denies_model_signal_request():
    req = EvidenceRequest(kind="model_signal", subject="AAPL", focus="x", discriminates=["H1"])
    ok, why = check_request(req, _gate_state(), counts={})
    assert ok is False
    assert why == "evidence type 'model_signal' unavailable"


def test_resolver_still_resolves_model_signal_directly(monkeypatch):
    calls = []

    def fake(name, **kw):
        calls.append(name)
        return _fake_call_tool(name, **kw)

    monkeypatch.setattr(er, "call_tool", fake)
    req = EvidenceRequest(kind="model_signal", subject="AAPL", focus="x", discriminates=["H1"])
    resolved = er.resolve(req, _gate_state())
    assert calls == ["ml_signal"]
    assert resolved.unavailable is None
    assert "direction=up" in resolved.observation_text
