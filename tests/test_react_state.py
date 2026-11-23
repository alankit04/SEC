from raphi.orchestrators.state import (
    Hypothesis, EvidenceRequest, ReasonStep, WorkflowState,
)


def test_hypothesis_defaults():
    h = Hypothesis(id="H1", claim="AAPL supply chain is concentrated")
    assert h.status == "open"
    assert h.supporting_ev == [] and h.contradicting_ev == []


def test_evidence_request_requires_discriminates_list():
    r = EvidenceRequest(kind="filing_disclosure", subject="AAPL", focus="suppliers")
    assert r.discriminates == []


def test_reason_step_holds_moves():
    s = ReasonStep(kind="action", raw_text="...", action=EvidenceRequest(
        kind="market_state", subject="AAPL", focus="multiples", discriminates=["H1"]))
    assert s.action.subject == "AAPL"
    assert s.updates == [] and s.answer is None


def test_workflowstate_has_reasoning_fields():
    st = WorkflowState(run_id="r", user_query="q", intent="company_factual",
                       risk_class="low", entities=[], tickers=[])
    assert st.need == ""
    assert st.hypotheses == [] and st.transcript == []
    assert st.rejections == [] and st.iteration == 0
    assert st.observations == {} and st.brain_descriptor == ""


def test_workflowstate_to_dict_includes_outcome():
    st = WorkflowState(run_id="r", user_query="q", intent="company_factual",
                       risk_class="low", entities=[], tickers=[])
    st.outcome = {"status": "UNCERTAIN", "reason": "multiple_open"}

    assert st.to_dict()["outcome"] == st.outcome
