from raphi.orchestrators.state import WorkflowState
from raphi.orchestrators.governance_node import apply_governance


def _state(intent):
    return WorkflowState(run_id="r", user_query="q", intent=intent,
                         risk_class="high", entities=[], tickers=["AAPL"])


def test_recommendation_without_signals_is_downgraded():
    st = _state("recommendation")
    st.final_answer = "Buy AAPL."
    apply_governance(st)
    assert st.recommendation is not None
    assert st.recommendation.allowed is False
    assert st.recommendation.downgrade_reason == "missing_model_or_governance_provenance"
    assert st.governance_status["allowed"] is False
    assert "Research-only" in st.final_answer


def test_non_recommendation_intent_untouched():
    st = _state("company_factual")
    st.final_answer = "AAPL discloses supplier concentration."
    apply_governance(st)
    assert st.recommendation is None
    assert st.final_answer == "AAPL discloses supplier concentration."
