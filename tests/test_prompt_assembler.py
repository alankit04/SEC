from raphi.orchestrators.state import WorkflowState, Hypothesis
from raphi.orchestrators.prompt_assembler import build_prompt, STOP_SEQUENCES


def _state():
    st = WorkflowState(run_id="r", user_query="Is AAPL supply chain risky?",
                       intent="company_factual", risk_class="low", entities=[],
                       tickers=["AAPL"], validated_tickers=["AAPL"])
    return st


def test_prompt_includes_query_and_grammar_and_kinds():
    p = build_prompt(_state())
    assert "Is AAPL supply chain risky?" in p
    assert "Action Input:" in p and "discriminates=" in p
    assert "filing_disclosure" in p and "market_state" in p


def test_prompt_includes_running_transcript_and_observations():
    st = _state()
    st.hypotheses = [Hypothesis(id="H1", claim="concentrated")]
    st.observations = {"ev_1": "single-source components disclosed"}
    p = build_prompt(st)
    assert "H1" in p and "ev_1" in p and "single-source" in p


def test_stop_sequences():
    assert STOP_SEQUENCES == ["Observation:"]
