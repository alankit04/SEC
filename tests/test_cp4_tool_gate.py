from raphi.orchestrators.state import WorkflowState, Hypothesis, EvidenceRequest
from raphi.orchestrators.cp4_tool_gate import check_request, MAX_PER_KIND, MAX_TOTAL_REQUESTS


def _state():
    st = WorkflowState(run_id="r", user_query="q", intent="company_factual",
                       risk_class="low", entities=[], tickers=["AAPL"],
                       validated_tickers=["AAPL"])
    st.hypotheses = [Hypothesis(id="H1", claim="c1"), Hypothesis(id="H2", claim="c2")]
    return st


def test_allows_valid_request():
    req = EvidenceRequest(kind="market_state", subject="AAPL", focus="x", discriminates=["H1"])
    ok, _ = check_request(req, _state(), counts={})
    assert ok is True


def test_denies_unknown_kind():
    req = EvidenceRequest(kind="astrology", subject="AAPL", focus="x", discriminates=["H1"])
    ok, reason = check_request(req, _state(), counts={})
    assert ok is False and "evidence type" in reason


def test_denies_unvalidated_subject():
    req = EvidenceRequest(kind="market_state", subject="ZZZZ", focus="x", discriminates=["H1"])
    ok, reason = check_request(req, _state(), counts={})
    assert ok is False and "not validated" in reason


def test_denies_empty_discriminates_nothing_more():
    req = EvidenceRequest(kind="market_state", subject="AAPL", focus="x", discriminates=[])
    ok, reason = check_request(req, _state(), counts={})
    assert ok is False and "discriminate" in reason


def test_denies_discriminating_nonopen_hypothesis():
    st = _state(); st.hypotheses[0].status = "eliminated"
    req = EvidenceRequest(kind="market_state", subject="AAPL", focus="x", discriminates=["H1"])
    ok, reason = check_request(req, st, counts={})
    assert ok is False and "not eliminated" in reason


def test_enforces_per_kind_budget():
    req = EvidenceRequest(kind="market_state", subject="AAPL", focus="x", discriminates=["H1"])
    ok, reason = check_request(req, _state(), counts={"market_state": MAX_PER_KIND})
    assert ok is False and "budget" in reason


def test_enforces_total_budget():
    req = EvidenceRequest(kind="market_state", subject="AAPL", focus="x", discriminates=["H1"])
    ok, reason = check_request(req, _state(), counts={"__total__": MAX_TOTAL_REQUESTS})
    assert ok is False and "budget" in reason
