import raphi.orchestrators.evidence_resolver as er
from raphi.orchestrators.state import WorkflowState, EvidenceRequest


def _state():
    return WorkflowState(run_id="r", user_query="q", intent="company_factual",
                         risk_class="low", entities=[], tickers=["AAPL"],
                         validated_tickers=["AAPL"])


def test_kinds_are_the_evidence_ontology():
    assert er.EVIDENCE_KINDS == {
        "filing_disclosure", "financial_fundamentals", "material_events",
        "market_state", "model_signal", "portfolio_context", "web_research",
        "filing_search", "debt_and_leverage", "news",
    }


def test_resolve_maps_market_state_to_call_tool(monkeypatch):
    calls = {}
    def fake_call_tool(tool_name, **kwargs):
        calls["name"] = tool_name; calls["kwargs"] = kwargs
        return {"ticker": "AAPL", "pe_ratio": 30, "source_type": "market"}
    monkeypatch.setattr(er, "call_tool", fake_call_tool)
    req = EvidenceRequest(kind="market_state", subject="AAPL", focus="multiples",
                          discriminates=["H1"])
    resolved = er.resolve(req, _state())
    assert calls["name"] == "stock_detail"
    assert "AAPL" in resolved.observation_text
    assert resolved.packets and resolved.packets[0]["ticker"] == "AAPL"


def test_resolve_unknown_kind_returns_unavailable(monkeypatch):
    req = EvidenceRequest(kind="astrology", subject="AAPL", focus="x", discriminates=["H1"])
    resolved = er.resolve(req, _state())
    assert "unavailable" in resolved.observation_text.lower()
    assert resolved.packets == []
