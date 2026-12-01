"""P1: the five original kinds arrive as Evidence, with the same text as before."""
import pytest

import raphi.orchestrators.evidence_resolver as er
from backend import edgar_live
from raphi.evidence.contract import T1_COMPANY, T4_OTHER, Evidence, Source, content_hash, document_key
from raphi.orchestrators.state import EvidenceRequest, WorkflowState
from tests.test_golden_transcripts import FILING, SCENARIOS, Script, _tools
from raphi.orchestrators.react_loop import run_react_loop


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr(er, "call_tool", _tools)
    monkeypatch.setattr(edgar_live, "get_filing_text", lambda *a, **k: FILING)
    monkeypatch.setattr(edgar_live, "get_filing_documents", lambda *a, **k: [])


def _resolve(kind, focus="total debt"):
    state = WorkflowState(run_id="r", user_query="q", intent="", risk_class="", entities=[], tickers=[])
    return er.resolve(EvidenceRequest(kind, "DUK", focus), state)


@pytest.mark.parametrize("kind,status,tier,doc", [
    ("filing_disclosure", "ok", T1_COMPANY, "10-K"),
    ("financial_fundamentals", "ok", T4_OTHER, "financial_fundamentals"),
    ("market_state", "ok", T4_OTHER, "market_state"),
    ("material_events", "metadata_only", T4_OTHER, "material_events"),
    ("portfolio_context", "unavailable", T4_OTHER, "")])
def test_each_kind_is_one_evidence_item(kind, status, tier, doc):
    out = _resolve(kind)
    assert len(out.items) == 1
    item = out.items[0]
    assert (item.kind, item.subject, item.status) == (kind, "DUK", status)
    assert item.passage and item.passage in out.observation_text
    assert item.content_hash == content_hash(item.passage)
    if status != "unavailable":
        assert item.source.tier == tier and item.source.doc_type == doc and item.retrieved_at
        assert item.source.url.startswith("https://")


def test_filing_carries_its_date_and_publisher():
    item = _resolve("filing_disclosure").items[0]
    assert item.published_at == "2026-02-26" and item.source.publisher == "SEC EDGAR"
    assert item.passage in FILING


def test_figures_become_facts():
    facts = {f.name: f.value for f in _resolve("financial_fundamentals").items[0].facts}
    assert facts == {"price": 120.5, "revenue": 33365000192, "net_income": 5312000000, "beta": 0.308}


def test_status_is_checked():
    with pytest.raises(ValueError):
        Evidence("ev_1", "k", "DUK", "p", status="maybe")


def test_one_document_key_for_a_filing_its_exhibits_and_xbrl():
    base = "https://www.sec.gov/Archives/edgar/data/1326160/000132616026000014/"
    assert document_key(Source(base + "duk.htm", "", "", 1)) == document_key(Source(base + "ex13.htm", "", "", 1))
    assert document_key(Source("https://a.com/x?y=1", "", "", 3)) == document_key(Source("https://a.com/x/", "", "", 3))


def test_the_run_keeps_evidence_by_observation_id():
    query, _, _, outputs = SCENARIOS["weighed_mixed"]
    state = run_react_loop(query, brain=Script(outputs), user_context={"validated_tickers": ["DUK"]})
    assert list(state.evidence) == ["ev_1", "ev_2"]
    assert state.evidence["ev_1"].id == "ev_1" and state.evidence["ev_1"].kind == "filing_disclosure"
    assert state.to_dict()["evidence"]["ev_2"]["facts"]
