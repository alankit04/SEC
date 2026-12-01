"""A hung data source cannot hang an answer, and every evidence item carries the
links a reader needs to check it."""
import time
from types import SimpleNamespace

import pytest

import raphi.orchestrators.evidence_resolver as er
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators.react_loop import run_react_loop


def _req(kind="financial_fundamentals"):
    return SimpleNamespace(kind=kind, subject="DUK", focus="revenue and debt", discriminates=["H1", "H2"])


def _state():
    return SimpleNamespace(as_of=None)


# ── timeouts ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind", ["financial_fundamentals", "filing_disclosure", "material_events"])
def test_a_hung_tool_becomes_unavailable_evidence(monkeypatch, kind):
    monkeypatch.setenv("RAPHI_EVIDENCE_TIMEOUT_S", "0.2")
    monkeypatch.setattr(er, "call_tool", lambda *a, **k: time.sleep(3))
    t = time.monotonic()
    out = er.resolve(_req(kind), _state())
    assert time.monotonic() - t < 1.5
    assert out.unavailable.reason == "timed_out" and out.packets == []
    assert out.observation_text.startswith("[EVIDENCE UNAVAILABLE")


def test_the_default_limit_is_thirty_seconds(monkeypatch):
    monkeypatch.delenv("RAPHI_EVIDENCE_TIMEOUT_S", raising=False)
    assert er.evidence_timeout_s() == 30.0
    for bad in ("abc", "0", "-5", ""):
        monkeypatch.setenv("RAPHI_EVIDENCE_TIMEOUT_S", bad)
        assert er.evidence_timeout_s() == 30.0


def test_a_fast_tool_is_unaffected_and_errors_still_surface(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda *a, **k: {"ticker": "DUK", "revenue": 5})
    assert "revenue=5" in er.resolve(_req(), _state()).observation_text
    monkeypatch.setattr(er, "call_tool", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        er.resolve(_req(), _state())


# ── source links ─────────────────────────────────────────────────────────────

BASE = "https://www.sec.gov/Archives/edgar/data/1326160/000132616026000007/"
TENK = {"ticker": "DUK", "cik": "0001326160", "form": "10-K", "filed": "2026-02-26",
        "accession": "0001326160-26-000007", "primary_doc": "duk-20251231.htm", "documents_url": BASE,
        "sec_url": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001326160"}


def test_a_filing_links_to_the_document_itself_not_a_search_page(monkeypatch):
    from backend import edgar_live
    monkeypatch.setattr(er, "call_tool", lambda *a, **k: [TENK])
    monkeypatch.setattr(edgar_live, "get_filing_text",
                        lambda *a, **k: "Our revenue and debt could be adversely affected by storms.")
    out = er.resolve(_req("filing_disclosure"), _state())
    assert er.evidence_sources(out.packets) == [
        {"label": "DUK 10-K filed 2026-02-26", "url": BASE + "duk-20251231.htm"}]


def test_event_records_and_market_data_link_to_their_sources():
    events = {"ticker": "DUK", "material_events": [{**TENK, "form": "8-K", "filed": "2026-11-30",
                                                    "primary_doc": "x_8k.htm"}]}
    assert er.evidence_sources([events]) == [
        {"label": "DUK 8-K filed 2026-11-30", "url": BASE + "x_8k.htm"}]
    assert er.evidence_sources([{"ticker": "DUK", "quote_url": "https://finance.yahoo.com/quote/DUK"}]) == [
        {"label": "DUK on Yahoo Finance", "url": "https://finance.yahoo.com/quote/DUK"}]


def test_only_https_links_are_kept_and_duplicates_dropped():
    assert er.evidence_sources([{"ticker": "X", "quote_url": "javascript:alert(1)"}, {"ticker": "X"}]) == []
    assert len(er.evidence_sources([TENK, dict(TENK)])) == 1


def test_the_loop_returns_sources_per_evidence_item(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda *a, **k: {
        "ticker": "DUK", "revenue": 5, "quote_url": "https://finance.yahoo.com/quote/DUK"})
    brain = ScriptedBrain(outputs=[
        "Need: d\nHypotheses:\nH1 a [status: open]\nH2 b [status: open]\nThought: t\n"
        "Action: financial_fundamentals\nAction Input: subject=DUK; focus=size; discriminates=H1,H2\n",
        "Answer: unsure\nCites:\n"])
    data = run_react_loop("q", brain=brain, user_context={"validated_tickers": ["DUK"]}).to_dict()
    assert data["evidence_sources"] == {"ev_1": [
        {"label": "DUK on Yahoo Finance", "url": "https://finance.yahoo.com/quote/DUK"}]}
