"""Point-in-time evidence (Phase B piece 1).

A question asked "as of T" must only ever see evidence that existed on or before T.
Filing evidence is bounded to T; evidence kinds that have no point-in-time source
yet (current market/fundamentals, the user's live portfolio) fail loudly as
EVIDENCE UNAVAILABLE (not_point_in_time) instead of leaking today's data.
With no as_of, every path behaves exactly as before.

All network calls are faked; nothing here touches EDGAR or yfinance.
"""
from unittest.mock import patch

import pytest

import backend.edgar_live as edgar
import raphi.orchestrators.evidence_resolver as er
import raphi.orchestrators.tool_executor as te
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators.prompt_assembler import build_prompt
from raphi.orchestrators.react_loop import run_react_loop
from raphi.orchestrators.state import EvidenceRequest, WorkflowState

CIK = "0000320193"
SUBMISSIONS_URL = f"https://data.sec.gov/submissions/CIK{CIK}.json"
OLD_PAGE = f"CIK{CIK}-submissions-001.json"
ANCIENT_PAGE = f"CIK{CIK}-submissions-002.json"


def _columns(rows):
    """rows: list of (form, filed, accession) -> EDGAR columnar block."""
    return {
        "form":            [r[0] for r in rows],
        "filingDate":      [r[1] for r in rows],
        "accessionNumber": [r[2] for r in rows],
        "primaryDocument": [f"{r[2]}.htm" for r in rows],
        "reportDate":      ["" for _ in rows],
    }


def _fake_get(responses):
    """A stand-in for edgar_live._get keyed by URL; records every URL fetched."""
    fetched = []

    def fake(url, params=None, timeout=30.0):
        fetched.append(url)
        return responses.get(url)

    fake.fetched = fetched
    return fake


@pytest.fixture(autouse=True)
def _clear_edgar_cache():
    edgar._cache.clear()
    yield
    edgar._cache.clear()


def _patch_cik():
    return patch.object(edgar, "_cik_from_ticker", return_value=CIK)


# ── edgar_live.get_recent_filings(as_of=...) ─────────────────────────────────

def test_as_of_keeps_filings_on_or_before_the_date_within_the_window():
    fake = _fake_get({SUBMISSIONS_URL: {"filings": {"recent": _columns([
        ("10-Q", "2019-07-01", "a-after"),     # one day after as_of -> excluded
        ("10-Q", "2019-06-30", "a-on"),        # on as_of -> included
        ("10-K", "2018-11-05", "a-window"),    # inside the 400-day window
        ("10-K", "2017-11-03", "a-too-old"),   # before the window -> excluded
    ]), "files": []}}})
    with _patch_cik(), patch.object(edgar, "_get", fake):
        rows = edgar.get_recent_filings("AAPL", days=400, as_of="2019-06-30")
    assert [r["accession"] for r in rows] == ["a-on", "a-window"]


def test_as_of_reads_older_submission_pages_that_overlap_the_window():
    fake = _fake_get({
        SUBMISSIONS_URL: {"filings": {
            "recent": _columns([("10-Q", "2025-05-02", "recent-only")]),
            "files": [{"name": OLD_PAGE, "filingFrom": "2018-01-01", "filingTo": "2020-12-31"}],
        }},
        f"https://data.sec.gov/submissions/{OLD_PAGE}": _columns([
            ("10-Q", "2019-05-01", "old-page-10q"),
        ]),
    })
    with _patch_cik(), patch.object(edgar, "_get", fake):
        rows = edgar.get_recent_filings("AAPL", days=400, as_of="2019-06-30")
    assert [r["accession"] for r in rows] == ["old-page-10q"]
    assert f"https://data.sec.gov/submissions/{OLD_PAGE}" in fake.fetched


def test_as_of_never_fetches_pages_outside_the_window():
    fake = _fake_get({
        SUBMISSIONS_URL: {"filings": {
            "recent": _columns([("10-Q", "2019-05-01", "in-window")]),
            "files": [{"name": ANCIENT_PAGE, "filingFrom": "2001-01-01", "filingTo": "2005-12-31"}],
        }},
    })
    with _patch_cik(), patch.object(edgar, "_get", fake):
        edgar.get_recent_filings("AAPL", days=400, as_of="2019-06-30")
    assert f"https://data.sec.gov/submissions/{ANCIENT_PAGE}" not in fake.fetched


def test_as_of_results_are_newest_first_across_pages():
    fake = _fake_get({
        SUBMISSIONS_URL: {"filings": {
            "recent": _columns([("10-Q", "2019-05-01", "recent-block")]),
            "files": [{"name": OLD_PAGE, "filingFrom": "2018-01-01", "filingTo": "2019-04-30"}],
        }},
        f"https://data.sec.gov/submissions/{OLD_PAGE}": _columns([
            ("10-K", "2018-11-05", "page-10k"),
            ("10-Q", "2019-02-01", "page-10q"),
        ]),
    })
    with _patch_cik(), patch.object(edgar, "_get", fake):
        rows = edgar.get_recent_filings("AAPL", days=400, as_of="2019-06-30")
    assert [r["filed"] for r in rows] == ["2019-05-01", "2019-02-01", "2018-11-05"]


def test_different_as_of_dates_do_not_share_a_cache_entry():
    fake = _fake_get({SUBMISSIONS_URL: {"filings": {"recent": _columns([
        ("10-Q", "2019-05-01", "q-2019"),
        ("10-Q", "2021-05-01", "q-2021"),
    ]), "files": []}}})
    with _patch_cik(), patch.object(edgar, "_get", fake):
        first = edgar.get_recent_filings("AAPL", days=400, as_of="2019-06-30")
        second = edgar.get_recent_filings("AAPL", days=400, as_of="2021-06-30")
    assert [r["accession"] for r in first] == ["q-2019"]
    assert [r["accession"] for r in second] == ["q-2021"]


def test_live_summary_bounds_material_events_to_as_of():
    fake = _fake_get({SUBMISSIONS_URL: {"filings": {"recent": _columns([
        ("8-K", "2019-07-15", "8k-after"),
        ("8-K", "2019-06-10", "8k-before"),
    ]), "files": []}}})
    with _patch_cik(), patch.object(edgar, "_get", fake):
        summary = edgar.get_ticker_live_summary("AAPL", days=90, as_of="2019-06-30")
    assert [e["accession"] for e in summary["material_events"]] == ["8k-before"]


# ── tool_executor.call_tool(as_of=...) ───────────────────────────────────────

def test_call_tool_sec_filings_passes_as_of_and_days(monkeypatch):
    seen = {}

    def fake_recent(ticker, **kwargs):
        seen.update(kwargs)
        return [{"accession": "x", "cik": CIK, "form": "10-K", "filed": "2019-01-01"}]

    monkeypatch.setattr(edgar, "get_recent_filings", fake_recent)
    te.call_tool("sec_filings", ticker="AAPL", as_of="2019-06-30", days=400)
    assert seen["as_of"] == "2019-06-30"
    assert seen["days"] == 400


def test_call_tool_sec_filings_with_as_of_never_falls_back_to_unbounded_data(monkeypatch):
    monkeypatch.setattr(edgar, "get_recent_filings", lambda ticker, **kw: [])
    import backend.sec_data as sec_data

    def boom(*args, **kwargs):
        raise AssertionError("unbounded local SEC fallback must not run for an as_of query")

    monkeypatch.setattr(sec_data, "SECData", boom)
    assert te.call_tool("sec_filings", ticker="AAPL", as_of="2019-06-30") == []


def test_call_tool_live_summary_passes_as_of(monkeypatch):
    seen = {}

    def fake_summary(ticker, **kwargs):
        seen.update(kwargs)
        return {"ticker": ticker, "material_events": []}

    monkeypatch.setattr(edgar, "get_ticker_live_summary", fake_summary)
    te.call_tool("edgar_live_summary", ticker="AAPL", as_of="2019-06-30", days=90)
    assert seen["as_of"] == "2019-06-30"
    assert seen["days"] == 90


# ── evidence_resolver.resolve with state.as_of ───────────────────────────────

def _state(as_of=None):
    state = WorkflowState(run_id="r", user_query="q", intent="agentic",
                          risk_class="medium", entities=[], tickers=["AAPL"],
                          validated_tickers=["AAPL"])
    state.as_of = as_of
    return state


def _req(kind):
    return EvidenceRequest(kind=kind, subject="AAPL", focus="supply chain",
                           discriminates=["H1"])


def test_filing_disclosure_requests_filings_bounded_to_as_of(monkeypatch):
    calls = []

    def fake_call_tool(name, **kwargs):
        calls.append((name, kwargs))
        return []

    monkeypatch.setattr(er, "call_tool", fake_call_tool)
    er.resolve(_req("filing_disclosure"), _state("2019-06-30"))
    # Only periodic reports carry the disclosure text; 8-Ks belong to material_events
    # and must not push the annual report out of the newest-N window.
    assert calls == [("sec_filings", {"ticker": "AAPL", "as_of": "2019-06-30", "days": 400,
                                      "forms": ["10-K", "10-Q", "20-F", "40-F"]})]


def test_call_tool_sec_filings_honours_requested_forms(monkeypatch):
    seen = {}

    def fake_recent(ticker, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(edgar, "get_recent_filings", fake_recent)
    te.call_tool("sec_filings", ticker="AAPL", as_of="2019-06-30", forms=["10-K", "10-Q"])
    assert seen["forms"] == ["10-K", "10-Q"]


def test_call_tool_sec_filings_default_forms_cover_domestic_and_foreign_issuers(monkeypatch):
    seen = {}

    def fake_recent(ticker, **kwargs):
        seen.update(kwargs)
        return [{"accession": "x"}]

    monkeypatch.setattr(edgar, "get_recent_filings", fake_recent)
    te.call_tool("sec_filings", ticker="AAPL")
    assert seen["forms"] == ["10-K", "10-Q", "8-K", "20-F", "40-F", "6-K"]


def test_material_events_requests_the_90_days_before_as_of(monkeypatch):
    calls = []

    def fake_call_tool(name, **kwargs):
        calls.append((name, kwargs))
        return {"ticker": "AAPL", "material_events": [{"form": "8-K", "filed": "2019-06-10",
                                                        "accession": "a"}]}

    monkeypatch.setattr(er, "call_tool", fake_call_tool)
    er.resolve(_req("material_events"), _state("2019-06-30"))
    assert calls == [("edgar_live_summary", {"ticker": "AAPL", "as_of": "2019-06-30", "days": 90})]


@pytest.mark.parametrize("kind", ["portfolio_context", "model_signal"])
def test_kinds_without_a_point_in_time_source_fail_loudly(monkeypatch, kind):
    def fake_call_tool(name, **kwargs):
        raise AssertionError(f"{kind} must not fetch current data for an as_of query")

    monkeypatch.setattr(er, "call_tool", fake_call_tool)
    resolved = er.resolve(_req(kind), _state("2019-06-30"))
    assert resolved.unavailable is not None
    assert resolved.unavailable.reason == "not_point_in_time"
    assert resolved.packets == []
    assert resolved.observation_text.startswith("[EVIDENCE UNAVAILABLE")


def test_without_as_of_tools_are_called_exactly_as_before(monkeypatch):
    calls = []

    def fake_call_tool(name, **kwargs):
        calls.append((name, kwargs))
        return {"ticker": "AAPL", "pe_ratio": 30}

    monkeypatch.setattr(er, "call_tool", fake_call_tool)
    er.resolve(_req("market_state"), _state(None))
    assert calls == [("stock_detail", {"ticker": "AAPL"})]


# ── the as_of date flows from the run into state and prompt ──────────────────

def test_run_react_loop_takes_as_of_from_the_run_and_states_it_in_the_prompt():
    brain = ScriptedBrain(outputs=["Answer: nothing yet\nCites:\n"])
    state = run_react_loop("As of 2019-06-30, does AAPL face a material downside risk?",
                           brain=brain,
                           user_context={"validated_tickers": ["AAPL"], "as_of": "2019-06-30"})
    assert state.as_of == "2019-06-30"
    assert "on or before 2019-06-30" in brain.prompts[0]


def test_prompt_has_no_as_of_line_without_as_of():
    assert "on or before" not in build_prompt(_state(None))
