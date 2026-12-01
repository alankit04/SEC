"""Point-in-time numbers (Phase B piece 2).

financial_fundamentals as of T comes from EDGAR XBRL company facts, counting only
facts FILED on or before T. market_state as of T comes from daily closes ending at
T, reported as ratios only: yfinance back-adjusts old prices for later splits and
dividends, so an absolute price would carry post-T information; ratios inside the
window do not.

The math is pure (no network); the wrappers are tested with fakes.
"""
import math

import pandas as pd
import pytest

import backend.point_in_time as pit
import raphi.orchestrators.evidence_resolver as er
import raphi.orchestrators.tool_executor as te
from raphi.orchestrators.state import EvidenceRequest, WorkflowState


def _fact(start, end, val, form, filed, accn):
    fact = {"end": end, "val": val, "form": form, "filed": filed, "accn": accn}
    if start:
        fact["start"] = start
    return fact


def _facts(concepts, unit="USD"):
    return {"facts": {"us-gaap": {
        name: {"units": {unit if name != "EarningsPerShareDiluted" else "USD/shares": rows}}
        for name, rows in concepts.items()
    }}}


# ── fundamentals from XBRL facts ─────────────────────────────────────────────

def test_annual_revenue_is_the_latest_fiscal_year_filed_on_or_before_as_of():
    facts = _facts({"Revenues": [
        _fact("2017-01-01", "2017-12-31", 100, "10-K", "2018-02-20", "k-2017"),
        _fact("2018-01-01", "2018-12-31", 120, "10-K", "2019-02-20", "k-2018"),
        _fact("2019-01-01", "2019-12-31", 150, "10-K", "2020-02-20", "k-2019"),  # filed after as_of
    ]})
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "Revenue (fiscal year ended 2018-12-31): 120 USD" in out["summary"]
    assert "150" not in out["summary"]


def test_a_restatement_filed_after_as_of_is_ignored():
    facts = _facts({"Revenues": [
        _fact("2018-01-01", "2018-12-31", 120, "10-K", "2019-02-20", "k-2018"),
        # The same fiscal year restated in a later 10-K: unknown at as_of.
        _fact("2018-01-01", "2018-12-31", 999, "10-K", "2020-02-20", "k-2019"),
    ]})
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "Revenue (fiscal year ended 2018-12-31): 120 USD" in out["summary"]
    assert "999" not in out["summary"]


def test_revenue_is_read_across_the_names_it_has_been_reported_under():
    facts = _facts({
        "SalesRevenueNet": [
            _fact("2016-10-01", "2017-09-30", 229, "10-K", "2017-11-03", "k-fy17"),
        ],
        "RevenueFromContractWithCustomerExcludingAssessedTax": [
            _fact("2017-10-01", "2018-09-29", 265, "10-K", "2018-11-05", "k-fy18"),
        ],
    })
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "Revenue (fiscal year ended 2018-09-29): 265 USD" in out["summary"]
    assert "Revenue growth vs prior fiscal year: +15.7%" in out["summary"]


def test_a_quarter_is_never_taken_for_a_fiscal_year():
    facts = _facts({"Revenues": [
        _fact("2018-01-01", "2018-12-31", 120, "10-K", "2019-02-20", "k-2018"),
        _fact("2019-01-01", "2019-03-31", 40, "10-Q", "2019-05-01", "q1-2019"),
    ]})
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "Revenue (fiscal year ended 2018-12-31): 120 USD" in out["summary"]
    assert "Revenue (latest quarter ended 2019-03-31): 40 USD" in out["summary"]


def test_balance_sheet_items_use_the_latest_period_filed_by_as_of():
    facts = _facts({"Assets": [
        _fact(None, "2018-12-31", 500, "10-K", "2019-02-20", "k-2018"),
        _fact(None, "2019-03-31", 520, "10-Q", "2019-05-01", "q1-2019"),
        _fact(None, "2019-06-30", 540, "10-Q", "2019-08-01", "q2-2019"),  # filed after as_of
    ]})
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "Total assets (as of 2019-03-31): 520 USD" in out["summary"]


def test_each_number_names_the_filing_it_came_from():
    facts = _facts({"Revenues": [
        _fact("2018-01-01", "2018-12-31", 120, "10-K", "2019-02-20", "k-2018"),
    ]})
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "[10-K filed 2019-02-20, accession k-2018]" in out["summary"]
    assert out["citations"][0] == {"concept": "Revenues", "period_end": "2018-12-31",
                                   "value": 120, "source_form": "10-K",
                                   "source_filed": "2019-02-20", "accession": "k-2018"}


def test_margins_are_derived_from_same_year_figures():
    facts = _facts({
        "Revenues": [_fact("2018-01-01", "2018-12-31", 200, "10-K", "2019-02-20", "k")],
        "NetIncomeLoss": [_fact("2018-01-01", "2018-12-31", 30, "10-K", "2019-02-20", "k")],
    })
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "Net margin (fiscal year ended 2018-12-31): 15.0%" in out["summary"]


def test_no_facts_filed_by_as_of_gives_no_summary():
    facts = _facts({"Revenues": [
        _fact("2019-01-01", "2019-12-31", 150, "10-K", "2020-02-20", "k-2019"),
    ]})
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "summary" not in out
    assert out["citations"] == []


# ── market state from daily closes ───────────────────────────────────────────

def _closes(values, start="2018-06-01"):
    index = pd.bdate_range(start=start, periods=len(values))
    return pd.Series(values, index=index, dtype=float)


def test_market_returns_use_only_closes_on_or_before_as_of():
    stock = _closes([100.0] * 260 + [200.0] * 5)        # jump AFTER the window
    spy = _closes([300.0] * 265)
    as_of = stock.index[259].date().isoformat()
    out = pit.market_from_closes(stock, spy, as_of)
    assert "12-month return: +0.0%" in out["summary"]


def test_market_summary_reports_no_absolute_price():
    stock = _closes([123.45 + i * 0.01 for i in range(260)])
    spy = _closes([300.0 + i * 0.01 for i in range(260)])
    out = pit.market_from_closes(stock, spy, stock.index[-1].date().isoformat())
    assert "123.45" not in out["summary"]
    assert "price" not in out


def test_beta_against_spy_is_measured():
    spy_returns = [0.01 if i % 2 else -0.01 for i in range(259)]
    spy_vals, stock_vals = [100.0], [100.0]
    for r in spy_returns:
        spy_vals.append(spy_vals[-1] * (1 + r))
        stock_vals.append(stock_vals[-1] * (1 + 2 * r))
    out = pit.market_from_closes(_closes(stock_vals), _closes(spy_vals),
                                 _closes(stock_vals).index[-1].date().isoformat())
    assert "Beta vs SPY (1 year): 2.00" in out["summary"]


def test_drawdown_from_52_week_high():
    stock = _closes([100.0] * 200 + [80.0] * 60)
    spy = _closes([300.0] * 260)
    out = pit.market_from_closes(stock, spy, stock.index[-1].date().isoformat())
    assert "Drawdown from 52-week high: -20.0%" in out["summary"]


def test_too_little_history_gives_no_summary():
    stock = _closes([100.0, 101.0])
    spy = _closes([300.0, 301.0])
    out = pit.market_from_closes(stock, spy, stock.index[-1].date().isoformat())
    assert "summary" not in out


# ── network wrappers (faked) ─────────────────────────────────────────────────

def test_company_facts_are_fetched_once_per_ticker(monkeypatch):
    import backend.edgar_live as edgar
    edgar._cache.clear()
    urls = []
    monkeypatch.setattr(edgar, "_cik_from_ticker", lambda t: "0000320193")
    monkeypatch.setattr(edgar, "_get", lambda url, **kw: urls.append(url) or {"facts": {}})
    edgar.get_company_facts("AAPL")
    edgar.get_company_facts("AAPL")
    edgar._cache.clear()
    assert urls == ["https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"]


def test_market_state_as_of_fetches_history_that_ends_at_as_of(monkeypatch):
    requested = []

    def fake_closes(ticker, start, end):
        requested.append((ticker, start, end))
        return _closes([100.0 + i for i in range(260)], start="2018-06-01")

    monkeypatch.setattr(pit, "_daily_closes", fake_closes)
    out = pit.market_state_as_of("AAPL", "2019-06-30")
    assert [r[0] for r in requested] == ["AAPL", "SPY"]
    assert all(r[2] == "2019-07-01" for r in requested)   # yfinance end is exclusive
    assert out["ticker"] == "AAPL"


# ── wiring: call_tool and the resolver ───────────────────────────────────────

def test_call_tool_routes_point_in_time_tools(monkeypatch):
    seen = []
    monkeypatch.setattr(pit, "fundamentals_as_of",
                        lambda ticker, as_of: seen.append(("f", ticker, as_of)) or {"ticker": ticker})
    monkeypatch.setattr(pit, "market_state_as_of",
                        lambda ticker, as_of: seen.append(("m", ticker, as_of)) or {"ticker": ticker})
    te.call_tool("xbrl_fundamentals", ticker="AAPL", as_of="2019-06-30")
    te.call_tool("price_history", ticker="AAPL", as_of="2019-06-30")
    assert seen == [("f", "AAPL", "2019-06-30"), ("m", "AAPL", "2019-06-30")]


def _state(as_of):
    state = WorkflowState(run_id="r", user_query="q", intent="agentic",
                          risk_class="medium", entities=[], tickers=["AAPL"],
                          validated_tickers=["AAPL"])
    state.as_of = as_of
    return state


def test_no_numbers_known_by_as_of_is_evidence_unavailable(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {
        "ticker": "AAPL", "as_of": "2019-06-30", "source_type": "sec",
        "provider": "SEC EDGAR XBRL company facts (filed on or before as_of)", "citations": []})
    resolved = er.resolve(EvidenceRequest(kind="financial_fundamentals", subject="AAPL",
                                          focus="scale", discriminates=["H1"]),
                          _state("2019-06-30"))
    assert resolved.unavailable is not None
    assert resolved.unavailable.reason == "empty_result"


@pytest.mark.parametrize("kind, tool", [("financial_fundamentals", "xbrl_fundamentals"),
                                        ("market_state", "price_history")])
def test_resolver_uses_point_in_time_sources_for_numbers(monkeypatch, kind, tool):
    calls = []

    def fake_call_tool(name, **kwargs):
        calls.append((name, kwargs))
        return {"ticker": "AAPL", "as_of": "2019-06-30", "summary": "Revenue ...: 1 USD",
                "citations": [{"concept": "Revenues", "source_form": "10-K",
                               "source_filed": "2019-02-20"}]}

    monkeypatch.setattr(er, "call_tool", fake_call_tool)
    resolved = er.resolve(EvidenceRequest(kind=kind, subject="AAPL", focus="scale",
                                          discriminates=["H1"]), _state("2019-06-30"))
    assert calls == [(tool, {"ticker": "AAPL", "as_of": "2019-06-30"})]
    assert resolved.unavailable is None
    assert not resolved.metadata_only            # numbers can ground a status change
    assert "Revenue ...: 1 USD" in resolved.observation_text
