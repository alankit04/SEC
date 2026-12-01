"""Foreign private issuers (20-F / 40-F / 6-K filers such as TSM, ASML, SAP, TM).

They file 20-F or 40-F annual reports and 6-K interim/current reports instead of
10-K / 10-Q / 8-K, and many report XBRL facts under IFRS (ifrs-full) in their own
currency, often alongside a USD "convenience translation" of the latest year.
The reporting currency wins, and no figure is ever compared across currencies.
"""
from unittest.mock import patch

import pytest

import backend.edgar_live as edgar
import backend.point_in_time as pit
import raphi.orchestrators.evidence_resolver as er
import raphi.orchestrators.tool_executor as te
from raphi.orchestrators.state import EvidenceRequest, WorkflowState


def _fact(start, end, val, form, filed, accn="a"):
    fact = {"end": end, "val": val, "form": form, "filed": filed, "accn": accn}
    if start:
        fact["start"] = start
    return fact


def _facts(taxonomy_concepts):
    """{taxonomy: {concept: {unit: [facts]}}} -> companyfacts JSON."""
    return {"facts": {tax: {name: {"units": units} for name, units in concepts.items()}
                      for tax, concepts in taxonomy_concepts.items()}}


FY17 = ("2017-01-01", "2017-12-31")
FY18 = ("2018-01-01", "2018-12-31")


# ── IFRS and foreign-currency fundamentals ───────────────────────────────────

def test_ifrs_revenue_from_a_20f_is_read_in_its_reporting_currency():
    facts = _facts({"ifrs-full": {"Revenue": {"TWD": [
        _fact(*FY17, 977, "20-F", "2018-04-20", "f-2017"),
        _fact(*FY18, 1031, "20-F", "2019-04-22", "f-2018"),
    ]}}})
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert ("Revenue (fiscal year ended 2018-12-31): 1,031 TWD "
            "[20-F filed 2019-04-22, accession f-2018]") in out["summary"]
    assert "Revenue growth vs prior fiscal year: +5.5%" in out["summary"]


def test_the_reporting_currency_wins_over_a_usd_convenience_translation():
    facts = _facts({"ifrs-full": {"Revenue": {
        "TWD": [_fact(*FY17, 977, "20-F", "2018-04-20"),
                _fact(*FY18, 1031, "20-F", "2019-04-22")],
        "USD": [_fact(*FY18, 34, "20-F", "2019-04-22")],    # convenience translation
    }}})
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "Revenue (fiscal year ended 2018-12-31): 1,031 TWD" in out["summary"]
    assert "34 USD" not in out["summary"]


def test_ifrs_net_income_is_the_amount_attributable_to_owners_of_the_parent():
    facts = _facts({"ifrs-full": {
        "ProfitLoss": {"EUR": [_fact(*FY18, 4100, "20-F", "2019-02-28")]},   # includes NCI
        "ProfitLossAttributableToOwnersOfParent": {"EUR": [
            _fact(*FY18, 4000, "20-F", "2019-02-28")]},
    }})
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "Net income (fiscal year ended 2018-12-31): 4,000 EUR" in out["summary"]
    assert "4,100" not in out["summary"]


@pytest.mark.parametrize("label, concept, unit, value, expected", [
    ("Operating income", "ProfitLossFromOperatingActivities", "EUR", 5000,
     "Operating income (fiscal year ended 2018-12-31): 5,000 EUR"),
    ("Diluted EPS", "DilutedEarningsLossPerShare", "EUR/shares", 3.42,
     "Diluted EPS (fiscal year ended 2018-12-31): 3.42 EUR/shares"),
])
def test_ifrs_income_statement_items(label, concept, unit, value, expected):
    facts = _facts({"ifrs-full": {concept: {unit: [_fact(*FY18, value, "20-F", "2019-02-28")]}}})
    assert expected in pit.fundamentals_from_facts(facts, "2019-06-30")["summary"]


@pytest.mark.parametrize("concept, expected", [
    ("Assets", "Total assets (as of 2018-12-31): 9 JPY"),
    ("Liabilities", "Total liabilities (as of 2018-12-31): 9 JPY"),
    ("EquityAttributableToOwnersOfParent", "Stockholders' equity (as of 2018-12-31): 9 JPY"),
    ("CashAndCashEquivalents", "Cash and equivalents (as of 2018-12-31): 9 JPY"),
    ("LongtermBorrowings", "Long-term debt (as of 2018-12-31): 9 JPY"),
])
def test_ifrs_balance_sheet_items(concept, expected):
    facts = _facts({"ifrs-full": {concept: {"JPY": [
        _fact(None, "2018-12-31", 9, "20-F", "2019-06-20")]}}})
    assert expected in pit.fundamentals_from_facts(facts, "2019-06-30")["summary"]


def test_us_gaap_in_a_foreign_currency_from_a_20f():
    facts = _facts({"us-gaap": {"RevenueFromContractWithCustomerExcludingAssessedTax": {
        "EUR": [_fact(*FY18, 10944, "20-F", "2019-02-06")]}}})
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "Revenue (fiscal year ended 2018-12-31): 10,944 EUR [20-F filed 2019-02-06" in out["summary"]


def test_a_company_that_switched_from_us_gaap_to_ifrs_reads_across_both():
    facts = _facts({
        "us-gaap": {"Revenues": {"JPY": [_fact(*FY17, 290, "20-F", "2018-06-22")]}},
        "ifrs-full": {"Revenue": {"JPY": [_fact(*FY18, 300, "20-F", "2019-06-21")]}},
    })
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "Revenue (fiscal year ended 2018-12-31): 300 JPY" in out["summary"]
    assert "Revenue growth vs prior fiscal year: +3.4%" in out["summary"]


def test_margins_are_never_computed_across_currencies():
    facts = _facts({"ifrs-full": {
        "Revenue": {"TWD": [_fact(*FY18, 1000, "20-F", "2019-04-22")]},
        "ProfitLossAttributableToOwnersOfParent": {"USD": [_fact(*FY18, 11, "20-F", "2019-04-22")]},
    }})
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "Net margin" not in out["summary"]


def test_6k_interim_facts_count_as_periodic():
    facts = _facts({"ifrs-full": {"Revenue": {"TWD": [
        _fact(*FY18, 1031, "20-F", "2019-04-22"),
        _fact("2019-01-01", "2019-03-31", 219, "6-K", "2019-04-18"),
    ]}}})
    out = pit.fundamentals_from_facts(facts, "2019-06-30")
    assert "Revenue (latest quarter ended 2019-03-31): 219 TWD [6-K filed 2019-04-18" in out["summary"]


# ── filing forms ─────────────────────────────────────────────────────────────

def test_live_filing_lookup_includes_foreign_issuer_forms(monkeypatch):
    seen = {}
    monkeypatch.setattr(edgar, "get_recent_filings",
                        lambda ticker, **kw: seen.update(kw) or [{"accession": "x"}])
    te.call_tool("sec_filings", ticker="TSM")
    assert seen["forms"] == ["10-K", "10-Q", "8-K", "20-F", "40-F", "6-K"]


def _state(as_of=None):
    state = WorkflowState(run_id="r", user_query="q", intent="agentic",
                          risk_class="medium", entities=[], tickers=["TSM"],
                          validated_tickers=["TSM"])
    state.as_of = as_of
    return state


def test_as_of_filing_disclosure_includes_foreign_annual_reports(monkeypatch):
    calls = []
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: calls.append((name, kw)) or [])
    er.resolve(EvidenceRequest(kind="filing_disclosure", subject="TSM", focus="risk",
                               discriminates=["H1"]), _state("2019-06-30"))
    assert calls[0][1]["forms"] == ["10-K", "10-Q", "20-F", "40-F"]


@pytest.mark.parametrize("forms, picked", [
    (["6-K", "20-F", "6-K"], "20-F"),
    (["6-K", "40-F"], "40-F"),
    (["6-K", "6-K"], "6-K"),
    (["10-Q", "10-K"], "10-K"),
])
def test_pick_filing_prefers_annual_reports_of_either_kind(forms, picked):
    filings = [{"form": f, "accession": f"a{i}"} for i, f in enumerate(forms)]
    assert er._pick_filing(filings)["form"] == picked


def test_live_summary_includes_20f_and_6k():
    cik = "0001046179"
    payload = {"filings": {"recent": {
        "form": ["6-K", "20-F", "8-K"],
        "filingDate": ["2019-06-10", "2019-04-22", "2019-05-01"],
        "accessionNumber": ["k6", "f20", "k8"],
        "primaryDocument": ["a.htm", "b.htm", "c.htm"],
        "reportDate": ["", "", ""],
    }, "files": []}}
    edgar._cache.clear()
    with patch.object(edgar, "_cik_from_ticker", return_value=cik), \
         patch.object(edgar, "_get", return_value=payload):
        summary = edgar.get_ticker_live_summary("TSM", days=120, as_of="2019-06-30")
    edgar._cache.clear()
    assert [f["accession"] for f in summary["filings"]] == ["f20"]
    assert [e["accession"] for e in summary["material_events"]] == ["k6", "k8"]
