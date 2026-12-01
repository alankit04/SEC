"""The Ask page understands company names, not only ticker symbols."""
import pytest

import raphi_server as server


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Names and real tickers resolve from company_tickers.json alone."""
    import yfinance
    def boom(*a, **k):
        raise AssertionError("ticker resolution must not need the network here")
    monkeypatch.setattr(yfinance, "Ticker", boom)


@pytest.mark.parametrize("query, expected", [
    ("Does Duke Energy face a material downside risk?", ["DUK"]),
    ("Does Duke Energy (DUK) face a material downside risk over the next 12 months?", ["DUK"]),
    ("What are the main risk factors in Apple's latest 10-K?", ["AAPL"]),
    ("Is Microsoft's debt a concern?", ["MSFT"]),
    ("does duke energy face material risk", ["DUK"]),            # multi-word: any case
    ("What risks does Bank of America face?", ["BAC"]),          # "/DE/" suffix in SEC title
    ("How exposed is Alphabet to antitrust?", ["GOOGL"]),        # share classes: first listed
    ("How risky is Berkshire Hathaway's insurance arm?", ["BRK-B"]),
    ("AAPL risk factors", ["AAPL"]),
])
def test_company_names_and_tickers_resolve(query, expected):
    assert server._resolve_react_tickers(query, {}) == expected


def test_two_named_companies_resolve_in_order():
    assert server._resolve_react_tickers("Compare Microsoft's and Apple's debt", {})[:2] == ["MSFT", "AAPL"]


@pytest.mark.parametrize("query", [
    "what is the gap between margins and revenue?",   # "gap" is also a company
    "which risk factors matter?",
])
def test_ordinary_lowercase_words_are_not_companies(query):
    assert server._company_mentions(query) == []


def test_a_name_shared_by_different_companies_stays_unresolved(monkeypatch):
    monkeypatch.setattr(server, "_COMPANY_NAME_LOOKUP", None)
    rows = {"0": {"ticker": "AAPL", "title": "Acme Corp", "cik_str": 1},
            "1": {"ticker": "MSFT", "title": "Acme Inc", "cik_str": 2}}
    import json
    monkeypatch.setattr(json, "load", lambda fh: rows)
    assert "acme" not in server._build_company_name_lookup()


def test_an_uppercase_ticker_is_read_as_the_ticker_not_a_same_named_company():
    # "AGI" is Alamos Gold's ticker and also the name of a different company.
    assert server._resolve_react_tickers("AGI risk factors", {}) == ["AGI"]


def _ask(monkeypatch, query):
    """POST the question with the loop replaced; returns (tickers the loop got, response)."""
    from fastapi.testclient import TestClient
    from raphi.orchestrators.state import WorkflowState
    monkeypatch.setenv("RAPHI_REACT_LOOP", "1")
    seen = []
    def fake_loop(q, history=None, user_context=None):
        seen.append(user_context["validated_tickers"])
        return WorkflowState(run_id="r", user_query=q, intent="agentic", risk_class="medium",
                             entities=[], tickers=[], final_answer="ok")
    monkeypatch.setattr(server, "_select_agentic_runner", lambda: fake_loop)
    r = TestClient(server.app).post("/api/agentic/query", json={"query": query},
                                    headers={"X-API-Key": "test-key"})
    return seen, r.json()


def test_a_question_naming_a_company_reaches_the_loop(monkeypatch):
    seen, _ = _ask(monkeypatch, "Does Duke Energy face a material downside risk?")
    assert seen == [["DUK"]]


def test_small_talk_still_never_enters_the_loop(monkeypatch):
    seen, body = _ask(monkeypatch, "hello, who are you?")
    assert seen == [] and body["intent"] == "general"


@pytest.mark.parametrize("query", ["Hello, how are you?", "Hello there", "Thanks!"])
def test_a_greeting_that_is_also_a_company_name_is_small_talk(monkeypatch, query):
    seen, body = _ask(monkeypatch, query)   # "Hello Group Inc." is a listed company
    assert seen == [] and body["intent"] == "general"


def test_a_greeting_does_not_add_a_company_to_a_real_question():
    assert server._resolve_react_tickers("Hello, is Apple's debt a risk?", {}) == ["AAPL"]
