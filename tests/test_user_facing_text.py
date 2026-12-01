"""C. The answer reads as plain language: no Python lists, reason codes or hypothesis ids."""
import re

import pytest

import raphi.orchestrators.evidence_resolver as er
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators.react_loop import run_react_loop

FILING = "Coal ash cleanup costs are uncertain and difficult to estimate."
SETUP = ("Need: d\nHypotheses:\nH1 coal ash is a material risk [status: open]\n"
         "H2 the disclosed risks are routine [status: open]\n")
REASONS = ("iteration_cap", "multiple_open", "no_survivors", "no_grounded_elimination",
           "no_quantitative_anchor", "answer_cites_non_discriminating_evidence", "no_valid_ticker")


@pytest.fixture(autouse=True)
def _evidence(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {
        "ticker": "DUK", "net_income": 5312000000, "quote_url": "https://finance.yahoo.com/quote/DUK"})
    monkeypatch.setattr(er, "_resolve_filing", lambda request, as_of=None: er.ResolvedEvidence(
        observation_text=f"[filing_disclosure] 10-Q filed 2026-11-05\n{FILING}",
        packets=[{"ticker": "DUK", "form": "10-Q", "filed": "2026-11-05", "url": "https://www.sec.gov/x.htm"}]))


def _ask(kind):
    return f"Thought: t\nAction: {kind}\nAction Input: subject=DUK; focus=coal ash; discriminates=H1,H2\n"


def _run(outputs, query="Is DUK's coal ash a material risk?"):
    return run_react_loop(query, brain=ScriptedBrain(outputs=outputs),
                          user_context={"validated_tickers": ["DUK"]})


def _plain(text):
    assert not re.search(r"\[['\"]", text), f"python list in: {text}"
    assert not re.search(r"\bH\d+\b", text), f"hypothesis id in: {text}"
    assert "UNCERTAIN" not in text
    for code in REASONS:
        assert code not in text


def _one_sentence(text):
    assert text.endswith(".") and len(re.findall(r"[.!?](?:\s|$)", text)) == 1, text


ELIM_BOTH = (f'Update:\nH1 [eliminated] obs=ev_1 span="{FILING}"\nH2 [eliminated] obs=ev_1 span="{FILING}"\n'
             "Answer: none\nCites: ev_1\n")
ELIM_H2 = f'Update:\nH2 [eliminated] obs=ev_1 span="{FILING}"\n'


@pytest.mark.parametrize("outputs, reason, says", [
    ([SETUP + _ask("filing_disclosure"), "Answer: unsure\nCites:\n"], "multiple_open", "DUK 10-Q filed 2026-11-05"),
    ([SETUP + _ask("filing_disclosure")] + ["Thought: hm\n"] * 12, "iteration_cap", "DUK 10-Q filed 2026-11-05"),
    ([SETUP + _ask("filing_disclosure"), ELIM_BOTH], "no_survivors", "contradicted"),
    ([SETUP + _ask("filing_disclosure"), ELIM_H2 + "Answer: H1\nCites: ev_1\n"], "no_quantitative_anchor",
     "no figure"),
    (["Answer: unsure\nCites:\n"], "no_survivors", "DUK"),
    (["Need: d\nHypotheses:\nH1 only one [status: open]\n" + _ask("filing_disclosure"),
      "Answer: H1 is certain\nCites:\n"], "no_grounded_elimination", "DUK 10-Q"),
])
def test_uncertain_is_one_plain_sentence_saying_what_is_known_and_missing(outputs, reason, says):
    s = _run(outputs)
    assert s.outcome["status"] == "UNCERTAIN" and s.outcome["reason"] == reason   # code stays in outcome
    _plain(s.final_answer)
    _one_sentence(s.final_answer)
    assert says in s.final_answer


def test_an_unsupported_draft_answer_is_withheld_in_plain_words():
    s = _run([SETUP + _ask("filing_disclosure"), ELIM_H2 + _ask("financial_fundamentals"),
              "Answer: trust me\nCites: ev_2\n"], query="Is coal ash a concern for DUK?")
    assert s.outcome["reason"] == "answer_cites_non_discriminating_evidence"
    assert "answer_unsupported_citations" in s.uncertainty_flags
    _plain(s.final_answer)
    _one_sentence(s.final_answer)
    assert "trust me" not in s.final_answer


def test_evidence_that_could_not_be_fetched_is_stated(monkeypatch):
    monkeypatch.setattr(er, "_resolve_filing", lambda request, as_of=None: er._unavailable(
        "filing_disclosure", "DUK", "no_filings"))
    s = _run([SETUP + _ask("filing_disclosure"), "Answer: unsure\nCites:\n"])
    _plain(s.final_answer)
    assert "could not" in s.final_answer.lower() and "DUK" in s.final_answer


def test_conclusions_do_not_show_python_quotes_or_hypothesis_ids():
    s = _run([SETUP + _ask("filing_disclosure"), ELIM_H2 + _ask("financial_fundamentals"),
              "Answer: H1 is what remains, not H2.\nCites: ev_1\n"], query="What drives DUK's coal ash exposure?")
    assert s.outcome["status"] == "CONCLUDED"
    _plain(s.final_answer)
    assert "coal ash is a material risk" in s.final_answer


def test_an_unrecognised_company_gets_a_plain_request(monkeypatch):
    from fastapi.testclient import TestClient
    import raphi_server as server
    monkeypatch.setenv("RAPHI_REACT_LOOP", "1")
    monkeypatch.setattr(server, "_resolve_react_tickers", lambda q, c: [])
    data = TestClient(server.app).post("/api/agentic/query", json={"query": "What are the filing risks?"},
                                       headers={"X-API-Key": "test-key"}).json()
    assert data["outcome"]["reason"] == "no_valid_ticker"
    _plain(data["final_answer"])
    assert "ticker" in data["final_answer"]
