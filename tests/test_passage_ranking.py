"""Passage matching ranks by relevance, not by first occurrence.

The whole focus phrase beats a lone word ("credit losses" must not settle for
"credit card"); singular/plural forms match each other; with no phrase match, a
passage holding more of the focus words wins. A weak match in the main document
does not stop the search: exhibits are searched and the strongest passage wins.
"""
import backend.edgar_live as edgar
import raphi.orchestrators.evidence_resolver as er
from raphi.orchestrators.state import EvidenceRequest, WorkflowState

FILLER = "This sentence is unrelated filler text. " * 40


def test_the_whole_phrase_beats_an_earlier_single_word():
    text = ("Chase Bank is the principal credit card issuing bank. " + FILLER
            + "The allowance for credit losses rose to 13.4 billion dollars.")
    _, passages = er._find_passages(text, "credit losses")
    assert passages.startswith("The allowance for credit losses rose")


def test_singular_and_plural_forms_match_each_other():
    text = FILLER + "We recorded a credit loss on the loan portfolio."
    score, passages = er._find_passages(text, "credit losses")
    assert "We recorded a credit loss on the loan portfolio." in passages
    assert score >= er.PHRASE_SCORE


def test_more_focus_words_rank_higher_without_a_phrase_match():
    text = ("Risk is inherent in business. " + FILLER
            + "Concentration among a few suppliers creates dependence.")
    _, passages = er._find_passages(text, "supplier concentration risk")
    assert passages.startswith("Concentration among a few suppliers")


def test_no_focus_word_gives_no_passage():
    assert er._find_passages(FILLER, "litigation") == (0, "")


def test_extract_passages_keeps_its_contract():
    text = FILLER + "Litigation with a former partner is pending."
    assert "Litigation with a former partner is pending." in er._extract_passages(text, "litigation")


# ── across the main document and its exhibits ────────────────────────────────

CIK = "0000019617"
ACCN = "0000019617-19-000057"
BASE = "https://www.sec.gov/Archives/edgar/data/19617/000001961719000057/"
FILING = {"ticker": "JPM", "cik": CIK, "form": "10-K", "filed": "2019-02-26",
          "accession": ACCN, "primary_doc": "corp10k2018.htm", "documents_url": BASE}


def _state():
    return WorkflowState(run_id="r", user_query="q", intent="agentic", risk_class="medium",
                         entities=[], tickers=["JPM"], validated_tickers=["JPM"])


def _wire(monkeypatch, *, main, exhibits):
    fetched = []
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: [dict(FILING)])
    monkeypatch.setattr(edgar, "get_filing_text",
                        lambda a, c, *, primary_doc=None, max_chars=8000:
                        fetched.append("main") or main)
    monkeypatch.setattr(edgar, "get_filing_documents",
                        lambda a, c: [{"name": n, "size": 10 ** 6 - i, "url": BASE + n}
                                      for i, n in enumerate(exhibits)])
    monkeypatch.setattr(edgar, "get_document_text",
                        lambda a, c, name: fetched.append(name) or exhibits[name])
    return fetched


def _req(focus):
    return EvidenceRequest(kind="filing_disclosure", subject="JPM", focus=focus,
                           discriminates=["H1"])


def test_a_weak_main_match_yields_to_a_phrase_match_in_an_exhibit(monkeypatch):
    _wire(monkeypatch,
          main="Chase Bank USA is the principal credit card issuing bank.",
          exhibits={"exhibit13.htm": "The allowance for credit losses was 13.4 billion."})
    resolved = er.resolve(_req("credit losses"), _state())
    assert "The allowance for credit losses was 13.4 billion." in resolved.observation_text
    assert "exhibit exhibit13.htm" in resolved.observation_text


def test_a_phrase_match_in_the_main_document_reads_no_exhibits(monkeypatch):
    fetched = _wire(monkeypatch,
                    main="The allowance for credit losses was 13.4 billion.",
                    exhibits={"exhibit13.htm": "unused"})
    er.resolve(_req("credit losses"), _state())
    assert fetched == ["main"]


def test_a_weak_main_match_is_kept_when_exhibits_are_weaker(monkeypatch):
    _wire(monkeypatch,
          main="Chase Bank USA is the principal credit card issuing bank.",
          exhibits={"exhibit13.htm": "Nothing relevant here."})
    resolved = er.resolve(_req("credit losses"), _state())
    assert resolved.unavailable is None
    assert "credit card issuing bank" in resolved.observation_text
    assert "exhibit" not in resolved.observation_text.split("\n")[0]
