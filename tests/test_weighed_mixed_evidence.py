"""B. When several explanations are still standing and at least one has grounded
support, RAPHI gives a weighed answer instead of UNCERTAIN."""
import pytest

import raphi.orchestrators.evidence_resolver as er
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators.react_loop import run_react_loop

FILING = "Costs of coal ash remediation are uncertain and difficult to estimate."
QUERY = "Does DUK face a material downside risk?"


@pytest.fixture(autouse=True)
def _evidence(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {
        "ticker": "DUK", "revenue": 33365000192, "net_income": 5312000000,
        "quote_url": "https://finance.yahoo.com/quote/DUK"})
    monkeypatch.setattr(er, "_resolve_filing", lambda request, as_of=None: er.ResolvedEvidence(
        observation_text=f"[filing_disclosure] 10-Q filed 2026-11-05\n{FILING}",
        packets=[{"ticker": "DUK", "form": "10-Q", "filed": "2026-11-05",
                  "url": "https://www.sec.gov/Archives/x/duk.htm"}]))


def _ask(kind, ids="H1,H2"):
    return f"Thought: t\nAction: {kind}\nAction Input: subject=DUK; focus=coal ash; discriminates={ids}\n"


SETUP = ("Need: d\nHypotheses:\nH1 DUK's coal ash cleanup is a material risk [status: open]\n"
         "H2 DUK's disclosed risks are small next to its earnings [status: open]\n")
H1_UP = f'Update:\nH1 [strengthened] obs=ev_1 span="{FILING}"\n'
H2_UP = 'Update:\nH2 [strengthened] obs=ev_2 span="net_income=5312000000"\n'


def _run(outputs, query=QUERY, **ctx):
    return run_react_loop(query, brain=ScriptedBrain(outputs=outputs),
                          user_context={"validated_tickers": ["DUK"], **ctx})


BOTH = [SETUP + _ask("filing_disclosure"), H1_UP + _ask("financial_fundamentals"),
        H2_UP + "Answer: mixed\nCites: ev_1, ev_2\n"]


def test_two_supported_explanations_give_a_weighed_answer_with_both_cited():
    s = _run(BOTH)
    assert s.outcome["status"] == "CONCLUDED" and s.outcome["reason"] == "weighed_mixed"
    assert s.outcome["basis"] == "weighed_mixed" and s.outcome["verdict"] is None
    for text in ("coal ash cleanup is a material risk", "small next to its earnings",
                 FILING, "net income 5.31 billion", "ev_1", "ev_2"):
        assert text in s.final_answer
    assert "UNCERTAIN" not in s.final_answer
    assert "weighed_verdict" in s.uncertainty_flags


def test_one_supported_explanation_leads_and_the_open_one_is_named():
    s = _run([SETUP + _ask("filing_disclosure"), H1_UP + "Answer: H1\nCites: ev_1\n"])
    assert s.outcome["reason"] == "weighed" and s.outcome["status"] == "CONCLUDED"
    assert s.final_answer.index("coal ash cleanup") < s.final_answer.index("small next to its earnings")


def test_hitting_the_step_limit_also_gives_a_weighed_answer():
    s = _run([SETUP + _ask("filing_disclosure"), H1_UP + _ask("financial_fundamentals")]
             + ["Thought: still thinking\n"] * 10)
    assert s.outcome["status"] == "CONCLUDED"


def test_a_materiality_answer_without_any_figure_says_the_size_is_unknown():
    s = _run([SETUP + _ask("filing_disclosure"), H1_UP + "Answer: H1\nCites: ev_1\n"])
    assert "no figure" in s.final_answer.lower()
    with_figure = _run(BOTH)
    assert "no figure" not in with_figure.final_answer.lower()


def test_nothing_grounded_stays_uncertain():
    s = _run([SETUP + _ask("filing_disclosure"), "Answer: unsure\nCites:\n"])
    assert s.outcome["status"] == "UNCERTAIN"


def test_a_rejected_quote_does_not_count_as_grounded_support():
    bad = 'Update:\nH1 [strengthened] obs=ev_1 span="words that are not in the filing"\n'
    s = _run([SETUP + _ask("filing_disclosure"), bad + "Answer: H1\nCites: ev_1\n",
              "Answer: unsure\nCites:\n"])
    assert s.outcome["status"] == "UNCERTAIN"


def test_support_withdrawn_by_a_later_elimination_is_not_quoted_as_support():
    s = _run([SETUP.replace("H2 DUK's", "H3 A third thing is true [status: open]\nH2 DUK's")
              + _ask("filing_disclosure"), H1_UP + _ask("financial_fundamentals"),
              H2_UP + _ask("market_state"),
              'Update:\nH1 [eliminated] obs=ev_2 span="net_income=5312000000"\nAnswer: H2\nCites: ev_2\n'])
    supported = s.final_answer.split("Ruled out")[0]
    assert "coal ash cleanup" not in supported and "small next to its earnings" in supported


def test_fixed_answer_questions_keep_their_rule_so_exam_scores_stay_comparable():
    fixed = [{"id": "H1", "claim": "DUK faces it", "label": "MATERIAL"},
             {"id": "H2", "claim": "DUK does not", "label": "NOT_MATERIAL"}]
    s = _run([_ask("filing_disclosure"), H1_UP + _ask("financial_fundamentals"),
              H2_UP + "Answer: mixed\nCites: ev_1, ev_2\n"], fixed_hypotheses=fixed)
    assert s.outcome["status"] == "UNCERTAIN" and s.outcome["verdict"] is None


def test_the_output_guardrail_keeps_the_weighed_answer_intact():
    import raphi_server as server
    s = _run(BOTH)
    before = s.final_answer
    data = server._apply_agentic_output_guardrail(s)
    assert FILING in data["final_answer"] and "net income 5.31 billion" in data["final_answer"]
    assert len(data["final_answer"]) >= len(before)


@pytest.mark.parametrize("span, shown", [
    ("net_income=5312000000", "net income 5.31 billion"), ("revenue=850000000", "revenue 850 million"),
    ("beta=0.308", "beta 0.308"), ("revenue_growth=6.2", "revenue growth 6.2%"),
    ("market_cap=3618042019840", "market cap 3.62 trillion"), ("net_income=-2500000", "net income -2.5 million"),
    ("net_income=5312000000; eps=6.82; beta=0.308", "net income 5.31 billion, eps 6.82, beta 0.308"),
    ("revenue=1000000;", "revenue 1 million"),
    ("Rates = 5; see note", "“Rates = 5; see note”"),
    ("A plain sentence from a filing.", "“A plain sentence from a filing.”")])
def test_quotes_are_shown_in_plain_language(span, shown):
    from raphi.orchestrators.answer_text import show_quote
    assert show_quote(span) == shown


def test_a_long_quote_is_clipped_at_a_word():
    from raphi.orchestrators.answer_text import show_quote
    out = show_quote("word " * 100)
    assert len(out) <= 245 and out.endswith("word…”")
