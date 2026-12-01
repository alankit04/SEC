"""P4: CONCLUDED, WEIGHED or INSUFFICIENT - every branch, and what the reader is told."""
import re
from pathlib import Path

import pytest

import raphi.orchestrators.evidence_resolver as er
from raphi.brain.interface import BrainOutput
from raphi.brain.scripted import ScriptedBrain
from raphi.evidence.contract import Evidence, Fact, Source
from raphi.evidence.result import ResolvedEvidence
from raphi.orchestrators import decision as d
from raphi.orchestrators.react_loop import run_react_loop
from raphi.orchestrators.state import Hypothesis, WorkflowState
from raphi.orchestrators.validity import EntailmentVerifier, EvidencePolicy

EDGAR = "https://www.sec.gov/Archives/edgar/data/1/{:018d}/d.htm"
DEBT_Q = "Total debt was $90 billion"
COVER_Q = "Interest coverage was 1.1 times; debt rose"
LEV = dict(id="H1", claim="Leverage is high", needs=["total_debt", "interest_coverage"])
CONC = dict(id="H2", claim="Customer concentration is the problem", needs=["customer_concentration"])


def ev(i, tier=1, doc=None, status="ok", facts=()):
    return Evidence(i, "filing_search", "DUK", "p", list(facts), Source(EDGAR.format(doc or int(i[3:])), "SEC", "10-K", tier), status=status)


def build(h1, h2, *items, spans=(), **kw):
    s = WorkflowState(run_id="r", user_query="q", intent="", risk_class="", entities=[], tickers=[])
    s.validated_tickers, s.strict = ["DUK"], True
    s.hypotheses = [h for h in (h1, h2) if h]
    s.evidence = {e.id: e for e in items}
    s.evidence_status = {e.id: {"status": e.status, "kind": e.kind, "subject": "DUK"} for e in items}
    s.evidence_sources = {e.id: [{"label": f"DUK 10-K number {e.id[3:]}", "url": e.source.url}] for e in items}
    for hid, status, obs, span in spans:
        s.grounding_spans.setdefault(hid, {}).setdefault(status, {})[obs] = span
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def h(base, status="open", sup=(), con=()):
    return Hypothesis(**base, status=status, supporting_ev=list(sup), contradicting_ev=list(con))


def two_supports(a="ev_1", b="ev_2"):
    return [("H1", "strengthened", a, DEBT_Q), ("H1", "strengthened", b, COVER_Q)]


def weighed(*items, spans=None, h2=None, **kw):
    items = items or (ev("ev_1"), ev("ev_2"))
    return build(h(LEV, "strengthened", ["ev_1", "ev_2"]), h2 or h(CONC), *items, spans=spans or two_supports(), **kw)


# ── CONCLUDED ────────────────────────────────────────────────────────────────

def test_one_left_after_an_elimination_is_concluded():
    out = d.decide(build(h(LEV), h(CONC, "eliminated", con=["ev_1"]), ev("ev_1")))
    assert (out.status, out.reason, out.winner.id) == ("CONCLUDED", "single_survivor", "H1")


# ── WEIGHED ──────────────────────────────────────────────────────────────────

def test_two_independent_company_sources_with_a_figure_is_weighed():
    out = d.decide(weighed())
    assert (out.status, out.winner.id) == ("WEIGHED", "H1")


@pytest.mark.parametrize("name,state", [
    ("one source", lambda: weighed(spans=two_supports()[:1])),
    ("same filing twice", lambda: weighed(ev("ev_1", doc=7), ev("ev_2", doc=7))),
    ("wires do not count", lambda: weighed(ev("ev_1", 3), ev("ev_2", 3))),
    ("one company, one wire", lambda: weighed(ev("ev_1", 1), ev("ev_2", 3))),
    ("market vendor", lambda: weighed(ev("ev_1", 4), ev("ev_2", 1))),
    ("no figure", lambda: weighed(spans=[("H1", "strengthened", o, "debt could limit our flexibility") for o in ("ev_1", "ev_2")])),
    ("off subject", lambda: weighed(spans=[("H1", "strengthened", o, "beta=0.308; net_income=5 billion") for o in ("ev_1", "ev_2")])),
    ("nothing current", lambda: weighed(ev("ev_1", status="stale"), ev("ev_2", status="stale")))])
def test_weaker_support_is_not_weighed(name, state):
    out = d.decide(state())
    assert (out.status, out.reason) == ("INSUFFICIENT", "not_enough_support"), name


def test_regulator_and_company_count_and_stale_may_be_one_of_two():
    assert d.decide(weighed(ev("ev_1", 2), ev("ev_2", 1, status="stale"))).status == "WEIGHED"


# ── INSUFFICIENT ─────────────────────────────────────────────────────────────

def test_two_well_supported_explanations_are_not_settled():
    rival = h(CONC, "strengthened", ["ev_3", "ev_4"])
    spans = two_supports() + [("H2", "strengthened", o, "our largest customer is 40% of revenue") for o in ("ev_3", "ev_4")]
    out = d.decide(weighed(ev("ev_1"), ev("ev_2"), ev("ev_3"), ev("ev_4"), spans=spans, h2=rival))
    assert (out.status, out.reason) == ("INSUFFICIENT", "several_well_supported")


@pytest.mark.parametrize("kw", [
    {"conflicts": [{"fact": "total_debt", "winner": None, "evidence": ["ev_1", "ev_2"], "values": [1, 2],
                    "periods": ["2026-09-30"] * 2, "resolved_by": "unresolved", "subject": "DUK"}]},
    {"contradictions": [{"hypothesis": "H1", "evidence": ["ev_1", "ev_9"], "resolved": False}]}])
def test_an_unresolved_contradiction_blocks_weighing(kw):
    out = d.decide(weighed(**kw))
    assert (out.status, out.reason) == ("INSUFFICIENT", "unresolved_contradiction")


def test_a_resolved_conflict_does_not_block():
    kw = {"conflicts": [{"fact": "total_debt", "winner": "ev_1", "evidence": ["ev_1", "ev_2"], "values": [1, 2],
                         "periods": ["2026-09-30"] * 2, "resolved_by": "higher_tier", "subject": "DUK"}]}
    assert d.decide(weighed(**kw)).status == "WEIGHED"


@pytest.mark.parametrize("h1,h2,reason", [
    (None, None, "no_hypotheses"), (h(LEV, "eliminated"), h(CONC, "eliminated"), "no_survivors"),
    (h(LEV), None, "nothing_eliminated"), (h(LEV), h(CONC), "not_enough_support")])
def test_everything_else_abstains(h1, h2, reason):
    out = d.decide(build(h1, h2))
    assert (out.status, out.reason) == ("INSUFFICIENT", reason)


# ── through the loop, in the reader's words ──────────────────────────────────

class Yes:
    descriptor = "stub"

    def generate(self, *a, **k):
        return BrainOutput(text="refutes", stop_reason="end")


def _run(outputs, monkeypatch, passages):
    def route(request, as_of=None):
        passage, url, tier = passages[max("abc".find(request.focus), 0)]   # requests run in parallel
        e = Evidence("", "filing_search", "DUK", passage, [Fact("total_debt", 9.0, "USD", "2026-09-30")] if "fact" in passage else [],
                     Source(url, "SEC EDGAR", "10-K", tier), "2026-11-05")
        return ResolvedEvidence(f"[filing_search | focus: x]\n{passage}",
                                [{"ticker": "DUK", "form": "10-K", "filed": "2026-11-05", "url": url}], items=[e])
    monkeypatch.setattr(er, "_ROUTES", {**er._ROUTES, "filing_search": route})
    return run_react_loop("Is leverage the problem?", brain=ScriptedBrain(outputs=outputs),
                          policy=EvidencePolicy(EntailmentVerifier(Yes())), user_context={"validated_tickers": ["DUK"]})


SETUP = ("Need: d\nHypotheses:\nH1 Leverage is high [needs: total_debt, interest_coverage] [status: open]\n"
         "H2 Customer concentration is the problem [needs: customer_concentration] [status: open]\n")


def ask(f):
    return f"Action: filing_search\nAction Input: subject=DUK; focus={f}; discriminates=H1,H2\n"


def up(hyp, status, obs, span):
    return f'Update:\n{hyp} [{status}] obs={obs} span="{span}"\n'


A, B = (DEBT_Q, EDGAR.format(1), 1), (COVER_Q, EDGAR.format(2), 1)
CUST = ("No customer exceeds 4% of revenue", EDGAR.format(3), 1)


def plain(text):
    assert not re.search(r"\bev_\d|\bH\d\b|\bobs=|['\"]?\[['\"]|_[a-z]+_?|\bconfidence\b", text), text


def test_concluded_names_the_survivor_the_evidence_and_the_source(monkeypatch):
    s = _run([SETUP + ask("customers"), up("H2", "eliminated", "ev_1", CUST[0]) + "Answer: H1 is what is left.\nCites: ev_1\n"],
             monkeypatch, [CUST])
    assert s.outcome["status"] == "CONCLUDED" and s.outcome["winner"] == "H1"
    plain(s.final_answer)
    assert "Leverage is high" in s.final_answer and CUST[0] in s.final_answer and "DUK 10-K filed 2026-11-05" in s.final_answer


def test_weighed_states_the_answer_and_the_strongest_rival_evidence(monkeypatch):
    rival = ("Our largest customer is 11% of revenue", EDGAR.format(4), 1)
    s = _run([SETUP + ask("a") + ask("b") + ask("c"),
              up("H1", "strengthened", "ev_1", A[0]) + up("H2", "strengthened", "ev_3", rival[0]),
              up("H1", "strengthened", "ev_2", B[0]) + "Answer: H1.\nCites: ev_1\n"], monkeypatch, [A, B, rival])
    assert s.outcome["status"] == "WEIGHED" and s.hypotheses[0].supporting_ev == ["ev_1", "ev_2"]
    plain(s.final_answer)
    for part in ("Leverage is high", A[0], "Strongest evidence the other way", rival[0]):
        assert part in s.final_answer


def test_insufficient_says_what_is_known_and_what_is_missing(monkeypatch):
    s = _run([SETUP + ask("a"), up("H1", "strengthened", "ev_1", A[0]) + "Answer: H1.\nCites: ev_1\n"], monkeypatch, [A])
    assert s.outcome["status"] == "INSUFFICIENT" and s.outcome["withheld_answer"] == "H1."
    plain(s.final_answer)
    for part in ("What is known", A[0], "What is missing", "customer concentration"):
        assert part in s.final_answer


def test_a_run_with_no_evidence_abstains_plainly(monkeypatch):
    s = _run([SETUP + "Answer: It is leverage.\nCites:\n"], monkeypatch, [])
    plain(s.final_answer)
    assert s.outcome["status"] == "INSUFFICIENT" and "It is leverage" not in s.final_answer


def test_a_conflict_is_shown_to_the_reader():
    from raphi.orchestrators.answer_text import weighed_text
    s = weighed(conflicts=[{"fact": "total_debt", "winner": "ev_1", "evidence": ["ev_1", "ev_2"], "values": [90e9, 80e9],
                            "periods": ["2026-09-30", "2026-06-30"], "resolved_by": "later_period", "subject": "DUK"}])
    text = weighed_text(s, s.hypotheses[0])
    plain(text)
    assert "Sources disagree on total debt: 90 billion" in text and "the later figure" in text


def test_answers_and_progress_never_show_internal_names(monkeypatch):
    said = []
    s = _run([SETUP + ask("a"), up("H1", "eliminated", "ev_1", "Total debt was") + "Answer: H2 per ev_1 [cites: ev_1].\nCites: ev_1\n"],
             monkeypatch, [A])
    plain(s.final_answer)


@pytest.mark.parametrize("status,label", [("WEIGHED", "Weighed"), ("INSUFFICIENT", "Not settled")])
def test_the_page_knows_the_new_outcomes(status, label):
    page = (Path(__file__).parents[1] / "backend/static/index.html").read_text()
    assert f"'{status}'" in page and label in page
