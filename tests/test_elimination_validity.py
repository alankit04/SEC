"""P3: an elimination needs a real quote, on subject, that an independent check says refutes."""
import json

import pytest

import raphi.orchestrators.evidence_resolver as er
from raphi.brain import factory
from raphi.brain.interface import BrainError, BrainOutput
from raphi.brain.scripted import ScriptedBrain
from raphi.evidence.contract import Evidence, Fact, Source
from raphi.evidence.result import ResolvedEvidence
from raphi.orchestrators import validity as v
from raphi.orchestrators.prompt_assembler import build_prompt
from raphi.orchestrators.react_loop import run_react_loop
from raphi.orchestrators.state import Hypothesis, WorkflowState
from raphi.orchestrators.transcript_parser import parse_step

REGULATORY = "DUK faces material downside from regulatory/rate-case or environmental liabilities (e.g., coal ash, storm costs)"
LEVERAGE = "DUK faces a material downside risk driven by financial leverage / interest-rate sensitivity (high debt load)"
MSFT_LEVERAGE = "MSFT's debt is a concern — leverage is high relative to earnings/cash flow or coverage is weak"
MATURITY = "MSFT's debt is a concern only due to refinancing/maturity timing (near-term maturities vs. rate environment)"
MATURITY_SPAN = ("access to capital markets to continue to be sufficient to fund our operating activities and cash "
                 "commitments for investing and financing activities, such as dividends, share repurchases, debt maturities")


class Says:
    descriptor = "stub/verifier"

    def __init__(self, *words):
        self.words, self.prompts = list(words), []

    def generate(self, prompt, stops, *, max_tokens=1024, temperature=0.0):
        self.prompts.append(prompt)
        word = self.words.pop(0) if len(self.words) > 1 else self.words[0]
        if isinstance(word, Exception):
            raise word
        return BrainOutput(text=word, stop_reason="end", usage={"input_tokens": 5, "output_tokens": 1})


def policy(*words):
    return v.EvidencePolicy(verifier=v.EntailmentVerifier(Says(*(words or ("refutes",)))))


def item(passage, i="ev_1", tier=1, status="ok", url="https://a.com/1", facts=()):
    return Evidence(i, "k", "DUK", passage, list(facts), Source(url, "SEC", "10-K", tier), status=status)


def state(*items):
    s = WorkflowState(run_id="r", user_query="q", intent="", risk_class="", entities=[], tickers=[])
    s.evidence = {e.id: e for e in items}
    return s


def rule(claim, span, *, passage=None, declared=(), pol=None, **kw):
    h = Hypothesis(id="H1", claim=claim, needs=v.required_families(claim, declared))
    return v.rule_on_elimination(state(item(passage or span, **kw)), h, "ev_1", span, pol or policy())


# ── the RESULTS.md eliminations, with a judge that would accept anything ─────

@pytest.mark.parametrize("claim,span", [
    (MSFT_LEVERAGE, "net_income=142630993920"),
    (LEVERAGE, "beta=0.308"),
    ("DUK faces material downside from financial leverage/interest-rate sensitivity given its capital-intensive utility model", "beta=0.308"),
    (REGULATORY, "(b) EU&I segment income includes an after-tax total amount of $ 189 million, net of $ 59 million tax benefit")])
def test_past_off_subject_eliminations_are_rejected(claim, span):
    out = rule(claim, span, passage=f"ticker=X; {span}; price=1")
    assert not out.ok and out.reason == "off_subject_elimination" and out.log is None   # no paid check needed


@pytest.mark.parametrize("declared", [["net_income"], ["volatility"], ["net_income", "volatility", "revenue"]])
def test_a_claim_cannot_be_declared_to_be_about_something_else(declared):
    assert not rule(LEVERAGE, "beta=0.308", declared=declared).ok
    assert not rule(MSFT_LEVERAGE, "net_income=142630993920", declared=declared).ok


def test_the_past_elimination_on_a_records_list_is_still_rejected():
    text = "Records are filing metadata only; filing text was not retrieved."
    assert not rule(REGULATORY, text, status="metadata_only").ok


def test_a_previously_valid_elimination_still_passes():
    out = rule(MATURITY, MATURITY_SPAN)
    assert out.ok and out.log["verdict"] == "refutes"


def test_the_right_figure_for_leverage_passes():
    assert rule(MSFT_LEVERAGE, "Interest coverage (fiscal year ended 2026-06-30): 50.9 times").ok


# ── (a) the quote exists in the evidence, not in its header ──────────────────

def test_a_quote_from_the_header_or_request_is_not_evidence():
    out = rule(LEVERAGE, "focus: total debt", passage="Nothing here.")
    assert out.reason == "ungrounded_elimination"


# ── (b) subjects ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("claim,declared,expected", [
    ("Leverage is high", [], {"total_debt", "interest_expense", "interest_coverage"}),
    ("Leverage is high", ["interest_coverage", "net_income"], {"interest_coverage"}),
    ("The risk is boilerplate", ["revenue", "nonsense"], {"revenue"}),
    ("Customer concentration is a risk", [], {"customer_concentration"}),
    ("AMD revenue is growing faster than NVDA", [], {"revenue_growth", "revenue"}),
    ("The risk is real", [], set())])
def test_required_families(claim, declared, expected):
    assert set(v.required_families(claim, declared)) == expected


def test_needs_are_parsed_and_removed_from_the_claim():
    h = parse_step("Hypotheses:\nH1 Leverage is high [needs: total_debt, interest_coverage] [status: open]\n").hypotheses[0]
    assert (h.claim, h.needs) == ("Leverage is high", ["total_debt", "interest_coverage"])
    assert parse_step("H1 a [status: open]").hypotheses[0].needs == []


# ── (c) entailment ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("word,ok", [("refutes", True), ("Refutes.", True), ("does_not_refute", False), ("does not refute", False),
                                     ("unclear", False), ("", False), ("refutes, mostly", False), ("It refutes it", False),
                                     (BrainError("down"), False)])
def test_only_a_clear_refutes_counts_and_every_decision_is_logged(word, ok):
    out = rule(LEVERAGE, "total debt is 0", pol=policy(word))
    assert out.ok is ok
    assert out.log["claim"] == LEVERAGE and out.log["span"] == "total debt is 0" and out.log["evidence"] == "ev_1"
    assert out.log["verdict"] in ("refutes", "does_not_refute", "unclear") and "ms" in out.log and out.log["model"] == "stub/verifier"


def test_the_judge_sees_the_claim_the_quote_and_where_it_came_from():
    pol = policy()
    rule(LEVERAGE, "total debt is 0", passage="Before. total debt is 0 after.", pol=pol)
    seen = pol.verifier._brain.prompts[0]
    for part in (LEVERAGE, '"total debt is 0"', "Before.", "SEC 10-K", "DUK"):
        assert part in seen


def test_the_same_question_is_not_paid_for_twice():
    pol, s = policy("does_not_refute"), state(item("total debt is 9"))
    h = Hypothesis(id="H1", claim=LEVERAGE, needs=["total_debt"])
    first = v.rule_on_elimination(s, h, "ev_1", "total debt is 9", pol)
    s.verifier_log.append(first.log)
    again = v.rule_on_elimination(s, h, "ev_1", "total debt is 9", pol)
    assert not again.ok and again.log is None and len(pol.verifier._brain.prompts) == 1


def test_the_verifier_is_small_and_follows_the_brain(monkeypatch):
    monkeypatch.setenv("RAPHI_BRAIN", "claude")
    assert factory.get_verifier_brain().descriptor == "anthropic/claude-haiku-5-5"
    monkeypatch.setenv("RAPHI_BRAIN", "scripted")     # nothing paid when the brain is not Claude
    assert factory.get_verifier_brain().descriptor.startswith("scripted")


# ── contradiction (D4) ───────────────────────────────────────────────────────

def _two(tier_support, tier_refute, status="ok"):
    s = state(item("total debt is high", "ev_1", tier_support, status), item("total debt is 0", "ev_2", tier_refute, url="https://b.com"))
    h = Hypothesis(id="H1", claim=LEVERAGE, status="strengthened", supporting_ev=["ev_1"], needs=["total_debt"])
    return v.rule_on_elimination(s, h, "ev_2", "total debt is 0", policy())


@pytest.mark.parametrize("support,refute,ok", [(1, 1, False), (1, 3, False), (2, 1, True), (4, 1, True)])
def test_supported_hypotheses_fall_only_to_a_higher_tier(support, refute, ok):
    out = _two(support, refute)
    assert out.ok is ok
    if not ok:
        assert out.contradiction == {"hypothesis": "H1", "evidence": ["ev_1", "ev_2"], "resolved": False}


def test_stale_support_does_not_block():
    assert _two(1, 1, "stale").ok


def test_unresolved_figures_block_the_hypotheses_they_bear_on():
    s = state(item("total debt is 0", "ev_1"))
    s.conflicts = [{"fact": "total_debt", "winner": None, "evidence": ["ev_1", "ev_2"]}]
    h = lambda needs: Hypothesis(id="H1", claim=LEVERAGE, needs=needs)
    assert v.rule_on_elimination(s, h(["total_debt"]), "ev_1", "total debt is 0", policy()).reason == "unresolved_contradiction"
    s.conflicts[0]["winner"] = "ev_1"
    assert v.rule_on_elimination(s, h(["total_debt"]), "ev_1", "total debt is 0", policy()).ok


@pytest.mark.parametrize("tier,ok", [(1, True), (2, True), (3, False)])
def test_a_ruled_out_hypothesis_reopens_only_on_evidence_as_strong(tier, ok):
    s = state(item("a", "ev_1", 2), item("b", "ev_2", tier, url="https://b.com"))
    h = Hypothesis(id="H1", claim=LEVERAGE, status="eliminated", contradicting_ev=["ev_1"])
    assert v.rule_on_support(s, h, "ev_2").ok is ok


# ── in the loop ──────────────────────────────────────────────────────────────

def _run(outputs, pol, monkeypatch, passages, **ctx):
    feed = iter(passages)
    monkeypatch.setattr(er, "_ROUTES", {**er._ROUTES, "filing_search": lambda r, as_of=None: _resolved(next(feed))})
    brain = ScriptedBrain(outputs=outputs)
    return brain, run_react_loop("Is leverage the problem?", brain=brain, policy=pol,
                                 user_context={"validated_tickers": ["DUK"], **ctx})


def _resolved(passage):
    e = item(passage, "", url=f"https://x.com/{abs(hash(passage))}")
    return ResolvedEvidence(observation_text=f"[filing_search | focus: total debt]\n{passage}", packets=[{}], items=[e])


SETUP = ("Need: d\nHypotheses:\nH1 Leverage is high [needs: total_debt, interest_coverage] [status: open]\n"
         "H2 Customer concentration is the problem [needs: customer_concentration] [status: open]\n")
ASK = "Action: filing_search\nAction Input: subject=DUK; focus=total debt; discriminates=H1,H2\n"
UP = 'Update:\nH1 [eliminated] obs=ev_1 span="{}"\n'


def test_the_loop_rejects_logs_and_then_accepts(monkeypatch):
    brain, s = _run([SETUP + ASK, UP.format("beta=0.3"), UP.format("total debt is zero") + "Answer: H2.\nCites: ev_1\n"],
                    policy("refutes"), monkeypatch, ["beta=0.3; total debt is zero"])
    assert [r["reason"] for r in s.rejections] == ["off_subject_elimination"]
    assert "total_debt" in brain.prompts[2] and len(s.verifier_log) == 1
    assert s.hypotheses[0].status == "eliminated" and s.timings["verifier_calls"] == 1
    json.dumps(s.to_dict())


def test_a_rejected_check_leaves_the_hypothesis_open(monkeypatch):
    _, s = _run([SETUP + ASK, UP.format("total debt is zero"), "Answer: H2.\nCites:\n"], policy("does_not_refute"),
                monkeypatch, ["total debt is zero"])
    assert s.hypotheses[0].status == "open" and [r["reason"] for r in s.rejections] == ["unverified_elimination"]
    assert s.verifier_log[0]["verdict"] == "does_not_refute"


def test_a_hypothesis_that_names_no_subject_must_say_what_would_rule_it_out(monkeypatch):
    brain, s = _run(["Hypotheses:\nH1 It is real [status: open]\n", "Answer: x\nCites:\n"], policy(), monkeypatch, [])
    assert s.rejections[0]["reason"] == "no_fact_families" and "total_debt" in brain.prompts[1]


def test_after_no_match_the_brain_must_ask_for_a_different_kind(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda n, **k: [])
    ask = "Action: filing_search\nAction Input: subject=DUK; focus={}; discriminates=H1\n"
    s = run_react_loop("q", brain=ScriptedBrain(outputs=[SETUP + ask.format("a b"), ask.format("c d"), "Answer: x\nCites:\n"]),
                       policy=policy(), user_context={"validated_tickers": ["DUK"]})
    assert any(r["reason"] == "evidence_kind_exhausted" for r in s.rejections)


def test_the_live_prompt_explains_the_rules_and_others_are_unchanged():
    s = WorkflowState(run_id="r", user_query="q", intent="", risk_class="", entities=[], tickers=[])
    assert "[needs:" not in build_prompt(s)
    s.strict = True
    assert "[needs: <fact families>]" in build_prompt(s) and "interest_coverage" in build_prompt(s)


def test_training_and_exam_runs_ignore_a_policy(monkeypatch):
    _, s = _run(["Answer: x\nCites:\n"], policy(), monkeypatch, [],
                fixed_hypotheses=[{"id": "H1", "claim": "a"}, {"id": "H2", "claim": "b"}])
    assert s.strict is False


def test_every_live_question_runs_under_the_policy(monkeypatch):
    import backend.raphi_server as server
    from raphi.orchestrators import react_loop
    seen = {}
    monkeypatch.setenv("RAPHI_REACT_LOOP", "1")

    def spy(query, *, policy=None, **kw):
        seen["policy"] = policy
    spy.__name__ = "run_react_loop"
    monkeypatch.setattr(react_loop, "run_react_loop", spy)
    server._select_agentic_runner()("q")
    assert isinstance(seen["policy"], v.EvidencePolicy) and isinstance(seen["policy"].verifier, v.EntailmentVerifier)
