"""Answer hypotheses and elimination checks.

For a yes/no question the run fixes the hypotheses to the possible answers
(e.g. MATERIAL vs NOT_MATERIAL): the brain may not add its own, mechanisms are
weighed in its reasoning, and a concluded run records the surviving answer as the
verdict. An elimination must actually refute its hypothesis: past price ratios
can never eliminate (they describe what happened, not what will), and when a
verifier is configured every elimination must pass it.
"""
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators.grounding import SemanticVerifier
from raphi.orchestrators.prompt_assembler import build_prompt
from raphi.orchestrators.react_loop import run_react_loop
import raphi.orchestrators.evidence_resolver as er

QUERY = "As of 2019-06-30, does AAPL face a material downside risk over the next 12 months?"
ANSWERS = [
    {"id": "H1", "label": "MATERIAL",
     "claim": "AAPL faces a material downside risk over the next 12 months"},
    {"id": "H2", "label": "NOT_MATERIAL",
     "claim": "AAPL does not face a material downside risk over the next 12 months"},
]


def _ctx(**extra):
    return {"validated_tickers": ["AAPL"], "as_of": "2019-06-30",
            "fixed_hypotheses": ANSWERS, **extra}


def _tools(monkeypatch):
    def fake_call_tool(name, **kw):
        if name == "xbrl_fundamentals":
            return {"ticker": "AAPL", "as_of": "2019-06-30",
                    "summary": "Revenue (fiscal year ended 2018-09-29): 265 USD"}
        if name == "price_history":
            return {"ticker": "AAPL", "as_of": "2019-06-30",
                    "summary": "Drawdown from 52-week high: -13.7%"}
        if name == "edgar_live_summary":
            return {"ticker": "AAPL",
                    "raw_excerpt": "A single-source supplier failure halted production for six weeks."}
        raise AssertionError(f"unexpected tool {name}")
    monkeypatch.setattr(er, "call_tool", fake_call_tool)


ASK_FUNDAMENTALS = ("Need: decide materiality\nThought: size first\n"
                    "Action: financial_fundamentals\n"
                    "Action Input: subject=AAPL; focus=scale; discriminates=H1,H2\n")
ASK_EVENTS = ('Update:\nH1 [strengthened] obs=ev_1 span="Revenue (fiscal year ended 2018-09-29)"\n'
              "Thought: events next\nAction: material_events\n"
              "Action Input: subject=AAPL; focus=supplier; discriminates=H1,H2\n")
ASK_PRICES = ("Need: decide materiality\nThought: prices\nAction: market_state\n"
              "Action Input: subject=AAPL; focus=drawdown; discriminates=H1,H2\n")


# ── fixed answer hypotheses ──────────────────────────────────────────────────

def test_the_run_seeds_the_answer_hypotheses():
    brain = ScriptedBrain(outputs=["Answer: none\nCites:\n"])
    state = run_react_loop(QUERY, brain=brain, user_context=_ctx())
    assert [(h.id, h.claim) for h in state.hypotheses] == [(a["id"], a["claim"]) for a in ANSWERS]
    assert "H1 AAPL faces a material downside risk" in brain.prompts[0]
    assert "do not add hypotheses" in brain.prompts[0].lower()


def test_the_brain_may_not_add_hypotheses_when_they_are_fixed(monkeypatch):
    _tools(monkeypatch)
    extra = ("Hypotheses:\nH3 iPhone concentration is the main driver [status: open]\n"
             + ASK_FUNDAMENTALS)
    brain = ScriptedBrain(outputs=[extra, "Answer: none\nCites:\n"])
    state = run_react_loop(QUERY, brain=brain, user_context=_ctx())
    assert [h.id for h in state.hypotheses] == ["H1", "H2"]
    assert any(r["reason"] == "hypotheses_fixed" and r["target"] == "H3" for r in state.rejections)
    assert brain.was_reprompted_with("hypotheses are fixed")


def test_echoing_the_fixed_hypotheses_is_harmless(monkeypatch):
    _tools(monkeypatch)
    echo = ("Hypotheses:\nH1 AAPL faces a material downside risk over the next 12 months [status: open]\n"
            "H2 AAPL does not face a material downside risk over the next 12 months [status: open]\n"
            + ASK_FUNDAMENTALS)
    state = run_react_loop(QUERY, brain=ScriptedBrain(outputs=[echo, "Answer: none\nCites:\n"]),
                           user_context=_ctx())
    assert not [r for r in state.rejections if r["reason"] == "hypotheses_fixed"]
    assert "ev_1" in state.observations


def test_a_concluded_run_records_the_surviving_answer_as_the_verdict(monkeypatch):
    _tools(monkeypatch)
    conclude = ('Update:\nH2 [eliminated] obs=ev_2 span="single-source supplier failure halted production"\n'
                "Answer: H1 - material.\nCites: ev_1, ev_2\n")
    state = run_react_loop(QUERY, brain=ScriptedBrain(outputs=[ASK_FUNDAMENTALS, ASK_EVENTS, conclude]),
                           user_context=_ctx())
    assert state.outcome["status"] == "CONCLUDED"
    assert state.outcome["verdict"] == "MATERIAL"


def test_an_uncertain_run_has_no_verdict(monkeypatch):
    _tools(monkeypatch)
    state = run_react_loop(QUERY, brain=ScriptedBrain(outputs=["Answer: unsure\nCites:\n"]),
                           user_context=_ctx())
    assert state.outcome["status"] == "UNCERTAIN"
    assert state.outcome["verdict"] is None


def test_without_fixed_hypotheses_the_brain_declares_its_own(monkeypatch):
    _tools(monkeypatch)
    own = ("Need: decide\nHypotheses:\nH1 concentrated [status: open]\nH2 diversified [status: open]\n"
           + "Thought: x\nAction: financial_fundamentals\n"
             "Action Input: subject=AAPL; focus=scale; discriminates=H1,H2\n")
    brain = ScriptedBrain(outputs=[own, "Answer: none\nCites:\n"])
    state = run_react_loop(QUERY, brain=brain,
                           user_context={"validated_tickers": ["AAPL"], "as_of": "2019-06-30"})
    assert [h.claim for h in state.hypotheses] == ["concentrated", "diversified"]
    assert "do not add hypotheses" not in brain.prompts[0].lower()


# ── eliminations must refute ─────────────────────────────────────────────────

def test_past_price_ratios_cannot_eliminate_a_hypothesis(monkeypatch):
    _tools(monkeypatch)
    lie = ('Update:\nH2 [eliminated] obs=ev_1 span="Drawdown from 52-week high: -13.7%"\n'
           "Answer: material.\nCites: ev_1\n")
    brain = ScriptedBrain(outputs=[ASK_PRICES, lie])
    state = run_react_loop(QUERY, brain=brain, user_context=_ctx())
    h2 = next(h for h in state.hypotheses if h.id == "H2")
    assert h2.status == "open"
    assert any(r["reason"] == "past_prices_cannot_eliminate" for r in state.rejections)
    assert brain.was_reprompted_with("past price")


def test_past_price_ratios_may_still_strengthen(monkeypatch):
    _tools(monkeypatch)
    support = ('Update:\nH1 [strengthened] obs=ev_1 span="Drawdown from 52-week high: -13.7%"\n'
               "Answer: unsure.\nCites: ev_1\n")
    state = run_react_loop(QUERY, brain=ScriptedBrain(outputs=[ASK_PRICES, support]),
                           user_context=_ctx())
    assert next(h for h in state.hypotheses if h.id == "H1").status == "strengthened"
    assert not [r for r in state.rejections if r["reason"] == "past_prices_cannot_eliminate"]


def test_live_market_data_without_as_of_is_not_restricted(monkeypatch):
    monkeypatch.setattr(er, "call_tool",
                        lambda name, **kw: {"ticker": "AAPL", "pe_ratio": 95, "summary": "P/E 95"})
    own = ("Need: decide\nHypotheses:\nH1 cheap [status: open]\nH2 expensive [status: open]\n"
           "Thought: x\nAction: market_state\n"
           "Action Input: subject=AAPL; focus=valuation; discriminates=H1,H2\n")
    cut = 'Update:\nH1 [eliminated] obs=ev_1 span="pe_ratio=95"\nAnswer: H2.\nCites: ev_1\n'
    state = run_react_loop("Is AAPL expensive?", brain=ScriptedBrain(outputs=[own, cut]),
                           user_context={"validated_tickers": ["AAPL"]})
    assert next(h for h in state.hypotheses if h.id == "H1").status == "eliminated"


def test_an_elimination_the_verifier_rejects_does_not_stand(monkeypatch):
    _tools(monkeypatch)
    cut = ('Update:\nH2 [eliminated] obs=ev_2 span="single-source supplier failure halted production"\n'
           "Answer: H1.\nCites: ev_1, ev_2\n")
    judge = ScriptedBrain(outputs=["INSUFFICIENT"])
    brain = ScriptedBrain(outputs=[ASK_FUNDAMENTALS, ASK_EVENTS, cut])
    state = run_react_loop(QUERY, brain=brain, verifier=SemanticVerifier(judge),
                           user_context=_ctx())
    assert next(h for h in state.hypotheses if h.id == "H2").status == "open"
    assert any(r["reason"] == "unverified_elimination" and r["target"] == "H2"
               for r in state.rejections)
    assert brain.was_reprompted_with("does not refute")
    assert "AAPL does not face a material downside risk" in judge.prompts[0]


def test_an_elimination_the_verifier_confirms_stands(monkeypatch):
    _tools(monkeypatch)
    cut = ('Update:\nH2 [eliminated] obs=ev_2 span="single-source supplier failure halted production"\n'
           "Answer: H1.\nCites: ev_1, ev_2\n")
    judge = ScriptedBrain(outputs=["ELIMINATE"])
    state = run_react_loop(QUERY, brain=ScriptedBrain(outputs=[ASK_FUNDAMENTALS, ASK_EVENTS, cut]),
                           verifier=SemanticVerifier(judge), user_context=_ctx())
    assert state.outcome["verdict"] == "MATERIAL"
    assert len(judge.prompts) == 1          # only the elimination is judged


# ── Phase B builds the answer hypotheses ─────────────────────────────────────

def test_brain_dataset_builds_the_two_answer_hypotheses():
    from backend.finetune.brain_dataset import answer_hypotheses
    hyps = answer_hypotheses("TSM", "2020-12-31")
    assert [h["label"] for h in hyps] == ["MATERIAL", "NOT_MATERIAL"]
    assert hyps[0]["claim"] == "TSM faces a material downside risk over the next 12 months"
    assert hyps[1]["claim"] == "TSM does not face a material downside risk over the next 12 months"
