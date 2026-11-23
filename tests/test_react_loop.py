from raphi.orchestrators.react_loop import run_react_loop, ITERATION_CAP
from raphi.brain.scripted import ScriptedBrain

# Helper transcripts -------------------------------------------------------
SETUP = ("Need: decide if AAPL supply chain risk is material\n"
         "Hypotheses:\n"
         "H1 concentrated single-source exposure [status: open]\n"
         "H2 diversified and immaterial [status: open]\n"
         "Thought: fetch filing disclosure to separate H1/H2\n"
         "Action: filing_disclosure\n"
         "Action Input: subject=AAPL; focus=supplier concentration; discriminates=H1,H2\n")


def _ctx():
    return {"validated_tickers": ["AAPL"]}


def test_hallucinated_elimination_is_rejected(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool",
                        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "buyback program expanded"})
    # The observation will be about buybacks; the brain LIES that it eliminates H2.
    lie = ('Update:\n'
           'H2 [eliminated] obs=ev_1 span="suppliers are single-source"\n'   # NOT in observation
           'Answer: H2 is gone.\nCites: ev_1\n')
    brain = ScriptedBrain(outputs=[SETUP, lie])
    state = run_react_loop("Is AAPL supply chain risky?", brain=brain,
                           user_context=_ctx())
    h2 = next(h for h in state.hypotheses if h.id == "H2")
    assert h2.status == "open"                                   # NOT eliminated
    assert any(r["reason"] == "ungrounded_elimination" and r["target"] == "H2"
               for r in state.rejections)
    assert brain.was_reprompted_with("quoted span not found in Observation")


def test_grounded_elimination_is_accepted(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool",
                        lambda name, **kw: {"ticker": "AAPL",
                                            "raw_excerpt": "several components are single-source"})
    good = ('Update:\n'
            'H2 [eliminated] obs=ev_1 span="single-source"\n'
            'Answer: Material but disclosed.\nCites: ev_1\n')
    brain = ScriptedBrain(outputs=[SETUP, good])
    state = run_react_loop("Is AAPL supply chain risky?", brain=brain, user_context=_ctx())
    h2 = next(h for h in state.hypotheses if h.id == "H2")
    assert h2.status == "eliminated" and "ev_1" in h2.contradicting_ev
    assert state.final_answer.startswith("Material but disclosed")


def test_irrelevant_fetch_blocked_by_gate(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {"ticker": "AAPL"})
    no_discr = (SETUP.replace("discriminates=H1,H2", "discriminates="))
    brain = ScriptedBrain(outputs=[no_discr, "Answer: stop\nCites:\n"])
    state = run_react_loop("q", brain=brain, user_context=_ctx())
    assert any(r["reason"] == "gate_denied" for r in state.rejections)


def test_non_termination_hits_cap(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "x"})
    # A brain that always fetches, never answers.
    forever = ("Action: market_state\n"
               "Action Input: subject=AAPL; focus=x; discriminates=H1\n")
    brain = ScriptedBrain(outputs=[SETUP] + [forever] * 20)
    state = run_react_loop("q", brain=brain, user_context=_ctx())
    assert state.iteration >= ITERATION_CAP
    assert "could not conclude" in state.final_answer.lower()


def test_restatement_with_paraphrased_claim_is_ignored(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool",
                        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "x"})
    restatement = ("H1 supplier reliance is concentrated [status: open]\n"
                   "Answer: The original H1 remains under consideration.\n"
                   "Cites: ev_1\n")
    brain = ScriptedBrain(outputs=[SETUP, restatement])

    state = run_react_loop("Is AAPL supply chain risky?", brain=brain,
                           user_context=_ctx())

    h1 = next(h for h in state.hypotheses if h.id == "H1")
    assert h1.claim == "concentrated single-source exposure"
    assert not state.rejections
    assert state.final_answer.startswith("The original H1 remains under consideration.")


def test_restatement_with_different_status_is_ignored(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "supplier diversification is absent"},
    )
    eliminate = ('Update:\n'
                 'H1 [eliminated] obs=ev_1 span="absent"\n')
    restatement = ("H1 concentrated single-source exposure [status: open]\n"
                   "Answer: H1 was eliminated on the evidence.\n"
                   "Cites: ev_1\n")
    brain = ScriptedBrain(outputs=[SETUP, eliminate, restatement])

    state = run_react_loop("Is AAPL supply chain risky?", brain=brain,
                           user_context=_ctx())

    h1 = next(h for h in state.hypotheses if h.id == "H1")
    assert h1.status == "eliminated"
    assert not state.rejections
    assert state.final_answer.startswith("H1 was eliminated on the evidence.")


def test_duplicate_new_hypothesis_id_is_rejected(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {"ticker": "AAPL"})
    duplicate = ("H1 first explanation [status: open]\n"
                 "H1 second explanation [status: open]\n")
    state = run_react_loop("q", brain=ScriptedBrain(outputs=[duplicate]),
                           user_context=_ctx())

    assert any(r["reason"] == "duplicate_hypothesis" and r["target"] == "H1"
               for r in state.rejections)


def test_new_hypothesis_with_non_open_status_is_rejected(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {"ticker": "AAPL"})
    closed = "H1 already ruled out [status: eliminated]\n"
    state = run_react_loop("q", brain=ScriptedBrain(outputs=[closed]),
                           user_context=_ctx())

    assert any(r["reason"] == "new_hypothesis_not_open" and r["target"] == "H1"
               for r in state.rejections)
