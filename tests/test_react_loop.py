from raphi.orchestrators.react_loop import run_react_loop, ITERATION_CAP
from raphi.brain.scripted import ScriptedBrain

# Helper transcripts -------------------------------------------------------
SETUP = ("Need: decide if AAPL supply chain risk is significant\n"
         "Hypotheses:\n"
         "H1 concentrated single-source exposure [status: open]\n"
         "H2 diversified and immaterial [status: open]\n"
         "Thought: fetch material events to separate H1/H2\n"
         "Action: material_events\n"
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
    assert state.final_answer.startswith("Conclusion: concentrated single-source exposure")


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
    assert state.outcome["status"] == "UNCERTAIN"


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
    assert state.outcome["reason"] == "multiple_open" and "UNCERTAIN" not in state.final_answer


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
    assert state.final_answer.startswith("Conclusion: diversified and immaterial")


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


def test_single_survivor_with_grounded_elimination_releases_valid_answer(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "evidence refutes H2"},
    )
    eliminate_h2 = ('Update:\n'
                    'H2 [eliminated] obs=ev_1 span="refutes H2"\n'
                    'Answer: H1 is the remaining explanation.\n'
                    'Cites: ev_1\n')

    state = run_react_loop("q", brain=ScriptedBrain(outputs=[SETUP, eliminate_h2]),
                           user_context=_ctx())

    assert state.final_answer.endswith("is the remaining explanation.") and "H1" not in state.final_answer
    assert state.outcome == {
        "status": "CONCLUDED",
        "reason": "single_survivor",
        "survivors": ["H1"],
        "eliminated": ["H2"],
        "withheld_answer": None,
        "verdict": None,            # no run-supplied answer hypotheses, so no verdict label
        "basis": "eliminated",      # concluded because the rival was ruled out
    }


def test_no_survivors_withholds_brain_answer(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "evidence refutes both hypotheses"},
    )
    eliminate_both = ('Update:\n'
                      'H1 [eliminated] obs=ev_1 span="refutes both"\n'
                      'H2 [eliminated] obs=ev_1 span="refutes both"\n')
    answer = "Answer: Both are eliminated, so buy AAPL.\nCites: ev_1\n"

    state = run_react_loop("q", brain=ScriptedBrain(outputs=[SETUP, eliminate_both, answer]),
                           user_context=_ctx())

    assert state.outcome["status"] == "UNCERTAIN"
    assert state.outcome["reason"] == "no_survivors"
    assert state.outcome["withheld_answer"] == "Both are eliminated, so buy AAPL."
    assert state.outcome["reason"] == "no_survivors" and "UNCERTAIN" not in state.final_answer
    assert "Both are eliminated, so buy AAPL." not in state.final_answer


def test_multiple_open_hypotheses_withhold_confident_answer(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "unrelated observation"},
    )
    answer = "Answer: AAPL definitely has material supplier risk.\nCites: ev_1\n"

    state = run_react_loop("q", brain=ScriptedBrain(outputs=[SETUP, answer]),
                           user_context=_ctx())

    assert state.outcome["status"] == "UNCERTAIN"
    assert state.outcome["reason"] == "multiple_open"
    assert state.outcome["withheld_answer"] == "AAPL definitely has material supplier risk."
    assert state.outcome["reason"] == "multiple_open" and "UNCERTAIN" not in state.final_answer
    assert "AAPL definitely has material supplier risk." not in state.final_answer


def test_iteration_cap_with_multiple_open_hypotheses_is_uncertain(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "x"})
    forever = ("Action: market_state\n"
               "Action Input: subject=AAPL; focus=x; discriminates=H1\n")

    state = run_react_loop("q", brain=ScriptedBrain(outputs=[SETUP] + [forever] * 20),
                           user_context=_ctx())

    assert state.iteration == ITERATION_CAP
    assert state.outcome["status"] == "UNCERTAIN"
    assert state.outcome["reason"] == "iteration_cap"
    assert state.outcome["reason"] == "iteration_cap" and "UNCERTAIN" not in state.final_answer


def test_lone_survivor_at_iteration_cap_is_concluded(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "evidence refutes H2"},
    )
    eliminate_h2 = 'Update:\nH2 [eliminated] obs=ev_1 span="refutes H2"\n'
    forever = ("Action: market_state\n"
               "Action Input: subject=AAPL; focus=x; discriminates=H1\n")

    state = run_react_loop(
        "q", brain=ScriptedBrain(outputs=[SETUP, eliminate_h2] + [forever] * 6),
        user_context=_ctx(),
    )

    assert state.iteration == ITERATION_CAP
    assert state.outcome["status"] == "CONCLUDED"
    assert state.outcome["reason"] == "single_survivor"
    assert state.final_answer.startswith("Conclusion: concentrated single-source exposure")


def test_lone_survivor_without_elimination_withholds_answer():
    only_hypothesis = ("H1 only explanation [status: open]\n"
                       "Answer: H1 is certainly true.\n"
                       "Cites:\n")

    state = run_react_loop("q", brain=ScriptedBrain(outputs=[only_hypothesis]),
                           user_context=_ctx())

    assert state.outcome["status"] == "UNCERTAIN"
    assert state.outcome["reason"] == "no_grounded_elimination"
    assert state.outcome["withheld_answer"] == "H1 is certainly true."
    assert state.outcome["reason"] == "no_grounded_elimination" and "UNCERTAIN" not in state.final_answer
    assert "H1 is certainly true." not in state.final_answer


def test_repeat_elimination_noop_is_refunded_without_duplicate_evidence(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "evidence refutes H2"},
    )
    eliminate_h2 = 'Update:\nH2 [eliminated] obs=ev_1 span="refutes H2"\n'
    repeated_elimination = 'Update:\nH2 [eliminated] obs=missing span="not present"\n'
    answer = "Answer: H1 survives.\nCites: ev_1\n"
    brain = ScriptedBrain(outputs=[SETUP, eliminate_h2, repeated_elimination, answer])

    state = run_react_loop("q", brain=brain, user_context=_ctx())

    h2 = next(h for h in state.hypotheses if h.id == "H2")
    assert h2.contradicting_ev == ["ev_1"]
    assert not state.rejections
    assert state.iteration == len(brain.prompts) - 1


def test_fourth_refund_eligible_noop_consumes_an_iteration(monkeypatch):
    from raphi.orchestrators.react_loop import MAX_NOOP_REFUNDS
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "evidence refutes H2"},
    )
    eliminate_h2 = 'Update:\nH2 [eliminated] obs=ev_1 span="refutes H2"\n'
    repeated_elimination = 'Update:\nH2 [eliminated] obs=missing span="not present"\n'
    answer = "Answer: H1 survives.\nCites: ev_1\n"
    brain = ScriptedBrain(outputs=[
        SETUP,
        eliminate_h2,
        *([repeated_elimination] * (MAX_NOOP_REFUNDS + 1)),
        answer,
    ])

    state = run_react_loop("q", brain=brain, user_context=_ctx())

    assert state.iteration == 4
    assert len(brain.prompts) - state.iteration == MAX_NOOP_REFUNDS
    assert not state.rejections


def test_prompt_restates_eliminated_hypothesis_status(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "evidence refutes H2"},
    )
    eliminate_h2 = 'Update:\nH2 [eliminated] obs=ev_1 span="refutes H2"\n'
    answer = "Answer: H1 survives.\nCites: ev_1\n"
    brain = ScriptedBrain(outputs=[SETUP, eliminate_h2, answer])

    run_react_loop("q", brain=brain, user_context=_ctx())

    assert "H2 diversified and immaterial [status: eliminated]" in brain.prompts[2]


def test_ungrounded_resurrection_is_rejected_and_keeps_survivors(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "the supplier base is diversified"},
    )
    eliminate_h2 = 'Update:\nH2 [eliminated] obs=ev_1 span="diversified"\n'
    fabricated_resurrection = (
        'Update:\nH2 [strengthened] obs=ev_1 span="single-source supplier"\n'
    )
    answer = "Answer: H1 remains the survivor.\nCites: ev_1\n"

    state = run_react_loop(
        "q",
        brain=ScriptedBrain(outputs=[SETUP, eliminate_h2, fabricated_resurrection, answer]),
        user_context=_ctx(),
    )

    h2 = next(h for h in state.hypotheses if h.id == "H2")
    assert h2.status == "eliminated"
    assert h2.contradicting_ev == ["ev_1"] and h2.supporting_ev == []
    assert {r["reason"] for r in state.rejections} == {"ungrounded_resurrection"}
    assert state.outcome["survivors"] == ["H1"]
    assert state.outcome["eliminated"] == ["H2"]


def test_grounded_resurrection_is_accepted(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "the supplier base is diversified"},
    )
    eliminate_h2 = 'Update:\nH2 [eliminated] obs=ev_1 span="diversified"\n'
    grounded_resurrection = (
        'Update:\n'
        'H2 [strengthened] obs=ev_1 span="supplier base is diversified"\n'
        'Answer: H2 is strengthened by the observation.\n'
        'Cites: ev_1\n'
    )

    state = run_react_loop("q", brain=ScriptedBrain(outputs=[
        SETUP, eliminate_h2, grounded_resurrection,
    ]), user_context=_ctx())

    h2 = next(h for h in state.hypotheses if h.id == "H2")
    assert h2.status == "strengthened"
    assert h2.contradicting_ev == ["ev_1"] and h2.supporting_ev == ["ev_1"]
    assert not state.rejections


def test_concluded_answer_referencing_survivor_claim_is_released(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "evidence refutes H2"},
    )
    eliminate_h2 = ('Update:\n'
                    'H2 [eliminated] obs=ev_1 span="refutes H2"\n'
                    'Answer: The CONCENTRATED   single-source exposure remains.\n'
                    'Cites: ev_1\n')

    state = run_react_loop("q", brain=ScriptedBrain(outputs=[SETUP, eliminate_h2]),
                           user_context=_ctx())

    assert state.final_answer == "The CONCENTRATED   single-source exposure remains."
    assert state.outcome["withheld_answer"] is None
    assert "answer_rewritten_to_survivor" not in state.uncertainty_flags


def test_concluded_answer_without_survivor_reference_is_rewritten(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "evidence refutes H2"},
    )
    eliminate_h2 = ('Update:\n'
                    'H2 [eliminated] obs=ev_1 span="refutes H2"\n'
                    'Answer: Diversification is decisive.\n'
                    'Cites: ev_1\n')

    state = run_react_loop("q", brain=ScriptedBrain(outputs=[SETUP, eliminate_h2]),
                           user_context=_ctx())

    assert state.final_answer.startswith("Conclusion: concentrated single-source exposure")
    assert state.outcome["status"] == "CONCLUDED"
    assert state.outcome["reason"] == "single_survivor"
    assert state.outcome["withheld_answer"] == "Diversification is decisive."
    assert "answer_rewritten_to_survivor" in state.uncertainty_flags


def test_noop_restatement_of_need_is_refunded(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(
        er, "call_tool",
        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "evidence refutes H2"},
    )
    eliminate_h2 = 'Update:\nH2 [eliminated] obs=ev_1 span="refutes H2"\n'
    repeated_need_and_elimination = (
        "Need: decide if AAPL supply chain risk is material\n"
        'Update:\nH2 [eliminated] obs=missing span="not present"\n'
    )
    answer = "Answer: H1 remains the survivor.\nCites: ev_1\n"
    brain = ScriptedBrain(outputs=[
        SETUP,
        eliminate_h2,
        repeated_need_and_elimination,
        answer,
    ])

    state = run_react_loop("q", brain=brain, user_context=_ctx())

    assert state.iteration == len(brain.prompts) - 1
    assert not state.rejections


def test_answer_before_hypotheses_is_sent_back(monkeypatch):
    # Small local brains (Qwen 7B) answer on turn one without setting out hypotheses.
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool",
                        lambda name, **kw: {"ticker": "AAPL",
                                            "raw_excerpt": "several components are single-source"})
    premature = "Answer: Probably fine.\nCites:\n"
    good = ('Update:\n'
            'H2 [eliminated] obs=ev_1 span="single-source"\n'
            'Answer: Material but disclosed.\nCites: ev_1\n')
    brain = ScriptedBrain(outputs=[premature, SETUP, good])
    state = run_react_loop("Is AAPL supply chain risky?", brain=brain, user_context=_ctx())
    assert any(r["reason"] == "answer_before_hypotheses" for r in state.rejections)
    assert brain.was_reprompted_with("answered before setting out any hypotheses")
    assert {h.id for h in state.hypotheses} == {"H1", "H2"}
    assert state.final_answer.startswith("Conclusion: concentrated single-source exposure")


def test_early_answer_reprompts_are_bounded(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {"ticker": "AAPL"})
    brain = ScriptedBrain(outputs=["Answer: no idea\nCites:\n"] * 10)
    state = run_react_loop("q", brain=brain, user_context=_ctx())
    early = [r for r in state.rejections if r["reason"] == "answer_before_hypotheses"]
    assert len(early) == 2 and len(state.transcript) == 3     # 2 sent back, 3rd finalizes
    assert not state.hypotheses
