"""Update/Hypothesis lines that do not fully match the grammar are never silently
dropped: they surface as structured parse errors and are rejected with a reprompt
that names the valid statuses. Fixture lines are verbatim live-run model output."""
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators.prompt_assembler import build_prompt
from raphi.orchestrators.react_loop import run_react_loop
from raphi.orchestrators.state import WorkflowState
from raphi.orchestrators.transcript_parser import parse_step

LINE_1 = ('H2 [weakened — not yet eliminated] obs=ev_1 span="the Company is experiencing '
          'supply constraints and rising costs driven by industry-wide supply-demand '
          'imbalances for key components, including advanced semiconductors, memory and '
          'storage"')
LINE_2 = ('H1 [confirmed] obs=ev_1 span="the Company is experiencing supply constraints '
          'and rising costs"')
LINE_3 = ('H3 [weakened] obs=ev_7 span="initial capacity constraints may exist until the '
          'suppliers\' yields have matured" — filing describes constraints as active, and '
          'lists no concrete multi-sourcing/diversification offset')

SETUP = ("Need: decide if AAPL supply chain risk is significant\n"
         "Hypotheses:\n"
         "H1 concentrated single-source exposure [status: open]\n"
         "H2 diversified and immaterial [status: open]\n"
         "H3 constraints are transitory [status: open]\n"
         "Thought: fetch material events to separate H1/H2/H3\n"
         "Action: material_events\n"
         "Action Input: subject=AAPL; focus=supplier concentration; discriminates=H1,H2,H3\n")

OBSERVATION = ("the Company is experiencing supply constraints and rising costs; "
               "several components are single-source")


def _ctx():
    return {"validated_tickers": ["AAPL"]}


def _patch_resolver(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool",
                        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": OBSERVATION})


# ── Parser ────────────────────────────────────────────────────────────────

def test_real_lines_become_invalid_status_errors_not_updates():
    for line, hyp_id, status in [
        (LINE_1, "H2", "weakened — not yet eliminated"),
        (LINE_2, "H1", "confirmed"),
        (LINE_3, "H3", "weakened"),
    ]:
        step = parse_step("Update:\n" + line + "\n")
        assert step.updates == []
        assert len(step.parse_errors) == 1
        err = step.parse_errors[0]
        assert err["code"] == "invalid_status"
        assert err["hyp_id"] == hyp_id
        assert err["status"] == status
        assert err["line"] == line[:200]


def test_valid_status_with_trailing_text_or_missing_obs_is_malformed():
    trailing = parse_step('H2 [eliminated] obs=ev_1 span="x" — extra commentary\n')
    assert trailing.updates == []
    assert [e["code"] for e in trailing.parse_errors] == ["malformed_update"]
    assert trailing.parse_errors[0]["hyp_id"] == "H2"
    assert trailing.parse_errors[0]["status"] == "eliminated"

    no_obs = parse_step('H2 [eliminated] span="x"\n')
    assert no_obs.updates == []
    assert [e["code"] for e in no_obs.parse_errors] == ["malformed_update"]
    assert no_obs.parse_errors[0]["hyp_id"] == "H2"


def test_multi_word_hypothesis_status_is_invalid_not_dropped():
    step = parse_step("H4 Something [status: weakened — partly]\n")
    assert step.hypotheses == []
    assert step.parse_errors == [{
        "code": "invalid_status", "hyp_id": "H4", "status": "weakened — partly",
        "line": "H4 Something [status: weakened — partly]",
    }]


def test_well_formed_lines_parse_as_before():
    step = parse_step("Hypotheses:\n"
                      "H1 concentrated single-source exposure [status: open]\n"
                      "Update:\n"
                      'H2 [eliminated] obs=ev_1 span="single-source"\n'
                      'H3 [strengthened] obs=ev_2 span="a b c"\n')
    assert step.parse_errors == []
    assert [(h.id, h.claim, h.status) for h in step.hypotheses] == [
        ("H1", "concentrated single-source exposure", "open")]
    assert step.updates == [
        {"hyp_id": "H2", "new_status": "eliminated", "observation_id": "ev_1",
         "span": "single-source"},
        {"hyp_id": "H3", "new_status": "strengthened", "observation_id": "ev_2",
         "span": "a b c"},
    ]


# ── Loop ──────────────────────────────────────────────────────────────────

def test_loop_rejects_invalid_status_and_reprompts_with_valid_statuses(monkeypatch):
    _patch_resolver(monkeypatch)
    brain = ScriptedBrain(outputs=[SETUP, "Update:\n" + LINE_1 + "\n"])
    state = run_react_loop("Is AAPL supply chain risky?", brain=brain, user_context=_ctx())
    assert any(r["reason"] == "invalid_status" and r["target"] == "H2"
               and r["status"] == "weakened — not yet eliminated"
               for r in state.rejections)
    assert next(h for h in state.hypotheses if h.id == "H2").status == "open"
    # prompts[2] is the prompt sent right after the rejected step.
    assert "Valid statuses: open | eliminated | strengthened" in brain.prompts[2]
    assert "hypothesis H2 used status 'weakened — not yet eliminated'" in brain.prompts[2]


def test_loop_reports_every_parse_error_in_one_reprompt(monkeypatch):
    _patch_resolver(monkeypatch)
    brain = ScriptedBrain(outputs=[SETUP, "Update:\n" + LINE_2 + "\n" + LINE_3 + "\n"])
    state = run_react_loop("Is AAPL supply chain risky?", brain=brain, user_context=_ctx())
    parse_rejections = [r for r in state.rejections if r["reason"] == "invalid_status"]
    assert [(r["target"], r["status"]) for r in parse_rejections] == [
        ("H1", "confirmed"), ("H3", "weakened")]
    assert "hypothesis H1 used status 'confirmed'" in brain.prompts[2]
    assert "hypothesis H3 used status 'weakened'" in brain.prompts[2]


def test_step_with_valid_and_invalid_lines_applies_nothing(monkeypatch):
    _patch_resolver(monkeypatch)
    mixed = ("Update:\n"
             'H2 [eliminated] obs=ev_1 span="several components are single-source"\n'
             + LINE_2 + "\n")
    brain = ScriptedBrain(outputs=[SETUP, mixed])
    state = run_react_loop("Is AAPL supply chain risky?", brain=brain, user_context=_ctx())
    assert {h.id: h.status for h in state.hypotheses} == {
        "H1": "open", "H2": "open", "H3": "open"}
    assert all(not h.contradicting_ev and not h.supporting_ev for h in state.hypotheses)
    assert any(r["reason"] == "invalid_status" and r["target"] == "H1"
               for r in state.rejections)


def test_parse_guidance_survives_a_later_rejection_in_the_same_step(monkeypatch):
    _patch_resolver(monkeypatch)
    mixed = ("Update:\n"
             + LINE_2 + "\n"
             'H2 [eliminated] obs=ev_1 span="suppliers are fully diversified"\n')
    brain = ScriptedBrain(outputs=[SETUP, mixed])
    state = run_react_loop("Is AAPL supply chain risky?", brain=brain, user_context=_ctx())
    reasons = [(r["reason"], r["target"]) for r in state.rejections]
    assert ("invalid_status", "H1") in reasons
    assert ("ungrounded_elimination", "H2") in reasons
    assert "Valid statuses: open | eliminated | strengthened" in brain.prompts[2]
    assert "quoted span not found in Observation" in brain.prompts[2]


# ── Prompt ────────────────────────────────────────────────────────────────

def test_prompt_states_the_allowed_statuses():
    state = WorkflowState(run_id="r", user_query="q", intent="agentic",
                          risk_class="medium", entities=[], tickers=[])
    assert ("Status must be exactly one of: open, eliminated, strengthened."
            in build_prompt(state))
