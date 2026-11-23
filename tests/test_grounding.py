from raphi.orchestrators.state import WorkflowState, Hypothesis, ReasonStep
from raphi.orchestrators.grounding import (
    citation_exists, span_grounded, validate_elimination, validate_answer,
    SemanticVerifier,
)
from raphi.brain.scripted import ScriptedBrain


def _state():
    st = WorkflowState(run_id="r", user_query="q", intent="company_factual",
                       risk_class="low", entities=[], tickers=["AAPL"])
    st.observations = {"ev_3": "Apple discloses that several components are single-source."}
    st.hypotheses = [Hypothesis(id="H1", claim="concentrated"),
                     Hypothesis(id="H2", claim="diversified")]
    return st


def test_citation_exists():
    st = _state()
    assert citation_exists("ev_3", st.observations) is True
    assert citation_exists("ev_9", st.observations) is False


def test_span_grounded_substring_check():
    obs = "Apple discloses that several components are single-source."
    assert span_grounded("single-source", obs) is True
    assert span_grounded("diversified across many suppliers", obs) is False


def test_validate_elimination_rejects_missing_observation():
    st = _state()
    upd = {"hyp_id": "H2", "new_status": "eliminated",
           "observation_id": "ev_9", "span": "anything"}
    ok, reason = validate_elimination(upd, st.observations)
    assert ok is False and "observation" in reason


def test_validate_elimination_rejects_hallucinated_span():
    # THE headline case: the cited observation exists, but the quoted span is NOT in it.
    st = _state()
    upd = {"hyp_id": "H2", "new_status": "eliminated",
           "observation_id": "ev_3", "span": "suppliers are fully diversified"}
    ok, reason = validate_elimination(upd, st.observations)
    assert ok is False and "span" in reason


def test_validate_elimination_accepts_grounded():
    st = _state()
    upd = {"hyp_id": "H2", "new_status": "eliminated",
           "observation_id": "ev_3", "span": "single-source"}
    ok, reason = validate_elimination(upd, st.observations)
    assert ok is True


def validate_answer_for(state, step):
    state.transcript.append(step)
    return validate_answer(state)


def test_validate_answer_requires_status_changing_citations():
    st = _state()
    # H2 eliminated citing ev_3 -> ev_3 is "status-changing"
    st.hypotheses[1].status = "eliminated"
    st.hypotheses[1].contradicting_ev = ["ev_3"]
    good = ReasonStep(kind="answer", raw_text="", answer="x", citations=["ev_3"])
    ok, _ = validate_answer_for(st, good)
    assert ok is True
    bad = ReasonStep(kind="answer", raw_text="", answer="x", citations=["ev_99"])
    ok, reason = validate_answer_for(st, bad)
    assert ok is False


def test_semantic_verifier_uses_brain():
    v = SemanticVerifier(ScriptedBrain(outputs=["ELIMINATE"]))
    assert v.verify("H2 diversified", "single-source components", "single-source") is True
    v2 = SemanticVerifier(ScriptedBrain(outputs=["INSUFFICIENT"]))
    assert v2.verify("H2 diversified", "weather is nice", "nice") is False


from raphi.orchestrators.grounding import locate_span


def test_locate_span_matches_decimal_entity_and_quote_variants():
    obs = "The Company&#8217;s policy applies."
    for span in ("Company’s", "Company's"):
        location = locate_span(span, obs)
        assert location is not None
        assert obs[slice(*location)] == "Company&#8217;s"


def test_locate_span_matches_hex_and_named_entities():
    obs = "It&#x2019;s research &amp; development."
    location = locate_span("It's research & development", obs)
    assert location is not None
    assert obs[slice(*location)] == "It&#x2019;s research &amp; development"


def test_locate_span_matches_across_sentence_and_line_boundaries():
    obs = "First sentence.\nSecond sentence continues."
    location = locate_span("sentence. Second sentence", obs)
    assert location is not None
    assert obs[slice(*location)] == "sentence.\nSecond sentence"


def test_locate_span_matches_unicode_and_entity_nonbreaking_spaces():
    unicode_obs = "Revenue\u00a0increased."
    entity_obs = "Revenue&nbsp;increased."
    for obs in (unicode_obs, entity_obs):
        location = locate_span("Revenue increased", obs)
        assert location is not None
        assert obs[slice(*location)] == obs[:-1]


def test_locate_span_is_case_insensitive_and_rejects_nonmatches():
    obs = "The COMPANY reported results."
    assert locate_span("company REPORTED", obs) is not None
    assert locate_span("company forecast", obs) is None
    assert locate_span(" \t\n", obs) is None


def test_locate_span_offsets_never_split_an_entity():
    obs = "a &#8217;b"
    location = locate_span("’b", obs)
    assert location is not None
    assert location[0] == obs.index("&")
    assert obs[slice(*location)] == "&#8217;b"
