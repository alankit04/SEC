"""Retrieval fails loudly: typed EvidenceUnavailable, no metadata/cover-page
fallback, sentence-boundary truncation, and exhausted-evidence rejection."""
import re

import backend.edgar_live as edgar_live
import raphi.orchestrators.evidence_resolver as er
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators.react_loop import run_react_loop
from raphi.orchestrators.state import EvidenceRequest, WorkflowState

FILING = {"ticker": "AAPL", "form": "10-K", "filed": "2025-10-31",
          "accession": "0000320193-25-000079", "cik": "320193",
          "primary_doc": "aapl-20250927.htm"}

FILING_SETUP = ("Need: decide if AAPL supply chain risk is material\n"
                "Hypotheses:\n"
                "H1 concentrated single-source exposure [status: open]\n"
                "H2 diversified and immaterial [status: open]\n"
                "Thought: fetch filing disclosure to separate H1/H2\n"
                "Action: filing_disclosure\n"
                "Action Input: subject=AAPL; focus=supplier concentration; "
                "discriminates=H1,H2\n")

EVENTS_SETUP = FILING_SETUP.replace(
    "Action: filing_disclosure", "Action: material_events")


def _state():
    return WorkflowState(run_id="r", user_query="q", intent="company_factual",
                         risk_class="low", entities=[], tickers=["AAPL"],
                         validated_tickers=["AAPL", "MSFT"])


def _ctx():
    return {"validated_tickers": ["AAPL", "MSFT"]}


def _filing_req(focus="supplier concentration"):
    return EvidenceRequest(kind="filing_disclosure", subject="AAPL", focus=focus,
                           discriminates=["H1"])


def _events_req(subject="AAPL"):
    return EvidenceRequest(kind="material_events", subject=subject, focus="events",
                           discriminates=["H1"])


def _patch_filings(monkeypatch, text_fn):
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: [dict(FILING)])
    monkeypatch.setattr(edgar_live, "get_filing_text", text_fn)
    monkeypatch.setattr(edgar_live, "get_filing_documents", lambda accession, cik: [])


def _raise_fetch(*args, **kwargs):
    raise RuntimeError("EDGAR returned HTTP 503")


COVER_PAGE = ("UNITED STATES SECURITIES AND EXCHANGE COMMISSION Washington, D.C. 20549 "
              "FORM 10-K ANNUAL REPORT PURSUANT TO SECTION 13 OR 15(d) OF THE "
              "SECURITIES EXCHANGE ACT OF 1934 For the fiscal year ended September 27, 2025 "
              "Commission File Number 001-36743 Apple Inc. California 94-2404110 "
              "One Apple Park Way Cupertino California 95014 ") * 20


# ── typed failure: filing fetch ─────────────────────────────────────────

def test_fetch_failure_is_typed_unavailable_without_metadata(monkeypatch, caplog):
    _patch_filings(monkeypatch, _raise_fetch)
    with caplog.at_level("WARNING", logger="raphi.orchestrators.evidence_resolver"):
        resolved = er.resolve(_filing_req(), _state())

    assert resolved.unavailable is not None
    assert resolved.unavailable.reason == "fetch_failed"
    assert "RuntimeError" in resolved.unavailable.detail
    assert resolved.observation_text.startswith("[EVIDENCE UNAVAILABLE | filing_disclosure | AAPL]")
    assert "reason: fetch_failed." in resolved.observation_text
    assert resolved.observation_text.endswith(
        "No evidence was retrieved by this request; do not draw conclusions from it.")
    assert resolved.packets == []
    for meta in ("10-K", FILING["accession"], FILING["cik"]):
        assert meta not in resolved.observation_text
    assert sum("fetch failed" in r.getMessage() for r in caplog.records) == 1


def test_elimination_citing_failed_fetch_is_rejected(monkeypatch):
    _patch_filings(monkeypatch, _raise_fetch)
    lie = ('Update:\n'
           'H2 [eliminated] obs=ev_1 span="10-K"\n'
           'Answer: H2 is gone.\nCites: ev_1\n')
    brain = ScriptedBrain(outputs=[FILING_SETUP, lie])
    state = run_react_loop("q", brain=brain, user_context=_ctx())

    h2 = next(h for h in state.hypotheses if h.id == "H2")
    assert h2.status == "open"
    assert any(r["reason"] == "cites_unavailable_evidence" and r["target"] == "H2"
               for r in state.rejections)
    assert brain.was_reprompted_with("holds no evidence")
    assert state.observations["ev_1"].startswith("[EVIDENCE UNAVAILABLE")
    assert state.retrieval_results.get("ev_1") is None


def test_unavailable_rejection_happens_even_if_span_is_present(monkeypatch):
    """Quoting words that do appear in the unavailable notice is still rejected."""
    _patch_filings(monkeypatch, _raise_fetch)
    sneaky = ('Update:\n'
              'H2 [eliminated] obs=ev_1 span="EVIDENCE UNAVAILABLE"\n')
    state = run_react_loop("q", brain=ScriptedBrain(outputs=[FILING_SETUP, sneaky]),
                           user_context=_ctx())
    h2 = next(h for h in state.hypotheses if h.id == "H2")
    assert h2.status == "open"
    assert {r["reason"] for r in state.rejections} == {"cites_unavailable_evidence"}


# ── typed failure: other filing cases ───────────────────────────────────

def test_cover_page_without_focus_term_is_no_matching_passage(monkeypatch):
    _patch_filings(monkeypatch, lambda *a, **kw: COVER_PAGE)
    resolved = er.resolve(_filing_req(), _state())
    assert resolved.unavailable.reason == "no_matching_passage"
    assert "Washington, D.C. 20549" not in resolved.observation_text
    assert resolved.packets == []


def test_cover_page_quote_elimination_is_rejected(monkeypatch):
    _patch_filings(monkeypatch, lambda *a, **kw: COVER_PAGE)
    quote = ('Update:\n'
             'H2 [eliminated] obs=ev_1 span="Washington, D.C. 20549"\n')
    state = run_react_loop("q", brain=ScriptedBrain(outputs=[FILING_SETUP, quote]),
                           user_context=_ctx())
    h2 = next(h for h in state.hypotheses if h.id == "H2")
    assert h2.status == "open"
    assert any(r["reason"] == "cites_unavailable_evidence" for r in state.rejections)


def test_no_filings_carries_tool_error_detail(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {"error": "sec index offline"})
    resolved = er.resolve(_filing_req(), _state())
    assert resolved.unavailable.reason == "no_filings"
    assert "sec index offline" in resolved.observation_text

    monkeypatch.setattr(er, "call_tool", lambda name, **kw: [])
    assert er.resolve(_filing_req(), _state()).unavailable.reason == "no_filings"


def test_filing_without_accession_is_not_identifiable(monkeypatch):
    monkeypatch.setattr(er, "call_tool",
                        lambda name, **kw: [{"ticker": "AAPL", "form": "10-K"}])
    resolved = er.resolve(_filing_req(), _state())
    assert resolved.unavailable.reason == "filing_not_identifiable"
    assert resolved.packets == []


def test_empty_filing_text_is_no_filing_text(monkeypatch):
    _patch_filings(monkeypatch, lambda *a, **kw: "")
    assert er.resolve(_filing_req(), _state()).unavailable.reason == "no_filing_text"
    _patch_filings(monkeypatch, lambda *a, **kw: None)
    assert er.resolve(_filing_req(), _state()).unavailable.reason == "no_filing_text"


def test_filing_with_matching_passage_resolves_normally(monkeypatch):
    text = ("Cover page. " * 50
            + "The Company depends on a limited number of suppliers for components. "
            + "Other text follows here. " * 50)
    _patch_filings(monkeypatch, lambda *a, **kw: text)
    resolved = er.resolve(_filing_req(focus="suppliers"), _state())
    assert resolved.unavailable is None
    assert "depends on a limited number of suppliers for components." in resolved.observation_text
    assert resolved.packets and resolved.packets[0]["accession"] == FILING["accession"]


# ── typed failure: non-filing kinds ─────────────────────────────────────

def test_empty_material_events_results_are_empty_result(monkeypatch):
    for empty in ({"ticker": "AAPL"}, [], None,
                  {"ticker": "AAPL", "name": "Apple", "source_type": "sec",
                   "provider": "edgar", "retrieved_at": "2026-01-01"},
                  [{"ticker": "AAPL"}, {"title": ""}]):
        monkeypatch.setattr(er, "call_tool", lambda name, _r=empty, **kw: _r)
        resolved = er.resolve(_events_req(), _state())
        assert resolved.unavailable is not None, empty
        assert resolved.unavailable.reason == "empty_result"
        assert resolved.observation_text.startswith(
            "[EVIDENCE UNAVAILABLE | material_events | AAPL]")
        assert resolved.packets == []


def test_tool_error_is_typed(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {"error": "rate limited"})
    resolved = er.resolve(_events_req(), _state())
    assert resolved.unavailable.reason == "tool_error"
    assert resolved.unavailable.detail == "rate limited"
    assert "rate limited" in resolved.observation_text


def test_unknown_kind_is_typed():
    req = EvidenceRequest(kind="astrology", subject="AAPL", focus="x", discriminates=["H1"])
    resolved = er.resolve(req, _state())
    assert resolved.unavailable.reason == "unknown_kind"
    assert "unavailable" in resolved.observation_text.lower()


def test_substantive_results_are_unchanged(monkeypatch):
    monkeypatch.setattr(er, "call_tool",
                        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "8-K filed: CFO departs"})
    resolved = er.resolve(_events_req(), _state())
    assert resolved.unavailable is None
    assert resolved.observation_text == "[material_events | focus: events] ticker=AAPL; raw_excerpt=8-K filed: CFO departs"
    assert resolved.packets == [{"ticker": "AAPL", "raw_excerpt": "8-K filed: CFO departs"}]


def test_unavailable_detail_trimmed_on_whole_word(monkeypatch):
    long_error = "upstream failure " + " ".join(f"word{i}" for i in range(100))
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {"error": long_error})
    obs = er.resolve(_events_req(), _state()).observation_text
    detail = obs.split("reason: tool_error. ", 1)[1].split(". No evidence was retrieved", 1)[0]
    assert len(detail) <= 200
    assert re.fullmatch(r"upstream failure( word\d+)+", detail)
    last = detail.split()[-1]
    assert last in long_error.split()


# ── exhausted evidence ──────────────────────────────────────────────────

def test_repeat_of_unavailable_request_is_rejected_without_tool_call(monkeypatch):
    calls = []

    def fake_call_tool(name, **kw):
        calls.append((name, kw.get("ticker")))
        return {"ticker": kw.get("ticker")}

    monkeypatch.setattr(er, "call_tool", fake_call_tool)
    again = ("Action: material_events\n"
             "Action Input: subject=AAPL; focus=events; discriminates=H1\n")
    brain = ScriptedBrain(outputs=[EVENTS_SETUP, again, "Answer: stop\nCites:\n"])
    state = run_react_loop("q", brain=brain, user_context=_ctx())

    assert calls == [("edgar_live_summary", "AAPL")]
    assert any(r["reason"] == "evidence_kind_exhausted"
               and r["target"] == "material_events:AAPL" for r in state.rejections)
    assert brain.was_reprompted_with("already returned EVIDENCE UNAVAILABLE")
    assert list(state.observations) == ["ev_1"]


def test_exhausted_does_not_block_other_kind_or_subject(monkeypatch):
    calls = []

    def fake_call_tool(name, **kw):
        calls.append((name, kw.get("ticker")))
        if name == "edgar_live_summary" and kw.get("ticker") == "AAPL":
            return None
        return {"ticker": kw.get("ticker"), "raw_excerpt": f"substantive content from {name}"}

    monkeypatch.setattr(er, "call_tool", fake_call_tool)
    other_subject = ("Action: material_events\n"
                     "Action Input: subject=MSFT; focus=events; discriminates=H1\n")
    other_kind = ("Action: market_state\n"
                  "Action Input: subject=AAPL; focus=events; discriminates=H1\n")
    brain = ScriptedBrain(outputs=[EVENTS_SETUP, other_subject, other_kind,
                                   "Answer: stop\nCites:\n"])
    state = run_react_loop("q", brain=brain, user_context=_ctx())

    assert calls == [("edgar_live_summary", "AAPL"), ("edgar_live_summary", "MSFT"),
                     ("stock_detail", "AAPL")]
    assert not any(r["reason"] == "evidence_kind_exhausted" for r in state.rejections)
    assert state.evidence_status["ev_1"]["status"] == "unavailable"
    assert state.evidence_status["ev_2"]["status"] == "ok"
    assert state.evidence_status["ev_3"]["status"] == "ok"


# ── evidence_status ─────────────────────────────────────────────────────

def test_evidence_status_records_ok_and_unavailable(monkeypatch):
    def fake_call_tool(name, **kw):
        if name == "edgar_live_summary":
            return []
        return {"ticker": "AAPL", "pe_ratio": 30}

    monkeypatch.setattr(er, "call_tool", fake_call_tool)
    market = ("Action: market_state\n"
              "Action Input: subject=AAPL; focus=multiples; discriminates=H1\n")
    state = run_react_loop("q", brain=ScriptedBrain(outputs=[EVENTS_SETUP, market,
                                                             "Answer: stop\nCites:\n"]),
                           user_context=_ctx())

    assert state.evidence_status["ev_1"] == {
        "status": "unavailable", "reason": "empty_result",
        "kind": "material_events", "subject": "AAPL"}
    assert state.evidence_status["ev_2"]["status"] == "ok"
    assert state.to_dict()["evidence_status"] == state.evidence_status


# ── sentence-boundary truncation ────────────────────────────────────────

def test_clip_to_sentences_prefers_last_complete_sentence():
    text = "First sentence here. Second sentence is longer than the limit allows."
    assert er._clip_to_sentences(text, 40) == "First sentence here."
    assert er._clip_to_sentences("Line one\nline two continues on", 20) == "Line one"
    assert er._clip_to_sentences("Is it? Yes it is quite so", 12) == "Is it?"


def test_clip_to_sentences_falls_back_to_whitespace_then_hard_cut():
    assert er._clip_to_sentences("alpha beta gamma delta", 13) == "alpha beta"
    assert er._clip_to_sentences("abcdefghijklmnop", 5) == "abcde"
    assert er._clip_to_sentences("short", 50) == "short"


def test_extracted_passage_keeps_full_sentence(monkeypatch):
    # With the old fixed 500-char window centred on the hit, the passage cut at
    # "...sufficient quanti". The sentence-bounded extractor keeps the full sentence.
    lead = "Filler prose about unrelated matters goes here. " * 10
    # Pad between the hit and "sufficient" so the old window (hit +/- 250) ends
    # exactly at "sufficient quanti".
    head = "The Company relies on suppliers "
    middle = "and there can be no assurance that "
    filler_len = 250 - len("suppliers ") - len(middle) - len("sufficient quanti")
    filler = "vendors " * (filler_len // 8) + "x" * (filler_len % 8 - 1) + " " \
        if filler_len % 8 else "vendors " * (filler_len // 8)
    sentence = head + middle + filler + "sufficient quantities of components."
    trailing = " Additional disclosure text continues for a while." * 10
    text = lead + sentence + trailing
    hit = text.lower().find("suppliers")
    assert text[hit - 250:hit + 250].endswith("sufficient quanti")

    _patch_filings(monkeypatch, lambda *a, **kw: text)
    resolved = er.resolve(_filing_req(focus="suppliers"), _state())
    assert resolved.unavailable is None
    assert sentence in resolved.observation_text
    passages = resolved.observation_text.split("\n", 1)[1]
    for passage in passages.split(" ... "):
        assert passage[-1] in ".?!" or passage.endswith(tuple(text.split()))
        words = passage.split()
        for word in words:
            assert word in text.split(), word


def test_passage_is_capped_without_cutting_words(monkeypatch):
    long_sentence = ("Our suppliers " + "operate many facilities across regions " * 40).strip() + "."
    text = "Intro. " + long_sentence + " Outro."
    _patch_filings(monkeypatch, lambda *a, **kw: text)
    resolved = er.resolve(_filing_req(focus="suppliers"), _state())
    passage = resolved.packets[0]["raw_excerpt"]
    assert len(passage) <= 700
    assert passage.startswith("Our suppliers")
    assert all(w in text.split() for w in passage.split())


def test_summarize_clips_long_payloads_on_word_boundaries():
    long_excerpt = "Material event: " + "the board approved a restructuring plan " * 30
    out = er._summarize("material_events", "events", [{"raw_excerpt": long_excerpt}])
    row = out.split("] ", 1)[1]
    assert len(row) <= 300
    assert all(w in long_excerpt.split() for w in row.split())


# ── focus-scoped exhaustion for no_matching_passage ─────────────────────

SUPPLY_TEXT = ("Item 1A. Risk Factors. "
               "The Company's supply chain depends on manufacturing partners in Asia. "
               "Other unrelated disclosure follows here. ")


def _counting_filing_tools(monkeypatch):
    counts = {"sec_filings": 0, "get_filing_text": 0, "other": []}

    def fake_call_tool(name, **kw):
        if name == "sec_filings":
            counts["sec_filings"] += 1
            return [dict(FILING)]
        counts["other"].append((name, kw.get("ticker")))
        return {"ticker": kw.get("ticker"), "raw_excerpt": f"substantive content from {name}"}

    def fake_get_filing_text(*args, **kwargs):
        counts["get_filing_text"] += 1
        return SUPPLY_TEXT

    monkeypatch.setattr(er, "call_tool", fake_call_tool)
    monkeypatch.setattr(edgar_live, "get_filing_text", fake_get_filing_text)
    monkeypatch.setattr(edgar_live, "get_filing_documents", lambda accession, cik: [])
    return counts


def _filing_action(focus):
    return ("Action: filing_disclosure\n"
            f"Action Input: subject=AAPL; focus={focus}; discriminates=H1\n")


def test_no_matching_passage_exhausts_only_that_focus(monkeypatch):
    counts = _counting_filing_tools(monkeypatch)
    setup = FILING_SETUP.replace("focus=supplier concentration",
                                 "focus=customer concentration")
    snapshots = []

    class RecordingBrain(ScriptedBrain):
        def generate(self, prompt, stops, **kw):
            snapshots.append((counts["sec_filings"], counts["get_filing_text"]))
            return super().generate(prompt, stops, **kw)

    brain = RecordingBrain(outputs=[setup, _filing_action("supply chain"),
                                    _filing_action("Customer  Concentration."),
                                    "Answer: stop\nCites:\n"])
    state = run_react_loop("q", brain=brain, user_context=_ctx())

    # (a) first focus matched nothing in a successfully fetched filing
    assert state.evidence_status["ev_1"]["status"] == "unavailable"
    assert state.evidence_status["ev_1"]["reason"] == "no_matching_passage"
    # (b) a different focus on the same filing resolves normally
    assert state.evidence_status["ev_2"]["status"] == "ok"
    assert "supply chain depends on manufacturing partners" in state.observations["ev_2"]
    # (c) the first focus again (different casing/spacing/punctuation) is rejected
    assert any(r["reason"] == "evidence_kind_exhausted"
               and r["target"] == "filing_disclosure:AAPL" for r in state.rejections)
    assert brain.was_reprompted_with("already returned no matching passage")
    assert list(state.observations) == ["ev_1", "ev_2"]
    # no tool call for the third request: counts before the 4th prompt (after the
    # rejected third request) equal counts before the 3rd prompt (after request 2)
    assert snapshots[3] == snapshots[2] == (2, 2)


def test_no_matching_passage_does_not_block_other_kinds(monkeypatch):
    counts = _counting_filing_tools(monkeypatch)
    setup = FILING_SETUP.replace("focus=supplier concentration",
                                 "focus=customer concentration")
    events = ("Action: material_events\n"
              "Action Input: subject=AAPL; focus=customer concentration; discriminates=H1\n")
    fundamentals = ("Action: financial_fundamentals\n"
                    "Action Input: subject=AAPL; focus=customer concentration; "
                    "discriminates=H1\n")
    state = run_react_loop("q", brain=ScriptedBrain(outputs=[setup, events, fundamentals,
                                                             "Answer: stop\nCites:\n"]),
                           user_context=_ctx())

    assert state.evidence_status["ev_1"]["reason"] == "no_matching_passage"
    assert state.evidence_status["ev_2"]["status"] == "ok"
    assert state.evidence_status["ev_3"]["status"] == "ok"
    assert counts["other"] == [("edgar_live_summary", "AAPL"), ("stock_detail", "AAPL")]
    assert not any(r["reason"] == "evidence_kind_exhausted" for r in state.rejections)


def test_subject_level_reasons_still_exhaust_every_focus(monkeypatch):
    _patch_filings(monkeypatch, _raise_fetch)
    calls = []
    monkeypatch.setattr(er, "call_tool",
                        lambda name, **kw: calls.append(name) or [dict(FILING)])
    state = run_react_loop("q", brain=ScriptedBrain(outputs=[
        FILING_SETUP, _filing_action("supply chain"), "Answer: stop\nCites:\n"]),
        user_context=_ctx())

    assert state.evidence_status["ev_1"]["reason"] == "fetch_failed"
    assert calls == ["sec_filings"]
    assert any(r["reason"] == "evidence_kind_exhausted" for r in state.rejections)
