"""material_events / EDGAR summary observations show the filing records they
contain; summaries whose record lists are all empty are EvidenceUnavailable."""
import copy

import raphi.orchestrators.evidence_resolver as er
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators import grounding
from raphi.orchestrators.react_loop import run_react_loop
from raphi.orchestrators.state import EvidenceRequest, WorkflowState


def _rec(form, filed, accession, report_date=""):
    return {"ticker": "AAPL", "cik": "0000320193", "form": form, "filed": filed,
            "report_date": report_date, "accession": accession,
            "primary_doc": "doc.htm",
            "documents_url": "https://www.sec.gov/Archives/edgar/data/320193/",
            "sec_url": "https://www.sec.gov/Archives/edgar/data/320193/doc.htm"}


EIGHT_K_1 = _rec("8-K", "2026-11-09", "0001140361-26-042798", "2026-11-05")
EIGHT_K_2 = _rec("8-K", "2026-10-30", "0000320193-26-000101", "2026-10-30")
TEN_K = _rec("10-K", "2026-10-31", "0000320193-26-000100", "2026-09-26")
INSIDERS = [_rec("4", f"2026-10-{i + 1:02d}", f"0000320193-26-0002{i:02d}")
            for i in range(20)]

SUMMARY = {
    "ticker": "AAPL", "cik": "0000320193", "period_days": 90,
    "filings": [TEN_K],
    "material_events": [EIGHT_K_1, EIGHT_K_2],
    "insider_transactions": INSIDERS,
    "retrieved_at": "2026-11-20T00:00:00Z", "source_type": "sec",
    "provider": "EDGAR live API",
}

SETUP = ("Need: decide if AAPL had a material event\n"
         "Hypotheses:\n"
         "H1 a material 8-K event occurred [status: open]\n"
         "H2 no material event in the window [status: open]\n"
         "Thought: fetch material events to separate H1/H2\n"
         "Action: material_events\n"
         "Action Input: subject=AAPL; focus=events; discriminates=H1,H2\n")


def _state():
    return WorkflowState(run_id="r", user_query="q", intent="company_factual",
                         risk_class="low", entities=[], tickers=["AAPL"],
                         validated_tickers=["AAPL"])


def _req():
    return EvidenceRequest(kind="material_events", subject="AAPL", focus="events",
                           discriminates=["H1"])


def _patch(monkeypatch, payload):
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: copy.deepcopy(payload))


def test_summary_records_are_rendered(monkeypatch):
    _patch(monkeypatch, SUMMARY)
    resolved = er.resolve(_req(), _state())
    text = resolved.observation_text

    assert resolved.unavailable is None
    assert "ticker=AAPL" in text
    assert "material_events: 2 record(s) in the last 90 days: " in text
    assert "8-K filed 2026-11-09" in text
    assert "accession 0001140361-26-042798" in text
    assert "insider_transactions: 20 record(s)" in text
    assert "(+15 more)" in text
    assert "filings: 1 record(s) in the last 90 days: " in text
    assert text.rstrip().endswith(
        "Records are filing metadata only; filing text was not retrieved.")
    assert text.count("Records are filing metadata only") == 1
    assert len(text) > 400
    assert resolved.packets == [SUMMARY]


def test_record_chunks_are_whole(monkeypatch):
    _patch(monkeypatch, SUMMARY)
    text = er.resolve(_req(), _state()).observation_text
    lines = {line.split(":", 1)[0]: line for line in text.split("\n")[1:]}

    events = lines["material_events"].split(": ", 1)[1].split(": ", 1)[1]
    assert events.split("; ") == [
        "8-K filed 2026-11-09 (report date 2026-11-05), accession 0001140361-26-042798",
        "8-K filed 2026-10-30 (report date 2026-10-30), accession 0000320193-26-000101",
    ]

    insiders = lines["insider_transactions"].split(": ", 1)[1].split(": ", 1)[1]
    assert insiders.endswith(" (+15 more)")
    chunks = insiders[:-len(" (+15 more)")].split("; ")
    assert chunks == [f"4 filed 2026-10-{i + 1:02d}, accession 0000320193-26-0002{i:02d}"
                      for i in range(5)]


def test_all_lists_empty_is_empty_result(monkeypatch):
    empty = dict(SUMMARY, filings=[], material_events=[], insider_transactions=[])
    _patch(monkeypatch, empty)
    resolved = er.resolve(_req(), _state())
    assert resolved.unavailable is not None
    assert resolved.unavailable.reason == "empty_result"
    assert resolved.packets == []


def test_zero_material_events_with_filings_is_normal(monkeypatch):
    partial = dict(SUMMARY, material_events=[], insider_transactions=[])
    _patch(monkeypatch, partial)
    resolved = er.resolve(_req(), _state())
    text = resolved.observation_text
    assert resolved.unavailable is None
    assert "material_events: 0 records in the last 90 days" in text
    assert "insider_transactions: 0 records in the last 90 days" in text
    assert ("filings: 1 record(s) in the last 90 days: 10-K filed 2026-10-31 "
            "(report date 2026-09-26), accession 0000320193-26-000100") in text


def test_existing_empty_behaviors_still_hold(monkeypatch):
    for payload, reason in (({"error": "rate limited"}, "tool_error"),
                            (None, "empty_result"), ([], "empty_result"),
                            ({"ticker": "AAPL", "cik": "1", "period_days": 90},
                             "empty_result")):
        _patch(monkeypatch, payload)
        assert er.resolve(_req(), _state()).unavailable.reason == reason, payload


def test_rendered_quote_is_grounded_but_metadata_only_elimination_rejected(monkeypatch):
    _patch(monkeypatch, SUMMARY)
    text = er.resolve(_req(), _state()).observation_text
    assert grounding.span_grounded("8-K filed 2026-11-09", text)

    good = ('Update:\n'
            'H2 [eliminated] obs=ev_1 span="8-K filed 2026-11-09"\n'
            'Answer: An 8-K was filed in the window.\nCites: ev_1\n')
    state = run_react_loop("Did AAPL have a material event?",
                           brain=ScriptedBrain(outputs=[SETUP, good]),
                           user_context={"validated_tickers": ["AAPL"]})
    h2 = next(h for h in state.hypotheses if h.id == "H2")
    assert h2.status == "open" and "ev_1" not in h2.contradicting_ev
    assert {"reason": "cites_metadata_only", "target": "H2"} in state.rejections
