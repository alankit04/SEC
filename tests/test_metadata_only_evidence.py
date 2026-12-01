"""Observations built only from EDGAR record lists are metadata_only: they are
shown to the brain but can never ground a hypothesis status change."""
import copy

import raphi.orchestrators.evidence_resolver as er
from raphi.brain.scripted import ScriptedBrain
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

SUMMARY_SENTENCE = "Revenue grew 12% year over year."
SUMMARY_WITH_TEXT = dict(SUMMARY, summary=SUMMARY_SENTENCE)

FUNDAMENTALS = {
    "ticker": "AAPL", "name": "Apple Inc.", "price": 231.5,
    "market_cap": 3500000000000, "revenue": 391000000000, "pe_ratio": 35.2,
    "source_type": "market",
}

SETUP = ("Need: decide if AAPL had a material event\n"
         "Hypotheses:\n"
         "H1 a material 8-K event occurred [status: open]\n"
         "H2 no material event in the window [status: open]\n"
         "Thought: fetch material events to separate H1/H2\n"
         "Action: material_events\n"
         "Action Input: subject=AAPL; focus=events; discriminates=H1,H2\n")

ELIMINATE_H2 = ('Update:\n'
                'H2 [eliminated] obs=ev_1 span="8-K filed 2026-11-09"\n'
                'Answer: An 8-K was filed in the window.\nCites: ev_1\n')


def _state():
    return WorkflowState(run_id="r", user_query="q", intent="company_factual",
                         risk_class="low", entities=[], tickers=["AAPL"],
                         validated_tickers=["AAPL"])


def _req(kind="material_events"):
    return EvidenceRequest(kind=kind, subject="AAPL", focus="events",
                           discriminates=["H1"])


def _patch(monkeypatch, payload, calls=None):
    def fake(name, **kw):
        if calls is not None:
            calls.append((name, kw.get("ticker")))
        return copy.deepcopy(payload)
    monkeypatch.setattr(er, "call_tool", fake)


def _run(brain):
    return run_react_loop("Did AAPL have a material event?", brain=brain,
                          user_context={"validated_tickers": ["AAPL"]})


def _h(state, hid):
    return next(h for h in state.hypotheses if h.id == hid)


def test_edgar_summary_is_metadata_only(monkeypatch):
    _patch(monkeypatch, SUMMARY)
    resolved = er.resolve(_req(), _state())
    assert resolved.metadata_only is True
    assert resolved.unavailable is None
    assert "8-K filed 2026-11-09" in resolved.observation_text
    assert "Records are filing metadata only; filing text was not retrieved." \
        in resolved.observation_text
    assert resolved.packets == [SUMMARY]


def test_elimination_citing_metadata_only_is_rejected(monkeypatch):
    _patch(monkeypatch, SUMMARY)
    brain = ScriptedBrain(outputs=[SETUP, ELIMINATE_H2])
    state = _run(brain)

    h2 = _h(state, "H2")
    assert h2.status == "open"
    assert "ev_1" not in h2.contradicting_ev
    assert {"reason": "cites_metadata_only", "target": "H2"} in state.rejections
    assert state.evidence_status["ev_1"]["status"] == "metadata_only"
    assert state.evidence_status["ev_1"]["kind"] == "material_events"
    assert state.evidence_status["ev_1"]["subject"] == "AAPL"
    reprompts = [p for p in brain.prompts if "Your previous step was rejected" in p]
    assert reprompts
    rejection = reprompts[0].split("Your previous step was rejected:", 1)[1]
    assert "metadata" in rejection and "filing_disclosure" in rejection


def test_metadata_only_observation_is_still_shown_to_brain(monkeypatch):
    _patch(monkeypatch, SUMMARY)
    brain = ScriptedBrain(outputs=[SETUP, ELIMINATE_H2])
    _run(brain)
    assert "8-K filed 2026-11-09" not in brain.prompts[0]
    assert "ev_1: [material_events" in brain.prompts[1]
    assert "8-K filed 2026-11-09" in brain.prompts[1]
    assert "filing metadata only" in brain.prompts[1]


def test_records_plus_summary_text_is_not_metadata_only(monkeypatch):
    _patch(monkeypatch, SUMMARY_WITH_TEXT)
    resolved = er.resolve(_req(), _state())
    assert resolved.metadata_only is False
    assert SUMMARY_SENTENCE in resolved.observation_text

    good = ('Update:\n'
            f'H2 [eliminated] obs=ev_1 span="{SUMMARY_SENTENCE}"\n'
            'Answer: Revenue grew in the window.\nCites: ev_1\n')
    state = _run(ScriptedBrain(outputs=[SETUP, good]))
    h2 = _h(state, "H2")
    assert h2.status == "eliminated" and "ev_1" in h2.contradicting_ev
    assert not any(r["target"] == "H2" for r in state.rejections)
    assert state.evidence_status["ev_1"]["status"] == "ok"


def test_financial_fundamentals_is_ok(monkeypatch):
    _patch(monkeypatch, FUNDAMENTALS)
    resolved = er.resolve(_req("financial_fundamentals"), _state())
    assert resolved.metadata_only is False
    assert resolved.unavailable is None

    setup = SETUP.replace("Action: material_events", "Action: financial_fundamentals")
    state = _run(ScriptedBrain(outputs=[setup, "Answer: done.\nCites:\n"]))
    assert state.evidence_status["ev_1"]["status"] == "ok"
    assert state.evidence_status["ev_1"]["kind"] == "financial_fundamentals"


def test_metadata_only_does_not_exhaust_kind(monkeypatch):
    calls = []
    _patch(monkeypatch, SUMMARY, calls)
    again = ("Thought: look at material events again\n"
             "Action: material_events\n"
             "Action Input: subject=AAPL; focus=events; discriminates=H1,H2\n")
    state = _run(ScriptedBrain(outputs=[SETUP, again, "Answer: done.\nCites:\n"]))
    assert calls == [("edgar_live_summary", "AAPL"), ("edgar_live_summary", "AAPL")]
    assert not any(r["reason"] == "evidence_kind_exhausted" for r in state.rejections)
    assert state.evidence_status["ev_1"]["status"] == "metadata_only"
    assert list(state.evidence_status) == ["ev_1"]     # the same records again: merged, not a second id


def test_to_dict_exposes_metadata_only_status(monkeypatch):
    _patch(monkeypatch, SUMMARY)
    state = _run(ScriptedBrain(outputs=[SETUP, ELIMINATE_H2]))
    data = state.to_dict()
    assert data["evidence_status"]["ev_1"]["status"] == "metadata_only"
