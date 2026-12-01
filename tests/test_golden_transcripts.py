"""Golden transcripts: scripted runs recorded from the code BEFORE the evidence refactor
(commit c45d2f1). The loop must keep producing exactly the same prompts, observations,
decisions and wording for them. Re-record only on a deliberate, reviewed change:
RAPHI_RECORD_GOLDEN=1 pytest tests/test_golden_transcripts.py
"""
import hashlib
import json
import os
from pathlib import Path

import pytest

import raphi.orchestrators.evidence_resolver as er
from backend import edgar_live
from raphi.brain.interface import BrainOutput
from raphi.orchestrators.react_loop import run_react_loop

GOLDEN = Path(__file__).parent / "golden"
FILING = ("ITEM 1A. Risk Factors. Our total debt of $9.1 billion could limit our flexibility. "
          "Coal ash remediation could materially and adversely affect results. "
          "Competition is intense. Customer concentration is low; no customer exceeds 4% of revenue.")
RECORD = {"ticker": "DUK", "form": "10-K", "filed": "2026-02-26", "accession": "0001326160-26-000014",
          "cik": "1326160", "primary_doc": "duk.htm",
          "documents_url": "https://www.sec.gov/Archives/edgar/data/1326160/000132616026000014/"}
DETAIL = {"ticker": "DUK", "name": "Duke Energy", "quote_url": "https://finance.yahoo.com/quote/DUK", "price": 120.5,
          "revenue": 33365000192, "net_income": 5312000000, "beta": 0.308, "source_type": "market"}


def _tools(name, **kw):
    if name == "sec_filings":
        return [dict(RECORD)]
    if name == "stock_detail":
        return dict(DETAIL)
    if name == "edgar_live_summary":
        return {"ticker": kw["ticker"], "period_days": 90, "recent_8k": [{"form": "8-K", "filed": "2026-11-02",
                "accession": "0001-26-9", "documents_url": "https://www.sec.gov/x/"}], "form4": []}
    if name == "portfolio_snapshot":
        return {"error": "no portfolio"}
    if name == "xbrl_fundamentals":
        return {"ticker": kw["ticker"], "as_of": kw["as_of"],
                "summary": "Revenue (fiscal year ended 2018-12-31): 1,000 USD\nNet margin (fiscal year ended 2018-12-31): 22.4%"}
    if name == "price_history":
        return {"ticker": kw["ticker"], "as_of": kw["as_of"], "summary": "12-month return: -4.0%"}
    raise AssertionError(name)


class Script:
    descriptor = "scripted/golden"

    def __init__(self, outputs):
        self.outputs, self.prompts = list(outputs), []

    def generate(self, prompt, stops, *, max_tokens=1024, temperature=0.0):
        self.prompts.append(str(prompt))
        return BrainOutput(text=self.outputs.pop(0) if self.outputs else "Thought: nothing more.\n", stop_reason="end")


class Judge:
    descriptor = "scripted/judge"

    def verify(self, claim, obs, span):
        return "4%" in span


def ask(kind, focus, d="H1,H2", s="DUK"):
    return f"Action: {kind}\nAction Input: subject={s}; focus={focus}; discriminates={d}\n"


SETUP = ("Need: is coal ash the main issue\nHypotheses:\nH1 Coal ash liability is material [status: open]\n"
         "H2 Customer concentration is a risk [status: open]\n")
UP = 'Update:\n{h} [{s}] obs={o} span="{q}"\n'
CONC, COAL = "no customer exceeds 4% of revenue", "Coal ash remediation could materially and adversely affect results."
FIXED = {"as_of": "2019-06-30", "fixed_hypotheses": [{"id": "H1", "claim": "material", "label": "MATERIAL"},
                                                     {"id": "H2", "claim": "not material", "label": "NOT_MATERIAL"}]}

SCENARIOS = {
    "concluded_two_kinds": ("Is coal ash the main risk?", {}, False, [
        SETUP + ask("filing_disclosure", "customer concentration") + ask("financial_fundamentals", "size"),
        UP.format(h="H2", s="eliminated", o="ev_1", q=CONC) + "Answer: H1 stands.\nCites: ev_1\n"]),
    "lone_survivor_without_answer": ("Is coal ash the main risk?", {}, False, [
        SETUP + ask("filing_disclosure", "customer concentration"),
        UP.format(h="H2", s="eliminated", o="ev_1", q=CONC)]),
    "weighed_mixed": ("Does Duke face a material risk?", {}, False, [
        SETUP + ask("filing_disclosure", "coal ash remediation"),
        UP.format(h="H1", s="strengthened", o="ev_1", q=COAL) + ask("financial_fundamentals", "size"),
        UP.format(h="H2", s="strengthened", o="ev_2", q="net_income=5312000000") + "Answer: mixed.\nCites: ev_1, ev_2\n"]),
    "metadata_only_cannot_ground": ("Any events?", {}, False, [
        SETUP + ask("material_events", "impairment"),
        UP.format(h="H2", s="eliminated", o="ev_1", q="Records are filing metadata only"),
        "Answer: H1.\nCites: ev_1\n"]),
    "unavailable_and_gate": ("Portfolio?", {}, False, [
        SETUP + ask("portfolio_context", "weights"), ask("portfolio_context", "weights"),
        ask("model_signal", "x"), ask("filing_disclosure", "zzzz qqqq"), ask("filing_disclosure", "zzzz qqqq"),
        ask("market_state", "price", s="TSLA"), "Answer: unknown.\nCites: \n"]),
    "invented_quote_rejected": ("Is coal ash the main risk?", {}, False, [
        SETUP + ask("filing_disclosure", "customer concentration"),
        UP.format(h="H2", s="eliminated", o="ev_1", q="no customers at all"),
        UP.format(h="H2", s="eliminated", o="ev_9", q="x"), "Answer: H1.\nCites: ev_1\n"]),
    "judge_rejects_then_accepts": ("Is coal ash the main risk?", {}, True, [
        SETUP + ask("filing_disclosure", "customer concentration") + ask("market_state", "price"),
        UP.format(h="H1", s="eliminated", o="ev_1", q="Customer concentration is low"),
        UP.format(h="H2", s="eliminated", o="ev_1", q=CONC) + "Answer: H1 stands.\nCites: ev_1\n"]),
    "fixed_weighed": ("material?", FIXED, True, [
        ask("financial_fundamentals", "margins"),
        UP.format(h="H2", s="strengthened", o="ev_1", q="Net margin (fiscal year ended 2018-12-31): 22.4%")
        + ask("filing_disclosure", "coal ash remediation"),
        "Answer: H2.\nCites: ev_1\n"]),
    "fixed_past_prices": ("material?", FIXED, False, [
        ask("market_state", "returns"), UP.format(h="H1", s="eliminated", o="ev_1", q="12-month return: -4.0%"),
        "Hypotheses:\nH3 other [status: open]\n", ask("web_research", "x"), "Answer: H2.\nCites: ev_1\n"]),
    "iteration_cap": ("Is coal ash the main risk?", {}, False, [SETUP]),
}


def _run(name, monkeypatch):
    query, ctx, judged, outputs = SCENARIOS[name]
    monkeypatch.setattr(er, "call_tool", _tools)
    monkeypatch.setattr(edgar_live, "get_filing_text", lambda *a, **k: FILING)
    monkeypatch.setattr(edgar_live, "get_filing_documents", lambda *a, **k: [])
    brain, said = Script(outputs), []
    state = run_react_loop(query, brain=brain, verifier=Judge() if judged else None,
                           user_context={"validated_tickers": ["DUK"], **ctx}, on_event=lambda e: said.append(e["text"]))
    return {"prompts": [hashlib.sha256(p.encode()).hexdigest()[:16] for p in brain.prompts],
            "observations": state.observations, "evidence_status": state.evidence_status,
            "sources": state.evidence_sources, "packets": state.retrieval_results,
            "hypotheses": [[h.id, h.status, h.supporting_ev, h.contradicting_ev] for h in state.hypotheses],
            "spans": state.grounding_spans, "rejections": state.rejections, "outcome": state.outcome,
            "answer": state.final_answer, "flags": state.uncertainty_flags, "progress": said, "iteration": state.iteration}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_golden(name, monkeypatch):
    got = json.loads(json.dumps(_run(name, monkeypatch)))
    path = GOLDEN / f"{name}.json"
    if os.environ.get("RAPHI_RECORD_GOLDEN") == "1":
        GOLDEN.mkdir(exist_ok=True)
        path.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    want = json.loads(path.read_text())
    assert got == want
