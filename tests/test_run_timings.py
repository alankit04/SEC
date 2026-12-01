"""A. Every Ask run records where its time and tokens went, turn by turn."""
import time
from types import SimpleNamespace

import pytest

import raphi.orchestrators.evidence_resolver as er
from raphi.brain.interface import BrainOutput
from raphi.orchestrators.react_loop import run_react_loop

ASK = ("Need: d\nHypotheses:\nH1 a [status: open]\nH2 b [status: open]\nThought: t\n"
       "Action: financial_fundamentals\nAction Input: subject=DUK; focus=size; discriminates=H1,H2\n")


class SlowBrain:
    descriptor = "slow/test"

    def __init__(self, outputs, usage):
        self.outputs, self.usage = list(outputs), usage

    def generate(self, prompt, stops, *, max_tokens=1024, temperature=0.0):
        time.sleep(0.05)
        return BrainOutput(text=self.outputs.pop(0), stop_reason="end", usage=self.usage)


def _run(monkeypatch, usage):
    def tool(name, **kw):
        time.sleep(0.08)
        return {"ticker": "DUK", "revenue": 5}
    monkeypatch.setattr(er, "call_tool", tool)
    return run_react_loop("q", brain=SlowBrain([ASK, "Answer: unsure\nCites:\n"], usage),
                          user_context={"validated_tickers": ["DUK"]})


def test_each_turn_records_brain_time_tokens_and_tool_time(monkeypatch):
    usage = {"input_tokens": 700, "output_tokens": 40, "cache_read_tokens": 600, "cache_write_tokens": 100}
    t = _run(monkeypatch, usage).timings
    assert [x["turn"] for x in t["turns"]] == [1, 2]
    first = t["turns"][0]
    assert first["brain_ms"] >= 50
    assert {k: first[k] for k in usage} == usage
    tool = first["tools"][0]
    assert tool["kind"] == "financial_fundamentals" and tool["subject"] == "DUK" and tool["status"] == "ok"
    assert tool["ms"] >= 80
    assert t["turns"][1]["tools"] == []
    assert t["brain_ms"] >= 100 and t["tool_ms"] >= 80
    assert t["total_ms"] >= t["brain_ms"] + t["tool_ms"]
    assert t["input_tokens"] == 1400 and t["output_tokens"] == 80 and t["cache_read_tokens"] == 1200


def test_a_brain_that_reports_no_usage_still_gets_timed(monkeypatch):
    t = _run(monkeypatch, None).timings
    assert t["turns"][0]["input_tokens"] is None and t["input_tokens"] == 0
    assert t["turns"][0]["brain_ms"] >= 50


def test_total_is_recorded_even_when_the_brain_fails(monkeypatch):
    class Broken:
        descriptor = "broken/test"
        def generate(self, *a, **k):
            raise RuntimeError("down")
    seen = []
    import raphi.orchestrators.react_loop as loop
    original = loop.WorkflowState
    monkeypatch.setattr(loop, "WorkflowState", lambda **k: seen.append(original(**k)) or seen[-1])
    with pytest.raises(RuntimeError):
        run_react_loop("q", brain=Broken())
    assert seen[0].timings["total_ms"] >= 0


def test_claude_reports_usage_without_leaking_sdk_types(monkeypatch):
    import anthropic
    from raphi.brain.claude import ClaudeBrain
    usage = SimpleNamespace(input_tokens=10, output_tokens=3, cache_read_input_tokens=7,
                            cache_creation_input_tokens=None)
    msg = SimpleNamespace(content=[SimpleNamespace(text="hi")], stop_reason="end_turn", usage=usage)
    monkeypatch.setattr(anthropic, "Anthropic",
                        lambda **k: SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: msg)))
    out = ClaudeBrain().generate("p", [])
    assert out.usage == {"input_tokens": 10, "output_tokens": 3, "cache_read_tokens": 7,
                         "cache_write_tokens": 0}
    assert type(out.usage) is dict


def test_the_ask_route_writes_the_timings_to_the_run_record(monkeypatch):
    from fastapi.testclient import TestClient
    import raphi_server as server
    from raphi.orchestrators.state import WorkflowState
    monkeypatch.setenv("RAPHI_REACT_LOOP", "1")
    def fake(q, history=None, user_context=None):
        s = WorkflowState(run_id="r-1", user_query=q, intent="agentic", risk_class="medium",
                          entities=[], tickers=[], final_answer="ok")
        s.timings, s.brain_descriptor = {"total_ms": 5, "turns": []}, "x/y"
        s.validated_tickers, s.outcome = ["AAPL"], {"status": "CONCLUDED"}
        return s
    monkeypatch.setattr(server, "_select_agentic_runner", lambda: fake)
    logged = []
    monkeypatch.setattr(server, "log_eval_run", lambda rec: logged.append(rec) or rec)
    r = TestClient(server.app).post("/api/agentic/query", json={"query": "Is Apple's debt a risk?"},
                                    headers={"X-API-Key": "test-key"})
    assert r.status_code == 200 and r.json()["timings"]["total_ms"] == 5
    rec = logged[0]
    assert rec["run_id"] == "r-1" and rec["timings"]["total_ms"] == 5 and rec["latency_ms"] == 5
    assert rec["ticker"] == "AAPL" and rec["brain_descriptor"] == "x/y"
    assert rec["outcome"] == {"status": "CONCLUDED"} and rec["trajectory"] == []


def test_a_logging_failure_never_costs_the_user_their_answer(monkeypatch):
    from fastapi.testclient import TestClient
    import raphi_server as server
    from raphi.orchestrators.state import WorkflowState
    monkeypatch.setenv("RAPHI_REACT_LOOP", "1")
    monkeypatch.setattr(server, "_select_agentic_runner", lambda: lambda q, history=None, user_context=None:
                        WorkflowState(run_id="r", user_query=q, intent="agentic", risk_class="medium",
                                      entities=[], tickers=[], final_answer="fine"))
    monkeypatch.setattr(server, "log_eval_run", lambda rec: 1 / 0)
    r = TestClient(server.app).post("/api/agentic/query", json={"query": "Is Apple's debt a risk?"},
                                    headers={"X-API-Key": "test-key"})
    assert r.status_code == 200 and r.json()["final_answer"].startswith("fine")
