"""D3. Independent evidence requests run together, and repeated ones are reused."""
import itertools
import time

import pytest

import raphi.orchestrators.evidence_resolver as er
import raphi.orchestrators.tool_executor as te
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators.prompt_assembler import build_prompt
from raphi.orchestrators.react_loop import run_react_loop
from raphi.orchestrators.transcript_parser import parse_step

_N = itertools.count(1)   # identical results would be merged under one id
SETUP = "Need: d\nHypotheses:\nH1 a [status: open]\nH2 b [status: open]\nThought: t\n"


def _act(kind, subject="DUK", focus="x"):
    return f"Action: {kind}\nAction Input: subject={subject}; focus={focus}; discriminates=H1,H2\n"


THREE = SETUP + _act("financial_fundamentals") + _act("market_state") + _act("material_events")
DONE = "Answer: unsure\nCites:\n"


def _run(outputs, **ctx):
    brain = ScriptedBrain(outputs=outputs)
    return brain, run_react_loop("q", brain=brain, user_context={"validated_tickers": ["DUK"], **ctx})


def test_every_action_in_a_step_is_parsed_in_order():
    step = parse_step(THREE)
    assert [a.kind for a in step.actions] == ["financial_fundamentals", "market_state", "material_events"]
    assert step.action == step.actions[0] and step.kind == "action"


def test_requests_in_one_turn_run_at_the_same_time_and_stay_in_order(monkeypatch):
    def tool(name, **kw):
        time.sleep(0.3 if name == "edgar_live_summary" else 0.2)
        return {"ticker": "DUK", "revenue": 1, "summary": f"{name} {next(_N)}"}
    monkeypatch.setattr(er, "call_tool", tool)
    t = time.monotonic()
    _, s = _run([THREE, DONE])
    assert time.monotonic() - t < 0.6            # 0.7 s if run one after another
    assert [v["kind"] for v in s.evidence_status.values()] == [
        "financial_fundamentals", "market_state", "material_events"]
    turn = s.timings["turns"][0]
    assert len(turn["tools"]) == 3 and turn["tool_wall_ms"] < 600
    assert s.timings["tool_wall_ms"] < s.timings["tool_ms"]


def test_one_refused_request_does_not_stop_the_others(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda n, **k: {"ticker": "DUK", "revenue": 1})
    brain, s = _run([SETUP + _act("financial_fundamentals") + _act("market_state", subject="EVIL"), DONE])
    assert [v["kind"] for v in s.evidence_status.values()] == ["financial_fundamentals"]
    assert any(r["reason"] == "gate_denied" for r in s.rejections)
    assert "One of your requests was not run" in brain.prompts[1]
    assert "previous step was rejected" not in brain.prompts[1]


def test_the_evidence_budget_counts_every_request_in_the_turn(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda n, **k: {"ticker": "DUK", "revenue": next(_N)})
    same = "".join(_act("market_state", focus=f"f{i}") for i in range(3))
    _, s = _run([SETUP + same, "Thought: t\n" + same, DONE])
    assert len(s.evidence_status) == 3           # 3 per kind, whatever the batching
    assert any(r["reason"] == "gate_denied" for r in s.rejections)


def test_at_most_three_requests_run_per_turn(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda n, **k: {"ticker": "DUK", "revenue": next(_N)})
    _, s = _run([THREE + _act("portfolio_context"), DONE])
    assert len(s.evidence_status) == 3


def test_duplicate_requests_in_one_turn_run_once(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda n, **k: {"ticker": "DUK", "revenue": 1})
    _, s = _run([SETUP + _act("market_state") + _act("market_state"), DONE])
    assert len(s.evidence_status) == 1


def test_fixed_answer_runs_still_take_one_request_per_turn(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda n, **k: {"ticker": "DUK", "revenue": 1, "summary": "s"})
    fixed = [{"id": "H1", "claim": "a", "label": "MATERIAL"}, {"id": "H2", "claim": "b", "label": "NOT_MATERIAL"}]
    brain, s = _run([THREE.replace("H1 a [status: open]\nH2 b [status: open]\n", "").replace("Hypotheses:\n", ""),
                     DONE], fixed_hypotheses=fixed)
    assert len(s.evidence_status) == 1
    assert "up to 3" not in brain.prompts[0]


def test_live_prompts_invite_independent_requests():
    _, s = _run([DONE])
    assert "up to 3" in build_prompt(s)


# ── reuse ────────────────────────────────────────────────────────────────────

@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setenv("RAPHI_EVIDENCE_CACHE", "1")
    te.clear_evidence_cache()
    yield
    te.clear_evidence_cache()


def _count(monkeypatch, result):
    calls = []
    def raw(name, **kw):
        calls.append((name, kw))
        return result(name) if callable(result) else result
    monkeypatch.setattr(te, "_call_tool", raw)
    return calls


def test_the_same_request_is_fetched_once(cache, monkeypatch):
    calls = _count(monkeypatch, lambda n: {"ticker": "DUK", "revenue": 1})
    a, b = te.call_tool("stock_detail", ticker="DUK"), te.call_tool("stock_detail", ticker="DUK")
    te.call_tool("stock_detail", ticker="AAPL")
    te.call_tool("stock_detail", ticker="DUK", as_of="2019-06-30")
    assert a == b and len(calls) == 3


def test_a_reused_result_cannot_be_changed_by_another_run(cache, monkeypatch):
    _count(monkeypatch, lambda n: {"rows": [1]})
    te.call_tool("stock_detail", ticker="DUK")["rows"].append(2)
    assert te.call_tool("stock_detail", ticker="DUK") == {"rows": [1]}


@pytest.mark.parametrize("bad", [{"error": "down"}, [], {}, [{"error": "x"}]])
def test_failures_and_empty_results_are_never_reused(cache, monkeypatch, bad):
    calls = _count(monkeypatch, bad)
    assert te.call_tool("sec_filings", ticker="DUK") == bad
    te.call_tool("sec_filings", ticker="DUK")
    assert len(calls) == 2


@pytest.mark.parametrize("private", ["portfolio_snapshot", "ml_signal"])
def test_personal_and_model_results_are_never_shared(cache, monkeypatch, private):
    calls = _count(monkeypatch, {"value": 1})
    te.call_tool(private, ticker="DUK")
    te.call_tool(private, ticker="DUK")
    assert len(calls) == 2


def test_simultaneous_identical_requests_fetch_once(cache, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    def slow(name):
        time.sleep(0.2)
        return {"v": 1}
    calls = _count(monkeypatch, slow)
    with ThreadPoolExecutor(4) as pool:
        out = list(pool.map(lambda _: te.call_tool("stock_detail", ticker="DUK"), range(4)))
    assert out == [{"v": 1}] * 4 and len(calls) == 1
