"""B5a: the ReAct loop is the default agentic engine, tickers are resolved from
the free-text query, and the legacy chat-agentic attempt sits behind a
deprecated flag. All tests are offline (scripted brain, patched lookups/tools)."""
import os

os.environ.setdefault("RAPHI_API_KEY", "test-key")

import pytest
from fastapi.testclient import TestClient

import backend.raphi_server as server
import raphi.memory.ticker_registry as ticker_registry
import raphi.orchestrators.evidence_resolver as evidence_resolver
import raphi.orchestrators.react_loop as react_loop
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators.state import WorkflowState

_HEADERS = {"X-API-Key": "test-key"}
_CHAT_HEADERS = {
    "X-API-Key": "test-key",
    "X-User-Id": "unit-test-user",
    "X-Tenant-Id": "unit",
}
_KNOWN = {"NVDA", "AMD"}


def _client():
    return TestClient(server.app, client=("127.0.0.1", 50000))


def _fake_validate(ticker):
    t = str(ticker or "").upper().strip()
    return {"ticker": t, "valid": t in _KNOWN, "errors": []}


@pytest.fixture
def react_default(monkeypatch):
    monkeypatch.delenv("RAPHI_REACT_LOOP", raising=False)
    monkeypatch.setattr(ticker_registry, "validate_ticker", _fake_validate)


# ── Engine selection ───────────────────────────────────────────────────

def test_react_loop_is_default_and_zero_selects_legacy(monkeypatch):
    monkeypatch.delenv("RAPHI_REACT_LOOP", raising=False)
    assert server._react_loop_enabled() is True
    assert server._select_agentic_runner().__name__ == "run_react_loop"

    monkeypatch.setenv("RAPHI_REACT_LOOP", "0")
    assert server._react_loop_enabled() is False
    assert server._select_agentic_runner().__name__ == "run_agentic_query"

    for value in ("false", " OFF ", "no"):
        monkeypatch.setenv("RAPHI_REACT_LOOP", value)
        assert server._react_loop_enabled() is False


# ── Ticker resolution from the query ───────────────────────────────────

def test_free_text_query_tickers_reach_the_runner(react_default, monkeypatch):
    seen = {}

    def fake_runner(query, *, brain=None, verifier=None, history=None, user_context=None):
        seen["user_context"] = user_context
        state = WorkflowState(run_id="r1", user_query=query, intent="agentic",
                              risk_class="medium", entities=[], tickers=[])
        state.validated_tickers = list(user_context["validated_tickers"])
        state.final_answer = "UNCERTAIN (multiple_open): I could not conclude."
        state.outcome = {"status": "UNCERTAIN", "reason": "multiple_open",
                         "survivors": [], "eliminated": [], "withheld_answer": None}
        return state

    monkeypatch.setattr(server, "_select_agentic_runner", lambda: fake_runner)
    resp = _client().post("/api/agentic/query", headers=_HEADERS,
                          json={"query": "Compare NVDA and AMD revenue trends"})
    assert resp.status_code == 200
    assert seen["user_context"] == {"validated_tickers": ["NVDA", "AMD"]}


def test_amd_evidence_request_is_not_gate_denied(react_default, monkeypatch):
    calls = []

    def fake_call_tool(name, **kw):
        calls.append((name, kw.get("ticker")))
        return {"ticker": kw.get("ticker"), "raw_excerpt": "AMD data center revenue grew"}

    monkeypatch.setattr(evidence_resolver, "call_tool", fake_call_tool)
    setup = ("Need: compare NVDA and AMD revenue trends\n"
             "Hypotheses:\n"
             "H1 NVDA revenue is growing faster than AMD [status: open]\n"
             "H2 AMD revenue is growing faster than NVDA [status: open]\n"
             "Thought: fetch AMD filing disclosure to separate H1/H2\n"
             "Action: filing_disclosure\n"
             "Action Input: subject=AMD; focus=revenue trend; discriminates=H1,H2\n")
    brain = ScriptedBrain(outputs=[setup, "Answer: stop\nCites:\n"])
    monkeypatch.setattr(react_loop, "get_brain", lambda: brain)

    resp = _client().post("/api/agentic/query", headers=_HEADERS,
                          json={"query": "Compare NVDA and AMD revenue trends"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["validated_tickers"] == ["NVDA", "AMD"]
    assert not any(r["reason"] == "gate_denied" for r in data["rejections"])
    assert any(ticker == "AMD" for _name, ticker in calls)


def test_no_valid_ticker_never_calls_the_brain(monkeypatch):
    monkeypatch.delenv("RAPHI_REACT_LOOP", raising=False)
    monkeypatch.setattr(ticker_registry, "validate_ticker",
                        lambda t: {"ticker": t, "valid": False, "errors": ["unknown"]})

    def exploding_brain():
        raise AssertionError("brain must not be constructed without a valid ticker")

    monkeypatch.setattr(react_loop, "get_brain", exploding_brain)

    def exploding_runner(*args, **kwargs):
        raise AssertionError("runner must not be called without a valid ticker")

    monkeypatch.setattr(server, "_select_agentic_runner", lambda: exploding_runner)

    resp = _client().post("/api/agentic/query", headers=_HEADERS,
                          json={"query": "Compare XQZT and QQZY revenue trends"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["outcome"]["status"] == "INSUFFICIENT"
    assert data["outcome"]["reason"] == "no_valid_ticker"
    assert data["outcome"]["survivors"] == []
    assert data["outcome"]["eliminated"] == []
    assert data["outcome"]["withheld_answer"] is None
    assert "UNCERTAIN" not in data["final_answer"] and data["final_answer"].endswith(".")
    assert "ticker" in data["final_answer"].lower()
    assert "output_guardrail" in data


def test_uncertain_run_exposes_outcome_and_prefix(react_default, monkeypatch):
    monkeypatch.setattr(evidence_resolver, "call_tool",
                        lambda name, **kw: {"ticker": kw.get("ticker"), "raw_excerpt": "x"})
    setup = ("Need: decide which company grew revenue faster\n"
             "Hypotheses:\n"
             "H1 NVDA grew revenue faster [status: open]\n"
             "H2 AMD grew revenue faster [status: open]\n"
             "Answer: It is definitely NVDA.\nCites:\n")
    brain = ScriptedBrain(outputs=[setup])
    monkeypatch.setattr(react_loop, "get_brain", lambda: brain)

    resp = _client().post("/api/agentic/query", headers=_HEADERS,
                          json={"query": "Compare NVDA and AMD revenue trends"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["outcome"]["status"] == "INSUFFICIENT"
    assert data["outcome"]["reason"] == "not_enough_support"
    assert "UNCERTAIN" not in data["final_answer"] and data["final_answer"].endswith(".")


# ── Legacy chat agentic attempt is behind a deprecated flag ─────────────

class _FakeAgent:
    def __init__(self):
        self.calls = []

    async def stream(self, message, task_id=None):
        self.calls.append((message, task_id))
        yield {"event": "step", "data": '{"id":"agentic","label":"fake agent"}'}
        yield {"event": "token", "data": "### Recommendation\nHOLD NVDA with risk controls."}


class _FakeMemory:
    def remember_interaction(self, **kwargs):
        self.last = kwargs
        return {"ok": True, "stored": 1}

    def retrieve_context(self, q, limit=8):
        return []

    def format_context(self, memories):
        return ""


class _FakeMarket:
    def stock_detail(self, ticker):
        return {"ticker": ticker, "price": 100.0, "pe_ratio": 20}

    def stock_news(self, ticker, limit=3):
        return [{"title": f"{ticker} news", "sentiment": "neutral", "score": 0.0}]


class _FakePortfolio:
    def snapshot(self):
        return {"positions": [], "total_value": 0, "total_pnl": 0, "var_95": 0, "sharpe": 0}


def _patch_chat(monkeypatch):
    fake_agent = _FakeAgent()
    monkeypatch.setattr(server, "_agent", fake_agent)
    monkeypatch.setattr(server, "memory", _FakeMemory())
    monkeypatch.setattr(server, "market", _FakeMarket())
    monkeypatch.setattr(server, "portfolio", _FakePortfolio())
    monkeypatch.setattr(server, "_anthropic_api_key", lambda: "sk-test")
    monkeypatch.setattr(
        server,
        "_collect_local_agent_context",
        lambda **kwargs: {
            "market": {"detail": {"price": 100}, "news": []},
            "sec": {"recent_filings": []},
            "ml_signal": {"available": False},
            "gnn": {"status": {}},
            "portfolio": {},
        },
    )
    monkeypatch.setattr(server, "_format_local_agent_context", lambda ctx: "@sec-researcher")

    async def fake_direct_stream(**kwargs):
        yield server._sse("step", '{"id":"direct_llm","label":"fake direct"}')
        yield server._sse("token", "local chat response")

    monkeypatch.setattr(server, "_stream_direct_anthropic_chat", fake_direct_stream)
    return fake_agent


def _post_chat():
    return _client().post(
        "/api/chat",
        headers=_CHAT_HEADERS,
        json={"message": "Write a memo for NVDA", "ticker": "NVDA",
              "thread_id": "b5a-thread", "agentic": True},
    )


def test_legacy_chat_agentic_off_by_default(monkeypatch):
    monkeypatch.delenv("RAPHI_LEGACY_CHAT_AGENTIC", raising=False)
    assert server._legacy_chat_agentic_enabled() is False
    fake_agent = _patch_chat(monkeypatch)
    # With LEGACY_CHAT_AGENTIC off, chat routes through the ReAct loop;
    # provide a scripted brain so no live Claude call is made.
    import raphi.memory.ticker_registry as _tr
    monkeypatch.setattr(_tr, "validate_ticker",
                        lambda t: {"ticker": t.upper(), "valid": t.upper() == "NVDA", "errors": []})
    monkeypatch.setattr(react_loop, "get_brain",
                        lambda: ScriptedBrain(outputs=["Answer: I cannot determine this.\nCites:\n"]))
    resp = _post_chat()
    assert resp.status_code == 200
    assert "event: error" not in resp.text
    assert fake_agent.calls == []


def test_legacy_chat_agentic_flag_enables_sdk_attempt(monkeypatch):
    monkeypatch.setenv("RAPHI_LEGACY_CHAT_AGENTIC", "1")
    assert server._legacy_chat_agentic_enabled() is True
    fake_agent = _patch_chat(monkeypatch)
    resp = _post_chat()
    assert resp.status_code == 200
    assert fake_agent.calls
    assert fake_agent.calls[0][1] == "web:b5a-thread:NVDA"
