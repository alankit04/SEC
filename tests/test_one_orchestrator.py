"""D1: the ReAct loop is the only control flow behind Ask, /api/agentic/query and chat."""
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import backend.raphi_server as server
from raphi.orchestrators.state import WorkflowState

HEADERS = {"X-API-Key": "test-key"}


@pytest.fixture
def loop(monkeypatch):
    monkeypatch.delenv("RAPHI_LEGACY_CHAT_AGENTIC", raising=False)
    monkeypatch.delenv("RAPHI_REACT_LOOP", raising=False)
    seen = []

    def fake(query, *, history=None, user_context=None, on_event=None):
        seen.append((query, user_context["validated_tickers"]))
        on_event({"text": "Reading the filing"})
        return WorkflowState(run_id="r", user_query=query, intent="agentic", risk_class="medium", entities=[], tickers=[],
                             final_answer="Leverage is high.", outcome={"status": "WEIGHED"})
    monkeypatch.setattr(server, "_select_agentic_runner", lambda: fake)
    monkeypatch.setattr(server, "log_eval_run", lambda r: r)
    for other in ("_stream_direct_anthropic_chat", "_collect_local_agent_context"):
        monkeypatch.setattr(server, other, lambda *a, **k: pytest.fail("another pipeline ran"))
    monkeypatch.setattr(server._agent, "stream", lambda *a, **k: pytest.fail("the swarm ran"))
    return seen


def chat(**body):
    return TestClient(server.app).post("/api/chat", headers=HEADERS, json=body)


def test_chat_runs_the_loop_and_keeps_its_event_format(loop):
    r = chat(message="Is Duke Energy's debt a risk?")
    assert loop == [("Is Duke Energy's debt a risk?", ["DUK"])]
    assert 'event: step\ndata: {"id": "reasoning", "label": "Reading the filing"}' in r.text
    tokens = "".join(json.loads(line[6:]) for line in r.text.splitlines() if line.startswith('data: "'))
    assert tokens.startswith("Leverage is high.") and r.text.rstrip().endswith("event: done\ndata:")


def test_a_follow_up_is_about_the_company_already_discussed(loop):
    chat(message="Is the debt rising?", history=[{"role": "user", "content": "Tell me about Duke Energy"}])
    assert loop[0][1] == ["DUK"]


def test_chat_never_assumes_a_company(loop):
    r = chat(message="Is the debt rising?")
    assert loop == [] and "event: token" in r.text


def test_chat_failure_is_plain(loop, monkeypatch):
    monkeypatch.setattr(server, "_select_agentic_runner", lambda: lambda *a, **k: 1 / 0)
    r = chat(message="Is Duke Energy's debt a risk?")
    assert "event: error" in r.text and "ZeroDivision" not in r.text


@pytest.mark.parametrize("flag,mounted", [(None, False), ("0", False), ("1", True)])
def test_the_swarm_has_no_user_facing_route_by_default(monkeypatch, flag, mounted):
    monkeypatch.delenv("RAPHI_LEGACY_A2A", raising=False)
    if flag is not None:
        monkeypatch.setenv("RAPHI_LEGACY_A2A", flag)
    app = FastAPI()
    server._mount_retired_routes(app)
    paths = {r.path for r in app.routes}
    assert any("well-known" in p for p in paths) is mounted and ("/" in paths) is mounted
