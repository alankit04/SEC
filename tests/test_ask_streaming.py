"""D2. The Ask page shows each step as it happens."""
import json
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import raphi.orchestrators.evidence_resolver as er
import raphi_server as server
from raphi.brain.interface import BrainError
from raphi.brain.scripted import ScriptedBrain
from raphi.orchestrators import react_loop
from raphi.orchestrators.react_loop import RunCancelled, run_react_loop
from tests.test_ask_page_render import _extract_function

NODE = shutil.which("node") or "/opt/homebrew/bin/node"
HEAD = {"X-API-Key": "test-key"}
Q = {"query": "Is Apple's debt a material risk?"}
SETUP = ("Need: d\nHypotheses:\nH1 debt is high [status: open]\nH2 debt is low [status: open]\nThought: t\n"
         "Action: financial_fundamentals\nAction Input: subject=AAPL; focus=net income; discriminates=H1,H2\n"
         "Action: market_state\nAction Input: subject=AAPL; focus=price range; discriminates=H1,H2\n")
END = 'Update:\nH2 [strengthened] obs=ev_1 span="net_income=5"\nAnswer: H2\nCites: ev_1\n'


@pytest.fixture(autouse=True)
def _loop(monkeypatch):
    monkeypatch.setenv("RAPHI_REACT_LOOP", "1")
    monkeypatch.setattr(er, "call_tool", lambda n, **k: {
        "ticker": "AAPL", "net_income": 5, "quote_url": "https://finance.yahoo.com/quote/AAPL"})


def _brain(monkeypatch, outputs):
    monkeypatch.setattr(react_loop, "get_brain", lambda: ScriptedBrain(outputs=outputs))


def _events(body):
    return [(m[1], json.loads(m[2])) for m in re.finditer(r"event: (\w+)\ndata: (.*)\n\n", body)]


def test_steps_arrive_in_order_and_the_result_matches_the_plain_route(monkeypatch):
    _brain(monkeypatch, [SETUP, END])
    r = TestClient(server.app).post("/api/agentic/query/stream", json=Q, headers=HEAD)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _events(r.text)
    assert [e for e, _ in events][0] == "progress" and events[-1][0] == "result"
    said = [d["text"] for e, d in events if e == "progress"]
    joined = "\n".join(said)
    assert "AAPL" in said[0]
    for text in ("debt is high", "net income", "price range", "AAPL on Yahoo Finance", "debt is low"):
        assert text in joined
    assert joined.index("debt is high") < joined.index("price range") < joined.index("AAPL on Yahoo Finance")
    assert not re.search(r"\bH\d\b|\bev_\d|financial_fundamentals|market_state", joined)
    _brain(monkeypatch, [SETUP, END])
    plain = TestClient(server.app).post("/api/agentic/query", json=Q, headers=HEAD).json()
    result = events[-1][1]
    assert result["final_answer"] == plain["final_answer"] and result["outcome"] == plain["outcome"]


def test_progress_is_sent_before_the_run_finishes(monkeypatch):
    release = threading.Event()
    class Slow:
        descriptor = "slow/test"
        def generate(self, *a, **k):
            assert release.wait(5)
            return react_loop_output
    from raphi.brain.interface import BrainOutput
    react_loop_output = BrainOutput(text="Answer: x\nCites:\n", stop_reason="end")
    got = []
    def on_event(e):
        got.append(e["text"])
    t = threading.Thread(target=lambda: run_react_loop("q", brain=Slow(), on_event=on_event,
                                                      user_context={"validated_tickers": ["AAPL"]}))
    t.start()
    deadline = time.monotonic() + 3
    while not got and time.monotonic() < deadline:
        time.sleep(0.01)
    assert got and "AAPL" in got[0] and t.is_alive()
    release.set()
    t.join(5)


def test_small_talk_and_unknown_companies_still_answer(monkeypatch):
    c = TestClient(server.app)
    hello = _events(c.post("/api/agentic/query/stream", json={"query": "hello"}, headers=HEAD).text)
    assert hello[-1][0] == "result" and hello[-1][1]["intent"] == "general"
    monkeypatch.setattr(server, "_resolve_react_tickers", lambda q, x: [])
    unknown = _events(c.post("/api/agentic/query/stream", json={"query": "filing risks?"}, headers=HEAD).text)
    assert unknown[-1][1]["outcome"]["reason"] == "no_valid_ticker"


def test_a_failure_is_reported_without_internal_details(monkeypatch):
    class Broken:
        descriptor = "x"
        def generate(self, *a, **k):
            raise BrainError("secret-key-123 at https://internal")
    monkeypatch.setattr(react_loop, "get_brain", lambda: Broken())
    events = _events(TestClient(server.app).post("/api/agentic/query/stream", json=Q, headers=HEAD).text)
    assert events[-1][0] == "error" and "secret-key-123" not in json.dumps(events)


def test_streaming_requires_sign_in_like_the_plain_route():
    assert TestClient(server.app).post("/api/agentic/query/stream", json=Q).status_code == 401


def test_a_cancelled_run_stops_before_the_next_model_call():
    brain = ScriptedBrain(outputs=[SETUP, END])
    seen = []
    def on_event(e):
        seen.append(e)
        if len(brain.prompts) == 1:
            raise RunCancelled()
    with pytest.raises(RunCancelled):
        run_react_loop("q", brain=brain, on_event=on_event, user_context={"validated_tickers": ["AAPL"]})
    assert len(brain.prompts) == 1


def test_other_requests_are_served_while_an_answer_is_being_prepared(monkeypatch):
    import asyncio
    import httpx
    class Slow:
        descriptor = "slow/test"
        def generate(self, *a, **k):
            from raphi.brain.interface import BrainOutput
            time.sleep(0.8)
            return BrainOutput(text="Answer: x\nCites:\n", stop_reason="end")
    monkeypatch.setattr(react_loop, "get_brain", lambda: Slow())
    async def both():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://t") as c:
            ask = asyncio.create_task(c.post("/api/agentic/query", json=Q, headers=HEAD))
            await asyncio.sleep(0.2)
            t = time.monotonic()
            assert (await c.get("/api/health")).status_code == 200
            waited = time.monotonic() - t
            await ask
            return waited
    assert asyncio.run(both()) < 0.4


# ── the page ─────────────────────────────────────────────────────────────────

SOURCE = (Path(__file__).resolve().parents[1] / "backend/static/index.html").read_text()


def _node(body):
    code = _extract_function(SOURCE, "escapeHtml") + "\n" + _extract_function(SOURCE, "readAgenticStream") + "\n" + body
    p = subprocess.run([NODE, "-e", code], capture_output=True, text=True, timeout=20)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


FAKE = r"""
function resp(chunks){const e=new TextEncoder();let i=0;return {body:{getReader(){return {read:async()=>
  i<chunks.length?{done:false,value:typeof chunks[i]==='string'?e.encode(chunks[i++]):chunks[i++]}:{done:true}}}}};}
"""


def test_the_page_reads_events_split_across_network_chunks():
    out = _node(FAKE + r"""
const steps=[];(async()=>{const r=await readAgenticStream(resp(['event: prog','ress\nda','ta: {"text":"Reading é"}\n\nevent: result\nda','ta: {"final_answer":"x\\ny"}\n','\n']),t=>steps.push(t));
console.log(JSON.stringify({steps,r}));})();""")
    assert out == {"steps": ["Reading é"], "r": {"final_answer": "x\ny"}}


@pytest.mark.parametrize("chunks", ['event: error\\ndata: {"message":"It failed."}\\n\\n', 'event: progress\\ndata: {"text":"a"}\\n\\n'])
def test_an_error_or_a_dropped_connection_is_an_error(chunks):
    out = _node(FAKE + f"""
(async()=>{{try{{await readAgenticStream(resp(['{chunks}']),()=>{{}});console.log('"no"');}}catch(e){{console.log(JSON.stringify(e.message));}}}})();""")
    assert out in ("It failed.", "The connection closed before the answer arrived.")


def test_send_chat_streams_and_escapes_each_step():
    send = _extract_function(SOURCE, "sendChat")
    assert "/api/agentic/query/stream" in send and "readAgenticStream(" in send
    assert "textContent" in send.split("readAgenticStream(")[1][:400]
