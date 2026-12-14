"""Traffic handling for the research routes: who a limit counts against, the per-account
rate limit on /api/agentic/query(+/stream), and the cap on simultaneous research runs."""
import threading

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

import backend.raphi_server as srv

_HEADERS = {"X-API-Key": "test-key"}


def _request(*, client=("198.51.100.7", 4000), headers=(), auth=None) -> Request:
    scope = {
        "type": "http", "method": "GET", "path": "/", "query_string": b"",
        "client": client,
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers],
    }
    if auth is not None:
        scope["raphi_auth"] = auth
    return Request(scope)


@pytest.fixture(autouse=True)
def _fresh_limits():
    srv.limiter.reset()
    yield
    srv.limiter.reset()


@pytest.fixture
def stub_run(monkeypatch):
    """A research run that costs nothing: no model, no evidence."""
    def fake(clean_query, req, request, *, on_event=None):
        return {"final_answer": "stub", "run_id": "r"}
    monkeypatch.setattr(srv, "_run_agentic", fake)


# ── who a limit counts against ───────────────────────────────────────

def test_signed_in_requests_count_against_the_account_not_the_ip():
    auth = {"sub": "analyst@fund.com", "tenant": "local"}
    a = srv._rate_limit_key(_request(client=("10.0.0.1", 1), auth=auth))
    b = srv._rate_limit_key(_request(client=("10.0.0.2", 1), auth=auth))
    assert a == b == "user:local:analyst@fund.com"


def test_anonymous_requests_count_against_the_client_ip():
    assert srv._rate_limit_key(_request(client=("198.51.100.7", 1))) == "ip:198.51.100.7"


def test_fly_client_ip_is_used_only_when_running_on_fly(monkeypatch):
    req = _request(client=("172.16.0.2", 1), headers=[("Fly-Client-IP", "203.0.113.5")])
    monkeypatch.delenv("FLY_APP_NAME", raising=False)
    # Off Fly the header is client-supplied, so it must not choose the bucket.
    assert srv._rate_limit_key(req) == "ip:172.16.0.2"
    monkeypatch.setenv("FLY_APP_NAME", "raphi-research")
    # On Fly the proxy sets it, overwriting anything the client sent.
    assert srv._rate_limit_key(req) == "ip:203.0.113.5"


def test_the_user_id_header_cannot_choose_the_bucket():
    req = _request(headers=[("X-User-Id", "someone-else")])
    assert srv._rate_limit_key(req) == "ip:198.51.100.7"


# ── rate limit on the research routes ────────────────────────────────

@pytest.mark.parametrize("path", ["/api/agentic/query", "/api/agentic/query/stream"])
def test_research_routes_are_rate_limited(stub_run, path):
    client = TestClient(srv.app)
    limit = srv.RESEARCH_RATE_LIMIT_PER_MINUTE
    for _ in range(limit):
        assert client.post(path, json={"query": "Apple revenue?"}, headers=_HEADERS).status_code == 200
    over = client.post(path, json={"query": "Apple revenue?"}, headers=_HEADERS)
    assert over.status_code == 429


# ── cap on simultaneous research runs ────────────────────────────────

def test_query_is_refused_with_503_when_every_run_slot_is_busy(stub_run, monkeypatch):
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(srv, "_research_slots", slots)
    slots.acquire()   # another run holds the only slot
    resp = TestClient(srv.app).post("/api/agentic/query", json={"query": "Apple revenue?"}, headers=_HEADERS)
    assert resp.status_code == 503
    assert resp.headers.get("Retry-After")
    assert "busy" in resp.json()["detail"].lower()


def test_stream_reports_busy_as_an_error_event(stub_run, monkeypatch):
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(srv, "_research_slots", slots)
    slots.acquire()
    resp = TestClient(srv.app).post("/api/agentic/query/stream", json={"query": "Apple revenue?"},
                                    headers=_HEADERS)
    assert resp.status_code == 200
    assert "event: error" in resp.text and "busy" in resp.text.lower()
    assert "event: result" not in resp.text


@pytest.mark.parametrize("path", ["/api/agentic/query", "/api/agentic/query/stream"])
def test_a_finished_run_gives_its_slot_back(stub_run, monkeypatch, path):
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(srv, "_research_slots", slots)
    client = TestClient(srv.app)
    for _ in range(3):   # one slot, three runs in a row: each must release it
        resp = client.post(path, json={"query": "Apple revenue?"}, headers=_HEADERS)
        assert resp.status_code == 200
        assert "busy" not in resp.text.lower()
    assert slots.acquire(blocking=False)


def test_a_failed_run_gives_its_slot_back(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model down")
    monkeypatch.setattr(srv, "_run_agentic", boom)
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(srv, "_research_slots", slots)
    client = TestClient(srv.app, raise_server_exceptions=False)
    client.post("/api/agentic/query", json={"query": "Apple revenue?"}, headers=_HEADERS)
    client.post("/api/agentic/query/stream", json={"query": "Apple revenue?"}, headers=_HEADERS)
    assert slots.acquire(blocking=False)
