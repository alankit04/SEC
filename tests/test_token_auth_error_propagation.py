import logging
import os
import sys
from pathlib import Path

import jwt
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient


sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

os.environ["RAPHI_API_KEY"] = "test-key"

from security import TokenAuth, issue_browser_session_token


LOOPBACK_CLIENT = ("127.0.0.1", 50000)
_AUTH_ENV = (
    "RAPHI_SESSION_SECRET",
    "RAPHI_JWT_SECRET",
    "RAPHI_JWT_ALGORITHM",
    "RAPHI_JWT_AUDIENCE",
    "RAPHI_JWT_ISSUER",
    "RAPHI_REQUIRE_JWT",
    "RAPHI_ALLOW_LOCAL_API_BYPASS",
    "RAPHI_ALLOW_NO_API_KEY",
)


@pytest.fixture(autouse=True)
def _clean_auth_env(monkeypatch):
    for name in _AUTH_ENV:
        monkeypatch.delenv(name, raising=False)


def _build_client() -> TestClient:
    app = FastAPI()

    @app.get("/ok")
    def ok():
        return {"ok": True}

    @app.get("/boom")
    def boom():
        raise RuntimeError("boom")

    @app.get("/teapot")
    def teapot():
        raise HTTPException(status_code=418)

    app.add_middleware(TokenAuth, api_key="test-key", internal_token="internal")
    return TestClient(app, raise_server_exceptions=False)


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _tamper(token: str) -> str:
    parts = token.split(".")
    sig = parts[-1]
    parts[-1] = ("A" if sig[0] != "A" else "B") + sig[1:]
    return ".".join(parts)


def test_valid_session_token_propagates_downstream_errors():
    client = _build_client()
    headers = _bearer(issue_browser_session_token(user_id="u@example.com", secret="test-key"))

    assert client.get("/ok", headers=headers).status_code == 200
    assert client.get("/boom", headers=headers).status_code == 500
    assert client.get("/teapot", headers=headers).status_code == 418


def test_missing_or_tampered_credentials_are_rejected_before_app():
    client = _build_client()

    assert client.get("/ok").status_code == 401

    tampered = _bearer(_tamper(issue_browser_session_token(user_id="u@example.com", secret="test-key")))
    assert client.get("/ok", headers=tampered).status_code == 401
    assert client.get("/boom", headers=tampered).status_code == 401


def test_valid_api_key_propagates_downstream_errors():
    client = _build_client()
    headers = {"X-API-Key": "test-key"}

    assert client.get("/ok", headers=headers).status_code == 200
    assert client.get("/boom", headers=headers).status_code == 500


def test_valid_jwt_propagates_downstream_errors(monkeypatch):
    import time
    monkeypatch.setenv("RAPHI_JWT_SECRET", "jwt-secret-0123456789abcdef0123456789")
    # IdP tokens are only accepted with issuer + audience configured and present.
    monkeypatch.setenv("RAPHI_JWT_ISSUER", "https://idp.example")
    monkeypatch.setenv("RAPHI_JWT_AUDIENCE", "raphi")
    client = _build_client()
    claims = {"sub": "u", "iss": "https://idp.example", "aud": "raphi", "exp": int(time.time()) + 600}
    headers = _bearer(jwt.encode(claims, "jwt-secret-0123456789abcdef0123456789", algorithm="HS256"))

    assert client.get("/ok", headers=headers).status_code == 200
    assert client.get("/boom", headers=headers).status_code == 500


def test_downstream_error_does_not_log_unauthorized(caplog):
    client = _build_client()
    headers = _bearer(issue_browser_session_token(user_id="u@example.com", secret="test-key"))

    with caplog.at_level(logging.DEBUG):
        assert client.get("/boom", headers=headers).status_code == 500

    messages = [record.getMessage() for record in caplog.records]
    assert not any("Unauthorized request" in m for m in messages)
    assert not any("Unauthorized A2A access attempt" in m for m in messages)


def test_dashboard_html_is_served_with_no_cache():
    import raphi_server

    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    response = client.get("/")

    assert response.status_code == 200
    assert "no-cache" in response.headers.get("cache-control", "")
