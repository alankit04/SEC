import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient


sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

os.environ["RAPHI_API_KEY"] = "test-key"

import raphi_server
from security import decode_browser_session_token


LOOPBACK_CLIENT = ("127.0.0.1", 50000)


def _login(client: TestClient, **body):
    return client.post("/api/auth/login", json={"email": "Analyst@Fund.com", **body})


def test_login_issues_analyst_session_and_authenticates_bearer_token():
    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)

    login = _login(client, tenant="Research")

    assert login.status_code == 200
    body = login.json()
    assert body["token"]
    assert body["user"] == "analyst@fund.com"
    assert body["tenant"] == "research"
    assert body["role"] == "analyst"
    assert body["expires_in"] == 60 * 60 * 12
    claims = decode_browser_session_token(body["token"], "test-key")
    assert claims["sub"] == "analyst@fund.com"
    assert claims["role"] == "analyst"

    authenticated = client.get(
        "/api/autonomy/status",
        headers={"Authorization": f"Bearer {body['token']}"},
    )
    assert authenticated.status_code == 200

    assert client.get("/api/autonomy/status").status_code == 401

    token_parts = body["token"].split(".")
    signature = token_parts[-1]
    token_parts[-1] = ("A" if signature[0] != "A" else "B") + signature[1:]
    tampered = ".".join(token_parts)
    assert client.get(
        "/api/autonomy/status",
        headers={"Authorization": f"Bearer {tampered}"},
    ).status_code == 401


def test_login_forces_analyst_role_even_when_role_is_supplied():
    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)

    response = _login(client, role="admin")

    assert response.status_code == 200
    assert response.json()["role"] == "analyst"
    assert decode_browser_session_token(response.json()["token"], "test-key")["role"] == "analyst"


def test_login_rejects_invalid_email_and_tenant():
    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)

    invalid_email = client.post("/api/auth/login", json={"email": "not-an-email"})
    invalid_tenant = _login(client, tenant="A B!")

    assert invalid_email.status_code == 422
    assert "email" in invalid_email.json()["detail"]
    assert invalid_tenant.status_code == 422
    assert "tenant" in invalid_tenant.json()["detail"]


def test_login_rejects_remote_clients_unless_explicitly_enabled(monkeypatch):
    remote_client = TestClient(raphi_server.app, client=("203.0.113.9", 50000))

    assert _login(remote_client).status_code == 403

    monkeypatch.setenv("RAPHI_ALLOW_REMOTE_EMAIL_LOGIN", "1")
    assert _login(remote_client).status_code == 200


def test_login_requires_a_signing_secret(monkeypatch):
    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    monkeypatch.delenv("RAPHI_SESSION_SECRET", raising=False)
    monkeypatch.setattr(raphi_server, "api_key", "")

    response = _login(client)

    assert response.status_code == 503
    assert response.json() == {"detail": "session signing is not configured"}
