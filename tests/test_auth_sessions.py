"""RAPHI's own browser session (HttpOnly cookie), external IdP JWTs, and general
hardening. People sign in with Clerk (see test_auth_clerk.py); the old access-code
login and user store are gone."""
import os
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

os.environ["RAPHI_API_KEY"] = "test-key"

import raphi_server
import security
from security import SESSION_COOKIE, decode_browser_session_token, issue_browser_session_token


REMOTE_CLIENT = ("203.0.113.9", 50000)
SAME_ORIGIN = {"Origin": "http://testserver"}


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    raphi_server.limiter.reset()
    yield


def _signed_in_client(user="analyst@fund.com", role="analyst"):
    client = TestClient(raphi_server.app, client=REMOTE_CLIENT)
    client.cookies.set(SESSION_COOKIE, issue_browser_session_token(user_id=user, role=role, secret="test-key"))
    return client


def _set_cookie(client, value):
    client.cookies.clear()
    client.cookies.set(SESSION_COOKIE, value)


# ── RAPHI session cookie ──────────────────────────────────────────────

def test_session_cookie_authenticates_reads():
    client = _signed_in_client()
    me = client.get("/api/auth/me").json()
    assert me["user"] == "analyst@fund.com" and me["auth_type"] == "session"
    assert client.get("/api/autonomy/status").status_code == 200


def test_tampered_or_missing_cookie_is_rejected():
    client = TestClient(raphi_server.app, client=REMOTE_CLIENT)
    assert client.get("/api/autonomy/status").status_code == 401
    token = issue_browser_session_token(user_id="a@b.com", secret="test-key")
    sig = token.split(".")[-1]
    _set_cookie(client, token[: -len(sig)] + ("A" if sig[0] != "A" else "B") + sig[1:])
    assert client.get("/api/autonomy/status").status_code == 401


def test_expired_cookie_is_rejected(monkeypatch):
    client = TestClient(raphi_server.app, client=REMOTE_CLIENT)
    token = issue_browser_session_token(user_id="a@b.com", secret="test-key", ttl_seconds=300)
    real_time = time.time
    monkeypatch.setattr(security.time, "time", lambda: real_time() + 3600)
    _set_cookie(client, token)
    assert client.get("/api/autonomy/status").status_code == 401


def test_cookie_session_writes_need_same_origin():
    client = _signed_in_client()
    body = {"query": "hi"}
    # Cross-site (CSRF) and origin-less writes are refused before reaching the route.
    assert client.post("/api/agentic/query", json=body, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/agentic/query", json=body).status_code == 403
    # Reads don't need it.
    assert client.get("/api/auth/me").status_code == 200


def test_logout_clears_the_cookie():
    client = _signed_in_client()
    out = client.post("/api/auth/logout")
    assert out.status_code == 200
    # (The cookie here was planted by hand, so the jar won't drop it; logout of a
    # server-set cookie is covered end to end in test_auth_clerk.py.)
    assert f"{SESSION_COOKIE}=" in out.headers["set-cookie"] and "max-age=0" in out.headers["set-cookie"].lower()


def test_access_code_sign_in_is_gone():
    client = TestClient(raphi_server.app, client=("127.0.0.1", 50000))
    r = client.post("/api/auth/login", json={"email": "a@fund.com", "access_code": "x"}, headers=SAME_ORIGIN)
    assert r.status_code in (401, 404, 405) and SESSION_COOKIE not in client.cookies
    root = Path(__file__).parent.parent
    assert not (root / "backend" / "user_store.py").exists()
    assert not (root / "scripts" / "raphi_user.py").exists()


# ── External IdP JWTs ─────────────────────────────────────────────────

def _jwt_app():
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def who(request):
        a = request.scope["raphi_auth"]
        return JSONResponse({k: a[k] for k in ("auth_type", "sub", "tenant", "role")})

    app = Starlette(routes=[Route("/api/who", who)])
    app.add_middleware(security.TokenAuth, api_key="test-key")
    return TestClient(app)


@pytest.fixture
def idp(monkeypatch):
    jwt = pytest.importorskip("jwt")
    monkeypatch.setenv("RAPHI_JWT_SECRET", "idp-secret-0123456789abcdef0123456789")
    monkeypatch.setenv("RAPHI_JWT_ISSUER", "https://idp.example")
    monkeypatch.setenv("RAPHI_JWT_AUDIENCE", "raphi")

    def mint(**claims):
        base = {"iss": "https://idp.example", "aud": "raphi", "sub": "intern@fund.com", "exp": int(time.time()) + 600}
        base.update(claims)
        return jwt.encode(base, "idp-secret-0123456789abcdef0123456789", algorithm="HS256")
    return mint


def _who(token):
    r = _jwt_app().get("/api/who", headers={"Authorization": f"Bearer {token}"})
    return r.status_code, (r.json() if r.status_code == 200 else None)


def test_idp_role_claim_is_ignored(idp):
    status, who = _who(idp(role="admin", raphi_role="admin"))
    assert status == 200 and who["role"] == "analyst" and who["auth_type"] == "jwt"


def test_idp_admin_only_from_server_list(idp, monkeypatch):
    monkeypatch.setenv("RAPHI_IDP_ADMIN_SUBJECTS", "intern@fund.com")
    assert _who(idp())[1]["role"] == "admin"


def test_idp_tenant_must_be_allowed(idp):
    assert _who(idp(tenant="someone-elses-tenant"))[0] == 401


def test_idp_tokens_need_issuer_and_audience_configured(idp, monkeypatch):
    monkeypatch.delenv("RAPHI_JWT_AUDIENCE")
    assert _who(idp())[0] == 401


def test_idp_token_for_another_app_rejected(idp):
    assert _who(idp(aud="some-other-app"))[0] == 401


# ── Misc hardening ────────────────────────────────────────────────────

def test_docs_hidden_by_default():
    client = TestClient(raphi_server.app, client=REMOTE_CLIENT)
    for path in ("/docs", "/openapi.json", "/redoc"):
        assert client.get(path).status_code in (401, 404), path


def test_frontend_keeps_no_session_token_in_js():
    html = (Path(__file__).parent.parent / "backend" / "static" / "index.html").read_text()
    assert "localStorage.setItem('raphi_session_token'" not in html
    assert "Authorization: `Bearer" not in html


def test_image_build_excludes_data_and_secrets():
    ignore = (Path(__file__).parent.parent / ".dockerignore").read_text().split()
    for entry in ("data/", ".secrets/", ".env", "settings.json", "portfolio.json", "*.pem"):
        assert entry in ignore, entry

