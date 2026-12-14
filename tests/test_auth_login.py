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
import user_store
from security import SESSION_COOKIE, decode_browser_session_token, issue_browser_session_token


LOOPBACK_CLIENT = ("127.0.0.1", 50000)
REMOTE_CLIENT = ("203.0.113.9", 50000)
SAME_ORIGIN = {"Origin": "http://testserver"}


@pytest.fixture(autouse=True)
def _reset_rate_limits(tmp_path, monkeypatch):
    raphi_server.limiter.reset()
    # Never read the developer's real user store: start every test with none.
    monkeypatch.setenv("RAPHI_USERS_FILE", str(tmp_path / "no-users.json"))
    monkeypatch.delenv("RAPHI_REQUIRE_USER_STORE", raising=False)
    monkeypatch.delenv("RAPHI_TRUST_LOOPBACK", raising=False)
    yield


def _set_cookie(client, value):
    client.cookies.clear()
    client.cookies.set(SESSION_COOKIE, value)


def _login(client: TestClient, **body):
    return client.post("/api/auth/login", json={"email": "Analyst@Fund.com", **body})


@pytest.fixture
def users(tmp_path, monkeypatch):
    """A per-user store: each person has their own code; only scrypt hashes are kept."""
    monkeypatch.setenv("RAPHI_USERS_FILE", str(tmp_path / "users.json"))
    user_store.upsert_user("analyst@fund.com", role="analyst", tenants=["local"], code="analyst-own-code")
    user_store.upsert_user("boss@fund.com", role="admin", tenants=["local"], code="boss-own-code")
    return tmp_path / "users.json"


# ── Local dev mode (no user store, loopback only) ─────────────────────

def test_login_sets_httponly_cookie_and_never_returns_the_token():
    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)

    login = _login(client, tenant="Research")

    assert login.status_code == 200
    body = login.json()
    assert "token" not in body
    assert body == {"user": "analyst@fund.com", "tenant": "research", "role": "analyst",
                    "expires_in": 60 * 60 * 12}
    set_cookie = login.headers["set-cookie"].lower()
    assert f"{SESSION_COOKIE}=" in set_cookie
    assert "httponly" in set_cookie and "samesite=strict" in set_cookie and "path=/" in set_cookie

    claims = decode_browser_session_token(client.cookies[SESSION_COOKIE], "test-key")
    assert claims["sub"] == "analyst@fund.com" and claims["role"] == "analyst"

    assert client.get("/api/auth/me").json()["user"] == "analyst@fund.com"
    assert client.get("/api/autonomy/status").status_code == 200


def test_tampered_or_missing_cookie_is_rejected():
    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    assert client.get("/api/autonomy/status").status_code == 401

    _login(client)
    token = client.cookies[SESSION_COOKIE]
    sig = token.split(".")[-1]
    _set_cookie(client, token[: -len(sig)] + ("A" if sig[0] != "A" else "B") + sig[1:])
    assert client.get("/api/autonomy/status").status_code == 401


def test_expired_cookie_is_rejected(monkeypatch):
    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    token = issue_browser_session_token(user_id="a@b.com", secret="test-key", ttl_seconds=300)
    real_time = time.time
    monkeypatch.setattr(security.time, "time", lambda: real_time() + 3600)
    _set_cookie(client, token)
    assert client.get("/api/autonomy/status").status_code == 401


def test_cookie_session_writes_need_same_origin():
    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    _login(client)
    body = {"query": "hi"}
    # Cross-site (CSRF) and origin-less writes are refused before reaching the route.
    assert client.post("/api/agentic/query", json=body, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/agentic/query", json=body).status_code == 403
    # Reads don't need it.
    assert client.get("/api/auth/me").status_code == 200


def test_logout_clears_the_cookie():
    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    _login(client)
    out = client.post("/api/auth/logout")
    assert out.status_code == 200
    assert f"{SESSION_COOKIE}=" in out.headers["set-cookie"] and "max-age=0" in out.headers["set-cookie"].lower()
    assert client.get("/api/auth/me").status_code == 401


def test_login_forces_analyst_role_even_when_role_is_supplied():
    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    response = _login(client, role="admin")
    assert response.status_code == 200
    assert response.json()["role"] == "analyst"
    assert decode_browser_session_token(client.cookies[SESSION_COOKIE], "test-key")["role"] == "analyst"


def test_login_rejects_invalid_email_and_tenant():
    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    invalid_email = client.post("/api/auth/login", json={"email": "not-an-email"})
    invalid_tenant = _login(client, tenant="A B!")
    assert invalid_email.status_code == 422
    assert "email" in invalid_email.json()["detail"]
    assert invalid_tenant.status_code == 422
    assert "tenant" in invalid_tenant.json()["detail"]


def test_remote_login_refused_without_a_user_store(monkeypatch):
    remote = TestClient(raphi_server.app, client=REMOTE_CLIENT)
    assert _login(remote).status_code == 403
    # The old opt-out no longer turns on credential-free remote sign-in.
    monkeypatch.setenv("RAPHI_ALLOW_REMOTE_EMAIL_LOGIN", "1")
    assert _login(remote).status_code == 403


def test_login_requires_a_signing_secret(monkeypatch):
    client = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    monkeypatch.delenv("RAPHI_SESSION_SECRET", raising=False)
    monkeypatch.setattr(raphi_server, "api_key", "")
    response = _login(client)
    assert response.status_code == 503
    assert response.json() == {"detail": "session signing is not configured"}


# ── Per-user access codes ─────────────────────────────────────────────

def test_user_store_login_works_remotely_with_own_code(users):
    remote = TestClient(raphi_server.app, client=REMOTE_CLIENT)
    r = _login(remote, access_code="analyst-own-code")
    assert r.status_code == 200 and r.json()["role"] == "analyst"
    boss = remote.post("/api/auth/login", json={"email": "boss@fund.com", "access_code": "boss-own-code"})
    assert boss.status_code == 200 and boss.json()["role"] == "admin"


def test_one_users_code_cannot_sign_in_as_another(users):
    remote = TestClient(raphi_server.app, client=REMOTE_CLIENT)
    r = remote.post("/api/auth/login", json={"email": "boss@fund.com", "access_code": "analyst-own-code"})
    assert r.status_code == 401
    assert SESSION_COOKIE not in remote.cookies


def test_user_store_applies_on_loopback_too(users):
    local = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    assert _login(local).status_code == 401                       # no code
    assert _login(local, access_code="wrong").status_code == 401
    assert local.post("/api/auth/login",
                      json={"email": "nobody@fund.com", "access_code": "analyst-own-code"}).status_code == 401


def test_user_can_only_use_their_own_tenants(users, monkeypatch):
    monkeypatch.setenv("RAPHI_ALLOWED_TENANTS", "local,research")
    remote = TestClient(raphi_server.app, client=REMOTE_CLIENT)
    assert _login(remote, access_code="analyst-own-code", tenant="research").status_code == 401


def test_user_store_keeps_only_hashes(users):
    raw = users.read_text()
    assert "analyst-own-code" not in raw and "boss-own-code" not in raw and '"scrypt$' in raw
    assert oct(users.stat().st_mode & 0o777) == "0o600"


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


def test_deployed_server_never_falls_back_to_email_only_login(monkeypatch):
    # The container sets RAPHI_REQUIRE_USER_STORE=1: no user store means no sign-in at all,
    # even from loopback (a proxy can make every client look like 127.0.0.1).
    monkeypatch.setenv("RAPHI_REQUIRE_USER_STORE", "1")
    local = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    assert _login(local).status_code == 403


def test_image_build_excludes_data_and_secrets():
    ignore = (Path(__file__).parent.parent / ".dockerignore").read_text().split()
    for entry in ("data/", ".secrets/", ".env", "settings.json", "portfolio.json", "*.pem"):
        assert entry in ignore, entry


def test_trusted_loopback_signs_in_without_a_code(users, monkeypatch):
    monkeypatch.setenv("RAPHI_TRUST_LOOPBACK", "1")
    local = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    r = local.post("/api/auth/login", json={"email": "boss@fund.com"})
    assert r.status_code == 200 and r.json()["role"] == "admin"     # role still from the store


def test_trusted_loopback_never_applies_to_remote_or_deployed(users, monkeypatch):
    monkeypatch.setenv("RAPHI_TRUST_LOOPBACK", "1")
    remote = TestClient(raphi_server.app, client=REMOTE_CLIENT)
    assert remote.post("/api/auth/login", json={"email": "boss@fund.com"}).status_code == 401
    monkeypatch.setenv("RAPHI_REQUIRE_USER_STORE", "1")
    local = TestClient(raphi_server.app, client=LOOPBACK_CLIENT)
    assert local.post("/api/auth/login", json={"email": "boss@fund.com"}).status_code == 401
