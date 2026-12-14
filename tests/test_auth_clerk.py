"""Clerk sign-in: the browser signs in with Clerk, sends its Clerk session token once to
/api/auth/clerk, and gets RAPHI's own HttpOnly session cookie back. People sign in only
through Clerk; the API key stays for scripts and the MCP bridge."""
import base64
import sys
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

import backend.raphi_server as srv

# The server imports `security` as a top-level module; patch that same object.
security = sys.modules[srv.TokenAuth.__module__]

FAPI = "clever-cat-12.clerk.accounts.dev"
PK = "pk_test_" + base64.b64encode(f"{FAPI}$".encode()).decode()
ORIGIN = "http://testserver"
SAME_ORIGIN = {"Origin": ORIGIN}

_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _token(*, key=_KEY, **overrides) -> str:
    now = int(time.time())
    claims = {"sub": "user_2abcDEF", "iss": f"https://{FAPI}", "azp": ORIGIN,
              "iat": now, "nbf": now - 5, "exp": now + 60, "sid": "sess_1"}
    claims.update(overrides)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": "ins_1"})


@pytest.fixture(autouse=True)
def clerk(monkeypatch):
    monkeypatch.setenv("CLERK_PUBLISHABLE_KEY", PK)
    monkeypatch.delenv("NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY", raising=False)
    monkeypatch.delenv("RAPHI_CLERK_AUTHORIZED_PARTIES", raising=False)
    monkeypatch.delenv("RAPHI_CLERK_ALLOWED_USERS", raising=False)
    monkeypatch.delenv("RAPHI_IDP_ADMIN_SUBJECTS", raising=False)
    # Stand-in for fetching the instance's JWKS: always our test public key.
    monkeypatch.setattr(security, "_clerk_signing_key", lambda token, fapi: _KEY.public_key())
    srv.limiter.reset()
    yield


def _client():
    return TestClient(srv.app)


def _sign_in(client, token):
    return client.post("/api/auth/clerk", json={"token": token}, headers=SAME_ORIGIN)


# ── deriving the instance from the publishable key ──────────────────

def test_frontend_api_comes_from_the_publishable_key():
    assert security.clerk_frontend_api(PK) == FAPI


@pytest.mark.parametrize("bad", ["", "sk_test_abc", "pk_test_!!!", "pk_test_" + base64.b64encode(b"no-dollar").decode()])
def test_malformed_publishable_keys_are_rejected(bad):
    with pytest.raises(ValueError):
        security.clerk_frontend_api(bad)


def test_config_endpoint_gives_the_page_the_public_key_only(monkeypatch):
    monkeypatch.setenv("CLERK_SECRET_KEY", "sk_test_must_not_leak")
    body = _client().get("/api/auth/config").json()
    assert body == {"clerk_publishable_key": PK, "clerk_frontend_api": FAPI}
    assert "sk_test" not in str(body)


def test_the_nextjs_key_name_written_by_clerks_cli_also_works(monkeypatch):
    monkeypatch.delenv("CLERK_PUBLISHABLE_KEY")
    monkeypatch.setenv("NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY", PK)
    assert _client().get("/api/auth/config").json()["clerk_frontend_api"] == FAPI
    assert _sign_in(_client(), _token()).status_code == 200


def test_config_endpoint_says_when_clerk_is_not_configured(monkeypatch):
    monkeypatch.delenv("NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY", raising=False)
    monkeypatch.delenv("CLERK_PUBLISHABLE_KEY")
    assert _client().get("/api/auth/config").json() == {"clerk_publishable_key": "", "clerk_frontend_api": ""}


# ── exchanging a Clerk token for a RAPHI session ────────────────────

def test_valid_clerk_token_sets_an_httponly_session_cookie():
    client = _client()
    resp = _sign_in(client, _token())
    assert resp.status_code == 200
    assert resp.json()["user"] == "user_2abcdef"
    cookie = resp.headers["set-cookie"].lower()
    assert "raphi_session=" in cookie and "httponly" in cookie and "samesite=strict" in cookie
    assert _token() not in resp.text     # the Clerk token is never echoed back
    me = client.get("/api/auth/me").json()
    assert me["user"] == "user_2abcdef" and me["auth_type"] == "session"


def test_email_claim_is_the_identity_when_the_session_token_carries_it():
    resp = _sign_in(_client(), _token(email="Analyst@Fund.com"))
    assert resp.json()["user"] == "analyst@fund.com"


@pytest.mark.parametrize("bad", [
    {"key": _OTHER_KEY},                                # signed by someone else
    {"exp": int(time.time()) - 120},                    # expired
    {"nbf": int(time.time()) + 600},                    # not yet valid
    {"iss": "https://evil.clerk.accounts.dev"},         # another Clerk instance
    {"azp": "https://evil.example"},                    # minted for another site
    {"azp": None},                                      # no authorized party at all
    {"sub": None},                                      # no subject
])
def test_bad_clerk_tokens_are_refused(bad):
    client = _client()
    resp = _sign_in(client, _token(**bad))
    assert resp.status_code == 401
    assert "set-cookie" not in resp.headers
    assert client.get("/api/auth/me").status_code == 401


def test_hs256_token_signed_with_the_public_key_is_refused():
    forged = jwt.encode({"sub": "user_x", "iss": f"https://{FAPI}", "azp": ORIGIN,
                         "exp": int(time.time()) + 60}, "not-a-real-secret", algorithm="HS256")
    assert _sign_in(_client(), forged).status_code == 401


def test_authorized_parties_can_be_set_explicitly(monkeypatch):
    monkeypatch.setenv("RAPHI_CLERK_AUTHORIZED_PARTIES", "https://raphi.example.com")
    assert _sign_in(_client(), _token()).status_code == 401
    ok = _sign_in(_client(), _token(azp="https://raphi.example.com"))
    assert ok.status_code == 200


def test_allowlist_limits_who_may_sign_in(monkeypatch):
    monkeypatch.setenv("RAPHI_CLERK_ALLOWED_USERS", "boss@fund.com,user_2keep")
    assert _sign_in(_client(), _token()).status_code == 403
    assert _sign_in(_client(), _token(sub="user_2keep")).status_code == 200
    assert _sign_in(_client(), _token(email="boss@fund.com")).status_code == 200


def test_role_comes_from_server_config_not_the_token(monkeypatch):
    resp = _sign_in(_client(), _token(role="admin"))
    assert resp.json()["role"] == "analyst"
    monkeypatch.setenv("RAPHI_IDP_ADMIN_SUBJECTS", "user_2abcdef")
    assert _sign_in(_client(), _token()).json()["role"] == "admin"


def test_sign_in_is_refused_when_clerk_is_not_configured(monkeypatch):
    monkeypatch.delenv("CLERK_PUBLISHABLE_KEY")
    assert _sign_in(_client(), _token()).status_code == 503


def test_cross_origin_sign_in_is_refused():
    resp = _client().post("/api/auth/clerk", json={"token": _token()},
                          headers={"Origin": "https://evil.example"})
    assert resp.status_code == 403


# ── access-code sign-in is gone ─────────────────────────────────────

def test_access_code_login_route_is_removed():
    resp = _client().post("/api/auth/login", json={"email": "a@b.co", "access_code": "x"}, headers=SAME_ORIGIN)
    assert resp.status_code in (401, 404, 405)
    assert "set-cookie" not in resp.headers


def test_api_key_still_works_for_scripts():
    resp = _client().get("/api/auth/me", headers={"X-API-Key": "test-key"})
    assert resp.status_code == 200 and resp.json()["auth_type"] == "api_key"


def test_logout_still_clears_the_cookie():
    client = _client()
    _sign_in(client, _token())
    out = client.post("/api/auth/logout", headers=SAME_ORIGIN)
    assert out.status_code == 200
    assert 'raphi_session=""' in out.headers["set-cookie"] or "max-age=0" in out.headers["set-cookie"].lower()
