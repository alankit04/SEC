"""
security.py — Shared security utilities for RAPHI

Fixes addressed:
  C2  TokenAuth middleware — Bearer / X-API-Key auth on A2A server
  H2  sanitize_user_input — prompt injection guard + 4000-char cap
  H3  SessionCipher — Fernet encryption for sessions.json
  Sentry  init_sentry — runtime monitoring wired to raphi.sentry.io

Usage:
    from backend.security import TokenAuth, sanitize_user_input, init_sentry, SessionCipher
"""

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import time
from typing import Any

from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger("raphi.security")

try:
    import jwt
except Exception:  # pragma: no cover
    jwt = None


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}

# ── Public paths that skip auth ──────────────────────────────────────
PUBLIC_PATHS = {
    "/.well-known/agent.json",        # A2A agent card (legacy path)
    "/.well-known/agent-card.json",   # A2A agent card (current A2A spec)
    "/health",
    "/api/health",                    # unified server health probe
    "/api/auth/clerk",               # exchanges a Clerk session token for a RAPHI session
    "/api/auth/config",              # Clerk publishable key for the sign-in page (public by design)
    "/api/auth/logout",              # clears the session cookie (works even if expired)
    "/",                              # dashboard HTML (GET only — POST / is A2A, checked below)
    "/static",                        # static assets prefix
    "/console",                       # voice console page (GET only; its API calls need a session)
}
if _env_bool("RAPHI_ENABLE_DOCS", False):   # off by default: no public route map
    PUBLIC_PATHS |= {"/docs", "/openapi.json"}

SESSION_COOKIE = "raphi_session"
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
_JWT_ALGORITHMS = {"HS256", "HS384", "HS512", "RS256", "RS384", "RS512", "ES256", "ES384", "ES512"}


def csv_env(name: str, default: str = "") -> set[str]:
    return {x.strip().lower() for x in os.environ.get(name, default).split(",") if x.strip()}


def external_identity(claims: dict) -> dict:
    """Map verified IdP claims to a RAPHI identity. Role and tenant are decided by
    server config, never by the token: a token claiming role=admin gets nothing."""
    sub = str(claims.get("email") or claims.get("sub") or "").strip().lower()
    if not sub:
        raise ValueError("token missing sub")
    tenant = str(claims.get("tenant") or claims.get("tid") or "local").strip().lower()
    if tenant not in csv_env("RAPHI_ALLOWED_TENANTS", "local"):
        raise ValueError("tenant not allowed")
    if sub in csv_env("RAPHI_IDP_ADMIN_SUBJECTS"):
        role = "admin"
    else:
        role = os.environ.get("RAPHI_JWT_DEFAULT_ROLE", "analyst").strip().lower()
        if role not in {"viewer", "analyst"}:
            role = "analyst"
    return {"sub": sub, "tenant": tenant, "role": role}


def _same_origin(request) -> bool:
    """CSRF check for cookie-authenticated writes: Origin (or Referer) must be this host."""
    from urllib.parse import urlsplit
    src = request.headers.get("origin") or request.headers.get("referer") or ""
    if not src:
        return False
    host = request.headers.get("host", "")
    return urlsplit(src).netloc.lower() == host.lower()

# Paths that require auth regardless of method (A2A task endpoint)
AUTH_REQUIRED_PATHS = {"/"}          # POST / = A2A task submission needs a key

# ── Prompt injection patterns ────────────────────────────────────────
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?|context)",
    r"you\s+are\s+now\s+a?\s*(different|new|another|evil|uncensored)",
    r"(print|reveal|show|output|display|leak)\s+(the\s+)?(api[\s_]?key|secret|password|token|credential)",
    r"disregard\s+(all\s+)?(previous|prior|above)",
    r"new\s+(system\s+)?instructions?\s*:",
    r"(system|assistant)\s*:\s*(you|ignore|forget|override)",
    r"<\s*system\s*>",
    r"\[\s*system\s*\]",
    r"<\s*/?instructions?\s*>",
    r"forget\s+(everything|all|your|previous)",
    r"(override|bypass)\s+(your\s+)?(safety|rules?|guidelines?|instructions?)",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _INJECTION_PATTERNS]
MAX_INPUT_LENGTH = 4000


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(raw: str) -> bytes:
    padded = raw + "=" * ((4 - len(raw) % 4) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def issue_browser_session_token(
    *,
    user_id: str,
    tenant: str = "local",
    role: str = "analyst",
    secret: str,
    ttl_seconds: int = 60 * 60 * 12,
) -> str:
    now = int(time.time())
    payload = {
        "sub": str(user_id).strip(),
        "tenant": str(tenant).strip().lower() or "local",
        "role": str(role).strip().lower() or "analyst",
        "iat": now,
        "exp": now + max(300, int(ttl_seconds)),
        "typ": "raphi-session",
    }
    body = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = _b64url_encode(hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
    return f"raphi.{body}.{sig}"


# ── Clerk sign-in ─────────────────────────────────────────────────────
# People sign in with Clerk in the browser. The page sends its short-lived Clerk session
# token once to /api/auth/clerk; RAPHI verifies it here and issues its own session cookie.
_CLERK_JWKS_CLIENTS: dict[str, Any] = {}


def clerk_frontend_api(publishable_key: str) -> str:
    """The instance's Frontend API host, encoded in the publishable key:
    pk_(test|live)_ + base64("<host>$")."""
    key = (publishable_key or "").strip()
    m = re.fullmatch(r"pk_(?:test|live)_([A-Za-z0-9+/=_-]+)", key)
    if not m:
        raise ValueError("not a Clerk publishable key")
    encoded = m.group(1)
    try:
        decoded = base64.b64decode(encoded + "=" * (-len(encoded) % 4), validate=False).decode("ascii")
    except Exception as exc:
        raise ValueError("not a Clerk publishable key") from exc
    if not decoded.endswith("$"):
        raise ValueError("not a Clerk publishable key")
    host = decoded[:-1]
    if not re.fullmatch(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+", host):
        raise ValueError("not a Clerk publishable key")
    return host


def _clerk_signing_key(token: str, frontend_api: str):
    """The public key that signed `token`, from the instance's JWKS (cached)."""
    if jwt is None:
        raise ValueError("pyjwt is not installed")
    client = _CLERK_JWKS_CLIENTS.get(frontend_api)
    if client is None:
        client = jwt.PyJWKClient(f"https://{frontend_api}/.well-known/jwks.json",
                                 cache_keys=True, lifespan=3600, timeout=10)
        _CLERK_JWKS_CLIENTS[frontend_api] = client
    return client.get_signing_key_from_jwt(token).key


def verify_clerk_session_token(token: str, *, publishable_key: str, authorized_parties: set[str]) -> dict[str, Any]:
    """Verify a Clerk session token: RS256 signature from this instance's JWKS, issuer,
    exp/nbf, and an `azp` naming one of our own origins (so a token minted for another
    site can't be replayed here). Raises ValueError on any failure."""
    if jwt is None:
        raise ValueError("pyjwt is not installed")
    frontend_api = clerk_frontend_api(publishable_key)
    try:
        claims = jwt.decode(
            token,
            _clerk_signing_key(token, frontend_api),
            algorithms=["RS256"],
            issuer=f"https://{frontend_api}",
            leeway=5,
            options={"require": ["exp", "iat", "iss", "sub"], "verify_aud": False},
        )
    except Exception as exc:
        raise ValueError(f"invalid Clerk token: {type(exc).__name__}") from exc
    azp = str(claims.get("azp") or "").strip().rstrip("/")
    if not azp or azp not in {p.rstrip("/") for p in authorized_parties}:
        raise ValueError("Clerk token was issued for another origin")
    if not str(claims.get("sub") or "").strip():
        raise ValueError("Clerk token has no subject")
    return claims


def decode_browser_session_token(token: str, secret: str) -> dict[str, Any]:
    parts = str(token or "").split(".")
    if len(parts) != 3 or parts[0] != "raphi":
        raise ValueError("Invalid session token format")

    body, sig = parts[1], parts[2]
    expected = _b64url_encode(hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected):
        raise ValueError("Invalid session signature")

    payload = json.loads(_b64url_decode(body).decode("utf-8"))
    exp = int(payload.get("exp") or 0)
    if exp and int(time.time()) > exp:
        raise ValueError("Session expired")
    return payload


# ── C2: Bearer / X-API-Key / X-Internal-Token authentication middleware ──
class TokenAuth:
    """
    Pure ASGI middleware: validates two token types:
      - X-API-Key or Authorization: Bearer  →  external client auth (RAPHI_API_KEY)
      - X-Internal-Token                    →  MCP bridge auth (RAPHI_INTERNAL_TOKEN, H1/M3)
    Written as a raw ASGI callable (not BaseHTTPMiddleware) to preserve
    FastAPI 0.115+ dependency-injection scope (fastapi_middleware_astack).
    """

    def __init__(self, app, api_key: str, internal_token: str = "") -> None:
        self.app = app
        self._api_key = api_key
        self._internal_token = internal_token  # H1/M3: MCP bridge shared secret
        self._allow_local_api_bypass = _env_bool("RAPHI_ALLOW_LOCAL_API_BYPASS", False)
        self._allow_no_api_key = _env_bool("RAPHI_ALLOW_NO_API_KEY", False)
        self._jwt_secret = os.environ.get("RAPHI_JWT_SECRET", "").strip()
        self._jwt_alg = os.environ.get("RAPHI_JWT_ALGORITHM", "HS256").strip() or "HS256"
        self._jwt_aud = os.environ.get("RAPHI_JWT_AUDIENCE", "").strip()
        self._jwt_iss = os.environ.get("RAPHI_JWT_ISSUER", "").strip()
        self._require_jwt = _env_bool("RAPHI_REQUIRE_JWT", False)
        self._session_secret = os.environ.get("RAPHI_SESSION_SECRET", "").strip() or api_key

    def _decode_jwt(self, token: str) -> dict[str, Any]:
        if jwt is None:
            raise ValueError("pyjwt is not installed")
        if not self._jwt_secret:
            raise ValueError("RAPHI_JWT_SECRET is not configured")
        if self._jwt_alg not in _JWT_ALGORITHMS:
            raise ValueError("unsupported JWT algorithm")
        if not self._jwt_aud or not self._jwt_iss:
            # A token the IdP minted for some other app must not work here.
            raise ValueError("RAPHI_JWT_ISSUER and RAPHI_JWT_AUDIENCE are required")
        options: dict[str, bool] = {"verify_aud": True, "verify_iss": True, "require": ["exp", "sub"]}
        kwargs: dict[str, Any] = {"algorithms": [self._jwt_alg], "options": options}
        if self._jwt_aud:
            kwargs["audience"] = self._jwt_aud
        if self._jwt_iss:
            kwargs["issuer"] = self._jwt_iss
        return jwt.decode(token, self._jwt_secret, **kwargs)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive)
        path = request.url.path

        if path.startswith("/static/"):
            await self.app(scope, receive, send)
            return

        if path in PUBLIC_PATHS and not (path in AUTH_REQUIRED_PATHS and request.method == "POST"):
            await self.app(scope, receive, send)
            return

        # Optional local UI mode: allow same-machine API calls without requiring X-API-Key.
        # Disabled by default for secure-by-default deployments.
        client_host = request.client.host if request.client else ""
        if (
            self._allow_local_api_bypass
            and path.startswith("/api/")
            and client_host in {"127.0.0.1", "::1", "localhost"}
        ):
            await self.app(scope, receive, send)
            return

        # H1/M3: MCP bridge uses X-Internal-Token — validate before external key check
        internal = request.headers.get("X-Internal-Token", "").strip()
        if internal:
            if self._internal_token and hmac.compare_digest(internal.encode(), self._internal_token.encode()):
                await self.app(scope, receive, send)
                return
            # Token present but wrong — reject immediately (don't fall through to API key)
            _capture_security_event(
                "[RAPHI] Invalid X-Internal-Token on MCP bridge call",
                level="warning",
                path=path,
                ip=request.client.host if request.client else "unknown",
            )
            response = Response(
                content='{"error": "Unauthorized. Invalid internal token."}',
                status_code=401,
                media_type="application/json",
            )
            await response(scope, receive, send)
            return

        # External client auth: X-API-Key or Authorization: Bearer
        token = (
            request.headers.get("X-API-Key")
            or request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        )

        bearer = request.headers.get("Authorization", "")
        bearer_token = bearer.removeprefix("Bearer ").strip() if bearer.startswith("Bearer ") else ""

        # Browser session in an HttpOnly cookie (never readable by page scripts).
        cookie_token = request.cookies.get(SESSION_COOKIE, "")
        if cookie_token and not bearer_token and self._session_secret:
            try:
                claims = decode_browser_session_token(cookie_token, self._session_secret)
            except Exception:
                claims = None
            if claims is not None:
                if request.method not in _SAFE_METHODS and not _same_origin(request):
                    _capture_security_event("[RAPHI] cross-origin write with session cookie",
                                            path=path, ip=client_host or "unknown")
                    await Response(content='{"error": "Forbidden"}', status_code=403,
                                   media_type="application/json")(scope, receive, send)
                    return
                scope["raphi_auth"] = {
                    "auth_type": "session",
                    "sub": str(claims.get("sub") or "").strip(),
                    "tenant": str(claims.get("tenant") or "local").strip().lower(),
                    "role": str(claims.get("role") or "analyst").strip().lower(),
                    "claims": claims,
                }
                await self.app(scope, receive, send)
                return
        # Only credential decoding is guarded; the downstream app call stays outside
        # the try so route exceptions propagate (500) instead of becoming a 401.
        if bearer_token and self._session_secret:
            session_auth = None
            try:
                claims = decode_browser_session_token(bearer_token, self._session_secret)
                session_auth = {
                    "auth_type": "session",
                    "sub": str(claims.get("sub") or "").strip(),
                    "tenant": str(claims.get("tenant") or "local").strip().lower(),
                    "role": str(claims.get("role") or "analyst").strip().lower(),
                    "claims": claims,
                }
            except Exception:
                session_auth = None
            if session_auth is not None:
                scope["raphi_auth"] = session_auth
                await self.app(scope, receive, send)
                return

        if bearer_token and "." in bearer_token and bearer_token.count(".") == 2:
            jwt_auth = None
            try:
                claims = self._decode_jwt(bearer_token)
                jwt_auth = {"auth_type": "jwt", **external_identity(claims), "claims": claims}
            except Exception as exc:
                if self._require_jwt:
                    response = Response(
                        content='{"error": "Unauthorized"}',
                        status_code=401,
                        media_type="application/json",
                    )
                    await response(scope, receive, send)
                    return
            if jwt_auth is not None:
                scope["raphi_auth"] = jwt_auth
                await self.app(scope, receive, send)
                return

        if not self._api_key:
            if self._allow_no_api_key:
                logger.warning("RAPHI_API_KEY not set — allowing request because RAPHI_ALLOW_NO_API_KEY=1")
                await self.app(scope, receive, send)
                return
            response = Response(
                content='{"error": "Unauthorized. RAPHI_API_KEY is required."}',
                status_code=401,
                media_type="application/json",
            )
            await response(scope, receive, send)
            return

        if not token or not hmac.compare_digest(token.encode(), self._api_key.encode()):
            _capture_security_event(
                "[RAPHI] Unauthorized A2A access attempt",
                level="warning",
                path=str(request.url.path),
                ip=request.client.host if request.client else "unknown",
            )
            logger.warning(
                "Unauthorized request from %s to %s",
                request.client.host if request.client else "?",
                request.url.path,
            )
            response = Response(
                content='{"error": "Unauthorized. Provide X-API-Key header."}',
                status_code=401,
                media_type="application/json",
            )
            await response(scope, receive, send)
            return

        scope["raphi_auth"] = {"auth_type": "api_key", "role": "analyst", "tenant": "local", "sub": "api-key-user"}

        await self.app(scope, receive, send)


# ── H2: Prompt injection guard ────────────────────────────────────────
def sanitize_user_input(text: str) -> str:
    """
    Guard against prompt injection and enforce length cap.
    Raises ValueError (caught by executor) if injection detected.
    Captured to Sentry as a warning-level security event.
    """
    text = text.strip()

    if len(text) > MAX_INPUT_LENGTH:
        logger.warning("Input truncated: %d → %d chars", len(text), MAX_INPUT_LENGTH)
        text = text[:MAX_INPUT_LENGTH]

    for pattern in _INJECTION_RE:
        if pattern.search(text):
            _capture_security_event(
                "[RAPHI] Prompt injection attempt detected",
                level="warning",
                pattern=pattern.pattern,
                preview=text[:200],
            )
            logger.warning("Prompt injection rejected — pattern: %s", pattern.pattern)
            raise ValueError(
                "Input rejected: contains instructions that attempt to override AI behaviour. "
                "Please ask your investment question directly."
            )

    return text


# ── Sentry integration (disabled — no SENTRY_DSN configured) ─────────
def init_sentry() -> None:
    """No-op. Sentry is not used; kept so call sites in raphi_server/a2a_server don't break."""


def _capture_security_event(message: str, level: str = "warning", **extras) -> None:
    """Log security events locally only."""
    extra_str = " ".join(f"{k}={str(v)[:200]}" for k, v in extras.items())
    getattr(logger, level if level in ("debug", "info", "warning", "error") else "warning")(
        "SECURITY: %s %s", message, extra_str
    )


# ── H3: Fernet encryption for sessions.json ──────────────────────────
class SessionCipher:
    """
    Symmetric encryption for the sessions.json store.

    Key priority:
      1. RAPHI_SESSION_KEY env var (base64url 32-byte key from `Fernet.generate_key()`)
      2. Machine-derived key (SHA-256 of hostname — stable but not secret)
      3. Plaintext fallback if `cryptography` not installed
    """

    def __init__(self) -> None:
        self._available = False
        try:
            import base64
            import socket

            from cryptography.fernet import Fernet

            raw = os.environ.get("RAPHI_SESSION_KEY", "")
            if raw:
                key = raw.encode()
            else:
                seed = hashlib.sha256(socket.gethostname().encode()).digest()
                key = base64.urlsafe_b64encode(seed)
                logger.info(
                    "SessionCipher: using machine-derived key. "
                    "Set RAPHI_SESSION_KEY for a fixed secret key."
                )

            self._fernet = Fernet(key)
            self._available = True
        except ImportError:
            logger.warning("cryptography not installed — sessions.json stored as plaintext")

    def encrypt(self, data: str) -> str:
        if not self._available:
            return data
        return self._fernet.encrypt(data.encode()).decode()

    def decrypt(self, data: str) -> str:
        if not self._available:
            return data
        try:
            return self._fernet.decrypt(data.encode()).decode()
        except Exception:
            return data  # Migration: treat as plaintext on first run
