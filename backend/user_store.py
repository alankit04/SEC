"""
user_store.py — per-user sign-in credentials for RAPHI.

Each person has their own access code. The server stores only an scrypt hash of
it, alongside that person's role and allowed tenants. There is no shared code:
knowing one person's code says nothing about anyone else's, and nobody can sign
in as a different email or pick their own role.

File: RAPHI_USERS_FILE (default .secrets/raphi_users.json), mode 0600.

    {
      "alice@fund.com": {"code_hash": "scrypt$16384$8$1$<salt>$<hash>",
                          "role": "admin", "tenants": ["local"]}
    }

Manage it with scripts/raphi_user.py (add / reset / remove / list).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
from pathlib import Path
from typing import Any

VALID_ROLES = {"viewer", "analyst", "admin"}
_N, _R, _P = 2**14, 8, 1
_DKLEN = 32
_lock = threading.Lock()


def users_path() -> Path:
    raw = os.environ.get("RAPHI_USERS_FILE", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parent.parent / ".secrets" / "raphi_users.json"


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(raw: str) -> bytes:
    return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))


def hash_code(code: str, *, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    dk = hashlib.scrypt(code.encode("utf-8"), salt=salt, n=_N, r=_R, p=_P, dklen=_DKLEN)
    return f"scrypt${_N}${_R}${_P}${_b64(salt)}${_b64(dk)}"


def _check(code: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, want = stored.split("$")
        if scheme != "scrypt":
            return False
        got = hashlib.scrypt(
            code.encode("utf-8"), salt=_unb64(salt), n=int(n), r=int(r), p=int(p), dklen=len(_unb64(want))
        )
        return hmac.compare_digest(got, _unb64(want))
    except (ValueError, TypeError):
        return False


# Spent on unknown emails so a miss takes as long as a wrong code.
_DUMMY_HASH = hash_code("raphi-dummy-code", salt=b"\0" * 16)


def load_users() -> dict[str, dict[str, Any]]:
    path = users_path()
    if not path.is_file():
        return {}
    data = json.loads(path.read_text() or "{}")
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a JSON object")
    return {str(k).strip().lower(): v for k, v in data.items() if isinstance(v, dict)}


def is_configured() -> bool:
    try:
        return bool(load_users())
    except Exception:
        return False


def authenticate(email: str, code: str, tenant: str) -> dict[str, Any] | None:
    """Return {"email", "role", "tenant"} if this email's own code matches and
    the tenant is one this user may use. None otherwise (same timing either way)."""
    email = str(email or "").strip().lower()
    tenant = str(tenant or "local").strip().lower()
    try:
        record = load_users().get(email)
    except Exception:
        record = None
    if not record:
        _check(code, _DUMMY_HASH)
        return None
    if not _check(code, str(record.get("code_hash", ""))):
        return None
    role = str(record.get("role", "analyst")).strip().lower()
    if role not in VALID_ROLES:
        return None
    tenants = {str(t).strip().lower() for t in record.get("tenants", ["local"])}
    if tenant not in tenants:
        return None
    return {"email": email, "role": role, "tenant": tenant}


def _save(users: dict[str, dict[str, Any]]) -> None:
    path = users_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(users, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def upsert_user(email: str, *, role: str = "analyst", tenants: list[str] | None = None,
                code: str | None = None) -> str:
    """Create or reset a user. Returns the plaintext code (shown once, never stored)."""
    email = str(email).strip().lower()
    role = str(role).strip().lower()
    if role not in VALID_ROLES:
        raise ValueError(f"role must be one of {sorted(VALID_ROLES)}")
    code = code or secrets.token_urlsafe(18)
    with _lock:
        users = load_users()
        users[email] = {
            "code_hash": hash_code(code),
            "role": role,
            "tenants": sorted({t.strip().lower() for t in (tenants or ["local"]) if t.strip()}),
        }
        _save(users)
    return code


def remove_user(email: str) -> bool:
    email = str(email).strip().lower()
    with _lock:
        users = load_users()
        if users.pop(email, None) is None:
            return False
        _save(users)
    return True
