from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parents[1]
USER_DATA_ROOT = BASE_DIR / "data" / "users"

# One identity rule for every scope component (tenant, user). The value is
# lowercased exactly once (normalize_identity) and then validated; it is never
# rewritten, so two different identities can never share a directory.
IDENTITY_COMPONENT_RE = re.compile(r"^[a-z0-9][a-z0-9_.@+-]{0,127}$")


class InvalidScopeError(ValueError):
    """Raised when a tenant/user identity component is not a safe path component."""


class CorruptStoreError(RuntimeError):
    """Raised when a JSON store exists but cannot be parsed.

    The unreadable file is moved aside to ``<name>.corrupt-<unix_ts>`` so the
    next write cannot silently replace the user's data with defaults.
    """

    def __init__(self, path: Path, backup: Path | None, reason: str) -> None:
        self.path = Path(path)
        self.backup = backup
        self.reason = reason
        where = f"; preserved as {backup.name}" if backup else ""
        super().__init__(f"JSON store {self.path.name} is corrupt ({reason}){where}")


def normalize_identity(value: Any) -> str:
    """The single normalisation step for identity components: strip + lowercase."""
    return str(value if value is not None else "").strip().lower()


def validate_identity_component(value: Any, *, field: str = "identity") -> str:
    """Normalise and validate one identity component; raise instead of rewriting."""
    normalized = normalize_identity(value)
    if (
        not normalized
        or ".." in normalized
        or "/" in normalized
        or "\\" in normalized
        or ":" in normalized
        or not IDENTITY_COMPONENT_RE.fullmatch(normalized)
    ):
        raise InvalidScopeError(f"Invalid {field}: must match {IDENTITY_COMPONENT_RE.pattern}")
    return normalized


def is_valid_identity_component(value: Any) -> bool:
    try:
        validate_identity_component(value)
    except InvalidScopeError:
        return False
    return True


def split_scope(user_scope: str) -> tuple[str, str]:
    raw = str(user_scope if user_scope is not None else "").strip()
    if ":" in raw:
        tenant, user = raw.split(":", 1)
    else:
        tenant, user = "local", raw
    return (
        validate_identity_component(tenant, field="tenant"),
        validate_identity_component(user, field="user"),
    )


def user_dir(user_scope: str) -> Path:
    tenant, user = split_scope(user_scope)
    root = Path(USER_DATA_ROOT)
    path = root / tenant / user
    # Defence in depth: the validated components cannot escape the root.
    if path.resolve().parent.parent != root.resolve():
        raise InvalidScopeError("scope resolves outside the user data root")
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_path(user_scope: str) -> Path:
    return user_dir(user_scope) / "settings.json"


def portfolio_path(user_scope: str) -> Path:
    return user_dir(user_scope) / "portfolio.json"


def compliance_path(user_scope: str) -> Path:
    return user_dir(user_scope) / "compliance.json"


# ── locking ───────────────────────────────────────────────────────────
_PATH_LOCKS: dict[str, threading.RLock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _lock_key(path: Path) -> str:
    return str(Path(path).resolve())


def _lock_for(path: Path) -> threading.RLock:
    key = _lock_key(path)
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


@contextmanager
def path_lock(path: Path) -> Iterator[None]:
    """Per-path re-entrant lock; hold it across a read-modify-write cycle."""
    lock = _lock_for(Path(path))
    with lock:
        yield


# ── read / write ──────────────────────────────────────────────────────
def _quarantine(path: Path) -> Path | None:
    backup = path.with_name(f"{path.name}.corrupt-{int(time.time())}")
    suffix = 0
    while backup.exists():
        suffix += 1
        backup = path.with_name(f"{path.name}.corrupt-{int(time.time())}-{suffix}")
    try:
        os.replace(path, backup)
    except OSError:
        return None
    return backup


def load_json(path: Path, default: Any) -> Any:
    """Load a JSON store.

    Missing file -> a copy of ``default``. Unparseable file (or a top-level
    type that differs from a dict default) -> the file is renamed to
    ``<name>.corrupt-<unix_ts>`` and CorruptStoreError is raised.
    """
    path = Path(path)
    with path_lock(path):
        if not path.exists():
            return copy.deepcopy(default)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            backup = _quarantine(path)
            raise CorruptStoreError(path, backup, f"unparseable JSON: {exc}") from exc
        if isinstance(default, dict) and not isinstance(data, dict):
            backup = _quarantine(path)
            raise CorruptStoreError(path, backup, f"expected an object, found {type(data).__name__}")
        return data


def save_json(path: Path, payload: Any) -> None:
    """Atomically write ``payload`` as private (0600) JSON.

    Temp file in the same directory, flush + fsync, chmod 0600, then
    os.replace — readers only ever see the old or the new complete file.
    """
    path = Path(path)
    text = json.dumps(payload, indent=2, sort_keys=True)
    with path_lock(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise


def append_jsonl(path: Path, record: Any) -> None:
    """Append one JSON line under the per-path lock (private, fsynced)."""
    path = Path(path)
    line = json.dumps(record, sort_keys=True, default=str) + "\n"
    with path_lock(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(path, 0o600)
