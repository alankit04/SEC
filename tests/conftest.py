import importlib
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Force test-safe API key BEFORE any test module imports backend.raphi_server.
# The production RAPHI_API_KEY from the shell environment must not bleed into
# the test process — the TokenAuth middleware captures api_key at import time.
os.environ["RAPHI_API_KEY"] = "test-key"
# Production defaults: ReAct loop on, legacy paths off.
# Tests that exercise the legacy pipelines must opt in explicitly with
# monkeypatch.setenv("RAPHI_REACT_LOOP", "0") etc.
os.environ.setdefault("RAPHI_REACT_LOOP", "1")
os.environ.setdefault("RAPHI_LEGACY_CHAT_AGENTIC", "0")
os.environ.setdefault("RAPHI_LEGACY_A2A", "0")
# Tests never spend money or write to the live memory database.
for _key in ("ANTHROPIC_API_KEY", "FIRECRAWL_API_KEY", "CITATION_DATABASE_URL"):
    os.environ.pop(_key, None)
os.environ["NEO4J_URI"] = "http://127.0.0.1:1"
os.environ["RAPHI_EVIDENCE_CACHE"] = "0"   # results never carry over between tests

# ── write guard: no test may write to RAPHI's real runtime data ──────────────
_ROOT = str(Path(__file__).resolve().parents[1])
_PROTECTED = tuple(os.path.join(_ROOT, p) for p in (
    "data", ".raphi_memory", ".raphi_audit", ".model_cache",
    "eval_runs.jsonl", "settings.json", "portfolio.json"))
VIOLATIONS: list[tuple[str, str]] = []


def _protected(path) -> str | None:
    try:
        p = os.path.abspath(os.fsdecode(path))
    except (TypeError, ValueError):
        return None   # file descriptors, ":memory:" handles, ...
    return p if any(p == q or p.startswith(q + os.sep) for q in _PROTECTED) else None


def _guard(event, args):
    path = None
    if event == "open":
        target, mode, flags = args
        writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        path = _protected(target) if writes else None
    elif event == "os.rename":
        path = _protected(args[1]) or _protected(args[0])
    elif event in ("os.remove", "os.rmdir", "os.truncate"):
        path = _protected(args[0])
    elif event == "os.mkdir":
        path = _protected(args[0])
        path = path if path and not os.path.isdir(path) else None
    elif event == "sqlite3.connect":
        path = _protected(args[0])
    if path:
        VIOLATIONS.append((os.environ.get("PYTEST_CURRENT_TEST", "import"), os.path.relpath(path, _ROOT)))
        raise PermissionError(f"tests must not write real RAPHI data: {path}")


sys.addaudithook(_guard)


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    """Rate limits are per process: start every test with empty buckets, so calls made
    across the suite never trip a route's per-minute limit. The server is imported
    under two module names in this suite; reset whichever are loaded."""
    for name in ("raphi_server", "backend.raphi_server"):
        limiter = getattr(sys.modules.get(name), "limiter", None)
        if limiter is not None:
            limiter.reset()
    yield


@pytest.fixture
def write_violations():
    return VIOLATIONS


def pytest_sessionfinish(session, exitstatus):
    if VIOLATIONS:
        session.exitstatus = 1


def pytest_terminal_summary(terminalreporter):
    if VIOLATIONS:
        terminalreporter.section("writes to real RAPHI data (blocked)")
        for path in sorted({p for _, p in VIOLATIONS}):
            tests = sorted({t.split(" ")[0] for t, p in VIOLATIONS if p == path})
            terminalreporter.write_line(f"{path}  <- {tests[0]} (+{len(tests) - 1} more)")


# ── redirect: runtime data goes to a throwaway folder ────────────────────────
# Modules are imported both as `x` (backend/ on sys.path) and as `backend.x`, and
# those are two separate module objects, so both are redirected.
_TMP = Path(tempfile.mkdtemp(prefix="raphi-tests-"))
_REDIRECT = {
    "citation_index": {"DEFAULT_SQLITE_PATH": "data/citation_index.sqlite"},
    "eval_logger": {"EVAL_RUN_DIR": "data/eval_runs", "EVAL_RUN_JSONL": "eval_runs.jsonl",
                    "IMMUTABLE_LEDGER_JSONL": "data/audit/immutable_run_ledger.jsonl"},
    "user_data_store": {"USER_DATA_ROOT": "data/users"},
    "governance": {"_QUEUE_PATH": "data/review_queue.json"},
    "paths": {"MODEL_CACHE_DIR": ".model_cache", "AUDIT_DIR": ".raphi_audit",
              "SETTINGS_FILE": "settings.json", "PORTFOLIO_FILE": "portfolio.json"},
    "ml_model": {"MODEL_DIR": ".model_cache"},
    "model_optimization": {"MODEL_DIR": ".model_cache", "OPT_DIR": ".model_cache/optimization"},
    "graph_memory": {"LOCAL_MEMORY_DIR": ".raphi_memory",
                     "LOCAL_MEMORY_FILE": ".raphi_memory/memory.json"},
    "conviction_store": {"LEDGER_DIR": ".raphi_audit/conviction_ledger",
                         "CONVICTIONS_FILE": ".raphi_audit/conviction_ledger/convictions.jsonl",
                         "RESOLUTIONS_FILE": ".raphi_audit/conviction_ledger/resolutions.jsonl"},
    "a2a_executor_v2": {"SESSION_STORE_DIR": ".raphi_audit"},
}

sys.path.insert(0, os.path.join(_ROOT, "backend"))
sys.path.insert(0, _ROOT)
for _name, _attrs in _REDIRECT.items():
    for _mod_name in (_name, f"backend.{_name}"):
        _mod = importlib.import_module(_mod_name)
        for _attr, _rel in _attrs.items():
            assert hasattr(_mod, _attr), f"{_mod_name}.{_attr} no longer exists; update tests/conftest.py"
            _target = _TMP / _rel
            _target.parent.mkdir(parents=True, exist_ok=True)
            setattr(_mod, _attr, _target)
for _mod_name in ("autonomy_controller", "backend.autonomy_controller"):
    _mod = importlib.import_module(_mod_name)
    for _cls in vars(_mod).values():
        if isinstance(_cls, type) and getattr(_cls.__init__, "__defaults__", None):
            _cls.__init__.__defaults__ = tuple(
                _TMP / os.path.relpath(d, _ROOT)
                if isinstance(d, Path) and str(d).startswith(_ROOT) else d
                for d in _cls.__init__.__defaults__)
