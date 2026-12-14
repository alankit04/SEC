"""README start command, documented flags, and Docker defaults (task B5c).

The real-start test runs the exact command documented in README.md (with only
the host/port/env-file values substituted) and checks the server comes up with
the Anthropic provider configured from the env file.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
README = REPO_ROOT / "README.md"
DOCKERFILE = REPO_ROOT / "Dockerfile"
COMPOSE = REPO_ROOT / "docker-compose.demo.yml"

START_COMMAND = "uvicorn backend.raphi_server:app --host 127.0.0.1 --port 9999 --env-file .env"
LOGIN_SENTENCE = (
    "People sign in with Clerk: set CLERK_PUBLISHABLE_KEY, and RAPHI_SESSION_SECRET "
    "(separate from RAPHI_API_KEY), then open http://localhost:9999."
)
_START_RE = re.compile(r"^\s*(uvicorn\s+backend\.raphi_server:app\b[^\n]*)$", re.MULTILINE)


def _readme_text() -> str:
    return README.read_text(encoding="utf-8")


def _documented_command() -> list[str]:
    matches = _START_RE.findall(_readme_text())
    assert len(matches) == 1, f"expected exactly one documented start command, found {matches!r}"
    return shlex.split(matches[0].strip())


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_readme_documents_working_start_command_and_flags():
    text = _readme_text()
    assert START_COMMAND in text
    assert "python backend/raphi_server.py" not in text
    assert LOGIN_SENTENCE in text
    assert "RAPHI_REACT_LOOP" in text
    assert "RAPHI_LEGACY_CHAT_AGENTIC" in text


def test_docker_files_document_react_default_and_not_remote_login():
    assert "RAPHI_REACT_LOOP=1" in DOCKERFILE.read_text(encoding="utf-8")
    compose = COMPOSE.read_text(encoding="utf-8")
    assert "RAPHI_REACT_LOOP" in compose
    assert "RAPHI_ALLOW_REMOTE_EMAIL_LOGIN: " not in compose
    assert "RAPHI_ALLOW_REMOTE_EMAIL_LOGIN" not in DOCKERFILE.read_text(encoding="utf-8")


def test_documented_start_command_boots_with_env_file(tmp_path):
    documented = _documented_command()
    assert documented[0] == "uvicorn"

    port = _free_port()
    env_file = tmp_path / "test.env"
    env_file.write_text("RAPHI_API_KEY=test-key\nANTHROPIC_API_KEY=sk-test-dummy\n", encoding="utf-8")

    substitutions = {"--host": "127.0.0.1", "--port": str(port), "--env-file": str(env_file)}
    args = list(documented[1:])
    for flag, value in substitutions.items():
        assert flag in args, f"README command is missing {flag}"
        args[args.index(flag) + 1] = value
    command = [sys.executable, "-m", "uvicorn", *args]

    # The only differences from the README command are the substituted values
    # (and running uvicorn via this interpreter's -m).
    assert len(command) - 2 == len(documented)
    diffs = [
        (doc, run)
        for doc, run in zip(documented[1:], command[3:])
        if doc != run
    ]
    expected_diffs = [
        (documented[documented.index(flag) + 1], value)
        for flag, value in substitutions.items()
        if documented[documented.index(flag) + 1] != value
    ]
    assert sorted(diffs) == sorted(expected_diffs)

    env = {
        key: os.environ[key]
        for key in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR")
        if key in os.environ
    }
    assert not any(key.startswith(("RAPHI_", "ANTHROPIC_")) for key in env)

    proc = subprocess.Popen(
        command,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        url = f"http://127.0.0.1:{port}/api/health"
        deadline = time.monotonic() + 90
        payload = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise AssertionError(f"server exited early with code {proc.returncode}")
            try:
                with urllib.request.urlopen(url, timeout=3) as resp:
                    if resp.status == 200:
                        payload = json.loads(resp.read().decode("utf-8"))
                        break
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            time.sleep(0.5)
        assert payload is not None, "server did not answer /api/health within 90 s"
        assert payload["providers"]["providers"]["anthropic"]["configured"] is True
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)
