"""Clerk puts short-lived sign-in tokens in the address when a provider sends the user
back (`?__clerk_handshake=...`). The server's access log must never record them."""
import logging
import sys

import backend.raphi_server as srv

ACCESS_FMT = '%s - "%s %s HTTP/%s" %d'
TOKEN = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1c2VyXzEifQ.c2lnbmF0dXJl"


def _access_record(path: str) -> logging.LogRecord:
    # The shape uvicorn's access logger emits.
    return logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, ACCESS_FMT,
                             ("127.0.0.1:5000", "GET", path, "1.1", 200), None)


def _redacted(path: str) -> str:
    record = _access_record(path)
    assert srv.ClerkTokenLogFilter().filter(record) is True   # never drops the line
    return record.getMessage()


def test_handshake_token_is_redacted():
    line = _redacted(f"/?__clerk_handshake={TOKEN}")
    assert TOKEN not in line
    assert "__clerk_handshake=[redacted]" in line
    assert '"GET /?__clerk_handshake=[redacted] HTTP/1.1" 200' in line


def test_every_clerk_value_is_redacted_and_other_params_kept():
    line = _redacted(f"/sign-in?a=1&__clerk_db_jwt={TOKEN}&__session={TOKEN}&__clerk_ticket=t1&b=2")
    assert TOKEN not in line and "t1" not in line
    assert "a=1" in line and "b=2" in line
    for name in ("__clerk_db_jwt", "__session", "__clerk_ticket"):
        assert f"{name}=[redacted]" in line


def test_lines_without_tokens_are_unchanged():
    assert _redacted("/api/auth/me") == '127.0.0.1:5000 - "GET /api/auth/me HTTP/1.1" 200'


def test_tokens_in_a_plain_message_are_redacted_too():
    record = logging.LogRecord("uvicorn.error", logging.WARNING, __file__, 1,
                               f"bad request /?__clerk_handshake={TOKEN}", None, None)
    srv.ClerkTokenLogFilter().filter(record)
    assert TOKEN not in record.getMessage()


def test_filter_is_installed_on_the_server_loggers():
    for name in ("uvicorn.access", "uvicorn.error"):
        assert any(isinstance(f, srv.ClerkTokenLogFilter) for f in logging.getLogger(name).filters), name


def test_installed_filter_redacts_what_reaches_a_handler():
    seen: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            seen.append(self.format(record))

    log = logging.getLogger("uvicorn.access")
    handler = Capture()
    old_level, log.level = log.level, logging.INFO
    log.addHandler(handler)
    try:
        log.info(ACCESS_FMT, "127.0.0.1:5000", "GET", f"/?__clerk_handshake={TOKEN}", "1.1", 200)
    finally:
        log.removeHandler(handler)
        log.level = old_level
    assert seen and TOKEN not in seen[0] and "[redacted]" in seen[0]
