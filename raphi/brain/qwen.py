"""Concrete brain: Qwen served over a hosted OpenAI-compatible chat-completions
API (Hugging Face router, a dedicated HF Inference Endpoint, or any vLLM/TGI
server whose base URL ends in /v1).

The model is NEVER downloaded or run locally: this module imports no model
runtime (no transformers/torch/huggingface_hub/vllm/llama_cpp) and writes no
files. httpx is imported inside __init__ so merely importing this module loads
no HTTP stack. Every transport/HTTP/JSON failure is re-raised as BrainError —
no httpx type crosses the boundary. The API key is never logged, repr'd, or
included in any message or descriptor.
"""
from __future__ import annotations

import os
import re
import sys
import time
from urllib.parse import urlparse

from raphi.brain.interface import BrainError, BrainOutput

DEFAULT_MODEL = "Qwen/Qwen3.8-Flash-Next"
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_MAX_RETRIES = 2
MAX_STOPS = 4                 # OpenAI-compatible APIs accept at most 4 stop strings
RETRY_AFTER_CAP_S = 30.0
ERROR_SNIPPET_CHARS = 300
_LOCAL_HOSTS = {"localhost", "127.0.0.1"}
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _sleep(seconds: float) -> None:
    """Indirection so tests can skip real backoff waits."""
    time.sleep(seconds)


def _strip_thinking(text: str) -> str:
    """Remove reasoning-model thinking from the visible answer.

    - closed `<think>...</think>` blocks are removed;
    - an unterminated leading `<think>` (thinking ran to the end) → "";
    - a stray `</think>` with no opener (template put `<think>` in the prompt)
      keeps only what follows it.
    """
    if "<think>" not in text and "</think>" not in text:
        return text
    out = _THINK_BLOCK.sub("", text)
    if out.lstrip().startswith("<think>"):
        return ""
    if "</think>" in out:
        out = out.rsplit("</think>", 1)[1]
    return out.lstrip()


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise BrainError(f"{name} must be a number, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise BrainError(f"{name} must be an integer, got {raw!r}") from exc


class QwenBrain:
    def __init__(self, endpoint: str | None = None, model: str | None = None,
                 api_key: str | None = None, timeout_s: float | None = None,
                 max_retries: int | None = None, transport=None):
        """`transport` exists for tests only (an httpx.MockTransport); leave None."""
        endpoint = (endpoint if endpoint is not None
                    else os.environ.get("RAPHI_QWEN_ENDPOINT", "")).strip().rstrip("/")
        if not endpoint:
            raise BrainError("RAPHI_QWEN_ENDPOINT is not set (OpenAI-compatible base URL ending in /v1)")
        parsed = urlparse(endpoint)
        host = (parsed.hostname or "").lower()
        is_local = host in _LOCAL_HOSTS
        if parsed.scheme not in ("http", "https") or not host:
            raise BrainError(f"RAPHI_QWEN_ENDPOINT is not a valid URL: {endpoint!r}")
        if parsed.scheme != "https" and not is_local:
            raise BrainError("RAPHI_QWEN_ENDPOINT must use https:// (plain http is only allowed for localhost/127.0.0.1)")
        if not parsed.path.endswith("/v1"):
            raise BrainError(f"RAPHI_QWEN_ENDPOINT must end in /v1, got {endpoint!r}")
        self._endpoint = endpoint

        self._model = (model or os.environ.get("RAPHI_QWEN_MODEL", "").strip() or DEFAULT_MODEL)
        self.descriptor = f"hf/{self._model}"

        key = api_key if api_key is not None else (
            os.environ.get("RAPHI_QWEN_API_KEY", "").strip() or os.environ.get("HF_TOKEN", "").strip())
        if not key and not is_local:
            raise BrainError("RAPHI_QWEN_API_KEY (or HF_TOKEN) is not set")
        self._api_key = key or ""

        self._timeout_s = float(timeout_s) if timeout_s is not None else _env_float(
            "RAPHI_QWEN_TIMEOUT_S", DEFAULT_TIMEOUT_S)
        self._max_retries = int(max_retries) if max_retries is not None else _env_int(
            "RAPHI_QWEN_MAX_RETRIES", DEFAULT_MAX_RETRIES)
        if self._max_retries < 0:
            raise BrainError("RAPHI_QWEN_MAX_RETRIES must be >= 0")
        self.last_usage: dict | None = None

        import httpx   # lazy: the HTTP stack only loads when a QwenBrain is built
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        kwargs = {"headers": headers, "timeout": httpx.Timeout(self._timeout_s)}
        if transport is not None:
            kwargs["transport"] = transport
        self._client = httpx.Client(**kwargs)   # ONE client per brain: connection reuse

    def __repr__(self) -> str:   # never expose the key
        return f"QwenBrain(descriptor={self.descriptor!r}, endpoint={self._endpoint!r})"

    def _redact(self, text: str) -> str:
        if self._api_key and self._api_key in text:
            text = text.replace(self._api_key, "***")
        return text

    def _server_error_message(self, resp) -> str:
        msg = ""
        try:
            body = resp.json()
            err = body.get("error") if isinstance(body, dict) else None
            if isinstance(err, dict):
                msg = str(err.get("message") or err)
            elif err:
                msg = str(err)
            elif isinstance(body, dict) and body.get("message"):
                msg = str(body["message"])
            else:
                msg = str(body)
        except Exception:
            try:
                msg = resp.text
            except Exception:
                msg = ""
        return self._redact(msg.strip())[:ERROR_SNIPPET_CHARS]

    @staticmethod
    def _retry_delay(resp, attempt: int) -> float:
        delay = float(2 ** attempt)   # 1s, 2s, ...
        if resp is not None:
            raw = (resp.headers.get("Retry-After") or "").strip()
            try:
                delay = float(raw)
            except ValueError:
                pass
        return max(0.0, min(delay, RETRY_AFTER_CAP_S))

    def generate(self, prompt: str, stops: list[str], *,
                 max_tokens: int = 1024, temperature: float = 0.0) -> BrainOutput:
        stops = list(stops or [])
        if len(stops) > MAX_STOPS:
            raise BrainError(f"at most {MAX_STOPS} stop sequences are supported, got {len(stops)}")
        import httpx

        body = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if stops:
            body["stop"] = stops
        url = f"{self._endpoint}/chat/completions"
        self.last_usage = None

        attempt = 0
        while True:
            resp = None
            try:
                resp = self._client.post(url, json=body)
            except (httpx.ConnectError, httpx.TimeoutException) as exc:
                if attempt < self._max_retries:
                    _sleep(self._retry_delay(None, attempt))
                    attempt += 1
                    continue
                raise BrainError(self._redact(
                    f"Qwen endpoint unreachable after {attempt + 1} attempt(s): "
                    f"{type(exc).__name__}: {exc}")) from exc
            except httpx.HTTPError as exc:
                raise BrainError(self._redact(f"Qwen request failed: {type(exc).__name__}: {exc}")) from exc

            status = resp.status_code
            if status == 429 or status >= 500:
                if attempt < self._max_retries:
                    _sleep(self._retry_delay(resp, attempt))
                    attempt += 1
                    continue
                raise BrainError(f"Qwen endpoint returned HTTP {status} after {attempt + 1} attempt(s): "
                                 f"{self._server_error_message(resp)}")
            if status in (401, 403):
                raise BrainError(f"Qwen endpoint returned HTTP {status}: check RAPHI_QWEN_API_KEY and that "
                                 f"your HF account has been granted access to {self._model}. "
                                 f"Server said: {self._server_error_message(resp)}")
            if status >= 400:
                raise BrainError(f"Qwen endpoint returned HTTP {status}: {self._server_error_message(resp)}")
            break

        try:
            data = resp.json()
            choice = data["choices"][0]
            message = choice.get("message") or {}
            content = message.get("content")   # reasoning_content deliberately ignored
            finish = choice.get("finish_reason")
        except Exception as exc:
            raise BrainError(f"malformed response from Qwen endpoint: {type(exc).__name__}") from exc
        if content is not None and not isinstance(content, str):
            raise BrainError("malformed response from Qwen endpoint: message.content is not a string")

        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            self.last_usage = {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }

        text = _strip_thinking(content or "")
        if finish == "stop":
            reason = "stop_sequence" if stops else "end"
        elif finish == "length":
            reason = "max_tokens"
        else:
            reason = "end"
        report = None
        if self.last_usage:
            report = {"input_tokens": self.last_usage["prompt_tokens"] or 0,
                      "output_tokens": self.last_usage["completion_tokens"] or 0,
                      "cache_read_tokens": 0, "cache_write_tokens": 0}
        return BrainOutput(text=text, stop_reason=reason, usage=report)


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="python -m raphi.brain.qwen",
                                     description="Connectivity check for the hosted Qwen brain.")
    parser.add_argument("--ping", action="store_true", help="send a one-word test prompt")
    args = parser.parse_args(argv)
    if not args.ping:
        parser.print_help()
        return 2
    try:
        brain = QwenBrain()
        t0 = time.monotonic()
        out = brain.generate("Reply with the single word: ready", [], max_tokens=16)
        elapsed = time.monotonic() - t0
    except BrainError as exc:
        print(f"BrainError: {exc}", file=sys.stderr)
        return 2
    print(f"descriptor: {brain.descriptor}")
    print(f"elapsed_s: {elapsed:.2f}")
    print(f"stop_reason: {out.stop_reason}")
    print(f"reply: {out.text}")
    print(f"usage: {brain.last_usage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
