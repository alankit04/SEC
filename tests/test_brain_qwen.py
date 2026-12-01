import json
import subprocess
import sys

import httpx
import pytest

import raphi.brain.qwen as qwen
from raphi.brain.interface import Brain, BrainError, BrainOutput
from raphi.brain.qwen import QwenBrain

KEY = "hf_SECRETKEY_should_never_leak_123"
ENDPOINT = "https://router.example.test/v1"


def _ok(content="Answer: done", finish="stop", **extra):
    msg = {"role": "assistant", "content": content}
    msg.update(extra.pop("message_extra", {}))
    body = {"choices": [{"index": 0, "message": msg, "finish_reason": finish}]}
    body.update(extra)
    return httpx.Response(200, json=body)


def _brain(handler, **kw):
    kw.setdefault("endpoint", ENDPOINT)
    kw.setdefault("api_key", KEY)
    return QwenBrain(transport=httpx.MockTransport(handler), **kw)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("RAPHI_QWEN_ENDPOINT", "RAPHI_QWEN_MODEL", "RAPHI_QWEN_API_KEY", "HF_TOKEN",
                "RAPHI_QWEN_TIMEOUT_S", "RAPHI_QWEN_MAX_RETRIES"):
        monkeypatch.delenv(var, raising=False)
    sleeps = []
    monkeypatch.setattr(qwen, "_sleep", sleeps.append)
    return sleeps


# 1. happy path
def test_happy_path_request_shape_and_stop_sequence():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return _ok("Thought: x\nAction: get_fact")

    b = _brain(handler)
    assert isinstance(b, Brain)
    assert b.descriptor == "hf/Qwen/Qwen3.8-Flash-Next"
    out = b.generate("the prompt", ["Observation:"], max_tokens=77, temperature=0.0)
    assert isinstance(out, BrainOutput)
    assert out.text == "Thought: x\nAction: get_fact"
    assert out.stop_reason == "stop_sequence"
    assert seen["url"] == ENDPOINT + "/chat/completions"
    assert seen["auth"] == f"Bearer {KEY}"
    body = seen["body"]
    assert body["model"] == "Qwen/Qwen3.8-Flash-Next"
    assert body["messages"] == [{"role": "user", "content": "the prompt"}]
    assert body["max_tokens"] == 77
    assert body["temperature"] == 0.0
    assert body["stop"] == ["Observation:"]
    assert body["stream"] is False


def test_more_than_four_stops_rejected():
    b = _brain(lambda r: _ok())
    with pytest.raises(BrainError):
        b.generate("p", ["a", "b", "c", "d", "e"])


# 2. finish_reason mapping
def test_finish_reason_mapping():
    b = _brain(lambda r: _ok("partial", finish="length"))
    assert b.generate("p", ["Observation:"]).stop_reason == "max_tokens"
    b = _brain(lambda r: _ok("done", finish="stop"))
    assert b.generate("p", []).stop_reason == "end"
    b = _brain(lambda r: _ok("done", finish="content_filter"))
    assert b.generate("p", ["Observation:"]).stop_reason == "end"


# 3. thinking stripped
def test_think_block_stripped_and_reasoning_content_ignored():
    b = _brain(lambda r: _ok("<think>secret chain</think>answer",
                             message_extra={"reasoning_content": "IGNORED reasoning"}))
    out = b.generate("p", ["Observation:"])
    assert out.text == "answer"
    assert "IGNORED" not in out.text


def test_unterminated_think_is_empty():
    b = _brain(lambda r: _ok("<think>still thinking when tokens ran out", finish="length"))
    out = b.generate("p", ["Observation:"])
    assert out.text == ""
    assert out.stop_reason == "max_tokens"


def test_null_content_returns_empty_text():
    b = _brain(lambda r: _ok(None, finish="stop"))
    out = b.generate("p", ["Observation:"])
    assert out.text == "" and out.stop_reason == "stop_sequence"


# 4. retries and errors
def test_429_then_200_retries_once(_clean_env):
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "3"}, json={"error": "slow down"})
        return _ok("Answer: ok")

    out = _brain(handler).generate("p", ["Observation:"])
    assert out.text == "Answer: ok"
    assert len(calls) == 2
    assert _clean_env == [3.0]


def test_retry_after_capped_and_default_backoff(_clean_env):
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(503, headers={"Retry-After": "999"})
        if len(calls) == 2:
            return httpx.Response(502)
        return _ok()

    _brain(handler).generate("p", [])
    assert _clean_env == [30.0, 2.0]


def test_503_three_times_raises(_clean_env):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, json={"error": {"message": "overloaded"}})

    with pytest.raises(BrainError) as ei:
        _brain(handler).generate("p", [])
    assert len(calls) == 3
    assert "503" in str(ei.value)
    assert _clean_env == [1.0, 2.0]


def test_401_mentions_gated_access_and_hides_key():
    def handler(request):
        return httpx.Response(401, json={"error": f"Invalid token {KEY}" + "x" * 1000})

    with pytest.raises(BrainError) as ei:
        _brain(handler).generate("p", [])
    msg = str(ei.value)
    assert "401" in msg
    assert "check RAPHI_QWEN_API_KEY and that your HF account has been granted access to " \
           "Qwen/Qwen3.8-Flash-Next" in msg
    assert KEY not in msg
    assert len(msg) < 600


def test_400_raises_immediately_without_retry():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, json={"error": {"message": "bad stop"}})

    with pytest.raises(BrainError) as ei:
        _brain(handler).generate("p", [])
    assert len(calls) == 1
    assert "400" in str(ei.value) and "bad stop" in str(ei.value)


def test_connect_error_becomes_brainerror(_clean_env):
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(BrainError) as ei:
        _brain(handler).generate("p", [])
    assert not isinstance(ei.value, httpx.HTTPError)
    assert type(ei.value) is BrainError
    assert len(_clean_env) == 2


def test_malformed_json_becomes_brainerror():
    b = _brain(lambda r: httpx.Response(200, content=b"not json"))
    with pytest.raises(BrainError):
        b.generate("p", [])
    b = _brain(lambda r: httpx.Response(200, json={"choices": []}))
    with pytest.raises(BrainError):
        b.generate("p", [])


# 5. construction validation
def test_missing_endpoint_raises():
    with pytest.raises(BrainError):
        QwenBrain(api_key=KEY)


def test_missing_key_raises(monkeypatch):
    monkeypatch.setenv("RAPHI_QWEN_ENDPOINT", ENDPOINT)
    with pytest.raises(BrainError) as ei:
        QwenBrain()
    assert str(ei.value) == "RAPHI_QWEN_API_KEY (or HF_TOKEN) is not set"


def test_hf_token_fallback(monkeypatch):
    monkeypatch.setenv("RAPHI_QWEN_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("HF_TOKEN", KEY)
    b = QwenBrain()
    assert KEY not in repr(b) and KEY not in b.descriptor


def test_http_non_localhost_rejected():
    with pytest.raises(BrainError):
        QwenBrain(endpoint="http://router.example.test/v1", api_key=KEY)


def test_localhost_http_without_key_allowed():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("Authorization")
        return _ok()

    b = QwenBrain(endpoint="http://localhost:8000/v1", transport=httpx.MockTransport(handler))
    b.generate("p", [])
    assert seen["auth"] is None
    QwenBrain(endpoint="http://127.0.0.1:8000/v1")


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("RAPHI_QWEN_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("RAPHI_QWEN_API_KEY", KEY)
    monkeypatch.setenv("RAPHI_QWEN_MODEL", "Qwen/Other")
    monkeypatch.setenv("RAPHI_QWEN_MAX_RETRIES", "0")
    b = QwenBrain()
    assert b.descriptor == "hf/Qwen/Other"
    assert b._max_retries == 0


# 6. client reuse
def test_single_client_reused(monkeypatch):
    constructed = []
    real_client = httpx.Client

    def counting_client(*a, **kw):
        constructed.append(1)
        return real_client(*a, **kw)

    monkeypatch.setattr(httpx, "Client", counting_client)
    b = _brain(lambda r: _ok())
    b.generate("p", [])
    b.generate("p", [])
    assert len(constructed) == 1


# 7. usage
def test_last_usage_populated():
    b = _brain(lambda r: _ok(usage={"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}))
    b.generate("p", [])
    assert b.last_usage == {"prompt_tokens": 11, "completion_tokens": 3}
    b = _brain(lambda r: _ok())
    b.generate("p", [])
    assert b.last_usage is None


# 8. import boundary + factory
def test_import_loads_no_model_runtime_or_http_stack():
    code = (
        "import importlib, sys\n"
        "import raphi.brain.qwen as q\n"
        "importlib.reload(q)\n"
        "bad = [m for m in ('transformers','torch','huggingface_hub','vllm','llama_cpp','httpx','anthropic')"
        " if m in sys.modules]\n"
        "assert not bad, bad\n"
        "q.QwenBrain(endpoint='http://localhost:9/v1')\n"
        "assert 'httpx' in sys.modules\n"
        "assert not [m for m in ('transformers','torch','huggingface_hub') if m in sys.modules]\n"
        "print('OK')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert "OK" in res.stdout


def test_factory_returns_qwen(monkeypatch):
    from raphi.brain.factory import get_brain
    monkeypatch.setenv("RAPHI_BRAIN", "qwen")
    monkeypatch.setenv("RAPHI_QWEN_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("RAPHI_QWEN_API_KEY", KEY)
    # Compare against the module's current class: other tests importlib.reload this module.
    b = get_brain()
    assert isinstance(b, qwen.QwenBrain)
    assert isinstance(get_brain("qwen"), qwen.QwenBrain)


# 9. --ping CLI
def test_ping_cli_success(monkeypatch, capsys):
    monkeypatch.setenv("RAPHI_QWEN_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("RAPHI_QWEN_API_KEY", KEY)
    transport = httpx.MockTransport(lambda r: _ok("ready", usage={"prompt_tokens": 9, "completion_tokens": 1}))
    real = qwen.QwenBrain
    monkeypatch.setattr(qwen, "QwenBrain", lambda: real(transport=transport))
    rc = qwen.main(["--ping"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "ready" in out
    assert "hf/Qwen/Qwen3.8-Flash-Next" in out
    assert KEY not in out


def test_ping_cli_brainerror_exits_2(monkeypatch, capsys):
    monkeypatch.setenv("RAPHI_QWEN_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("RAPHI_QWEN_API_KEY", KEY)
    transport = httpx.MockTransport(lambda r: httpx.Response(403, json={"error": "gated"}))
    real = qwen.QwenBrain
    monkeypatch.setattr(qwen, "QwenBrain", lambda: real(transport=transport))
    rc = qwen.main(["--ping"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "granted access" in captured.err
    assert KEY not in captured.err + captured.out
