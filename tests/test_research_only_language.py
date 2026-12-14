"""Research-only language policy (task B6).

RAPHI never emits trade calls, price levels or exit levels. These tests pin the
policy on every surface that used to emit them: the memo prompts, the output
guardrail, the memo endpoint, the memo export endpoint and the dashboard UI.
All tests are offline (fakes for market/SEC/model/LLM; Node for UI helpers).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "backend"))

os.environ.pop("SENTRY_DSN", None)
os.environ["RAPHI_API_KEY"] = "test-key"

import llm_guardrails  # noqa: E402
import raphi_server  # noqa: E402
from llm_guardrails import GuardrailContext, validate_and_repair_response  # noqa: E402

API_HEADERS = {
    "X-API-Key": "test-key",
    "X-User-Id": "unit-test-user",
    "X-Tenant-Id": "unit",
}

INDEX_HTML = ROOT / "backend" / "static" / "index.html"
MAIN_PY = ROOT / "backend" / "main.py"
NODE = shutil.which("node") or "/opt/homebrew/bin/node"

NEW_SECTIONS = ["Research Summary", "Key Evidence", "GNN / Peer Influence", "Risks", "Open Questions"]

# ── Policy ────────────────────────────────────────────────────────────
# Uppercase whole-word trade calls (case-sensitive, so "buyback", "holdings"
# and "hold up" are not matches) and price/exit-level phrases (any case).
_TRADE_CALL_RE = re.compile(r"\b(?:BUY|SELL|HOLD)\b")
_LEVEL_RE = re.compile(r"price[ -]target|target price|stop[ -]loss|stoploss", re.IGNORECASE)


def forbidden_tokens(text: str) -> list[str]:
    return _TRADE_CALL_RE.findall(text or "") + _LEVEL_RE.findall(text or "")


def test_policy_helper_matches_expected_tokens():
    assert forbidden_tokens("BUY SELL HOLD price target Price-Target target price stop-loss Stop Loss stoploss") == [
        "BUY", "SELL", "HOLD", "price target", "Price-Target", "target price", "stop-loss", "Stop Loss", "stoploss",
    ]
    assert forbidden_tokens("Buyback of $10B; holdings are stable and margins hold up.") == []


def _client() -> TestClient:
    try:
        return TestClient(raphi_server.app, client=("127.0.0.1", 50000))
    except TypeError:
        return TestClient(raphi_server.app)


# ── Memo prompts ──────────────────────────────────────────────────────
def _main_memo_prompt() -> str:
    # backend/main.py builds heavy singletons at import time, so the constant is
    # read from the file text instead of importing the module.
    m = re.search(r'^MEMO_PROMPT = """(.*?)"""', MAIN_PY.read_text(encoding="utf-8"), re.S | re.M)
    assert m, "MEMO_PROMPT constant not found in backend/main.py"
    return m.group(1)


@pytest.mark.parametrize("prompt_name", ["raphi_server", "main"])
def test_memo_prompts_are_research_only(prompt_name):
    prompt = raphi_server.MEMO_PROMPT if prompt_name == "raphi_server" else _main_memo_prompt()
    assert forbidden_tokens(prompt) == []
    for section in NEW_SECTIONS:
        assert section in prompt
    assert "Signal View: Positive" in prompt
    assert "Never fabricate numbers" in prompt
    assert "not investment advice" in prompt
    assert "Recommendation" not in prompt
    assert "Trade Plan" not in prompt


# ── Guardrails ────────────────────────────────────────────────────────
def test_required_memo_sections_are_research_sections():
    assert llm_guardrails.REQUIRED_MEMO_SECTIONS == NEW_SECTIONS


def test_repair_memo_schema_output_has_no_forbidden_tokens():
    report = llm_guardrails.GuardrailReport(valid=True, missing_sections=list(NEW_SECTIONS))
    repaired = llm_guardrails.repair_memo_schema("", report)
    for section in NEW_SECTIONS:
        assert f"### {section}" in repaired
    assert "Data gaps were not listed; treat the view as incomplete until they are checked." in repaired
    assert forbidden_tokens(repaired) == []


def test_guardrail_uncertainty_line_has_no_forbidden_tokens():
    report = llm_guardrails.GuardrailReport(valid=True)
    out = llm_guardrails.append_guardrail_section("Plain note.", report, GuardrailContext())
    assert "This view is uncertain; treat it as research context, not investment advice." in out
    assert forbidden_tokens(out) == []
    assert not llm_guardrails.has_risk_framing("set a stop-loss")


TRADE_TEXT = (
    "Recommendation: BUY with a price target of $900 and a stop-loss at $800. "
    "Analysts rate it a HOLD, upgraded to Sell. Buyback of $10B; holdings are stable."
)


def test_validate_and_repair_removes_trade_calls_and_levels():
    out, report = validate_and_repair_response(
        TRADE_TEXT, GuardrailContext(ticker="NVDA", allowed_tickers={"NVDA"})
    )
    assert forbidden_tokens(out) == []
    assert not re.search(r"upgraded to sell", out, re.IGNORECASE)
    assert "Buyback" in out
    assert "holdings" in out
    assert "[trade call withheld]" in out
    assert "[level withheld]" in out
    assert report.valid is False
    assert any("research-only policy" in r for r in report.repairs)


def test_enforce_research_only_keeps_ordinary_lowercase_words():
    text = "The buyback continues, holdings grew, and margins may hold up; a stop sign is not a level."
    out, repairs = llm_guardrails.enforce_research_only(text)
    assert out == text
    assert repairs == []


@pytest.mark.parametrize(
    "text,gone",
    [
        ("Analysts set a price target of $900 this week.", ["$900", "900"]),
        ("Place a stop-loss at $800.", ["$800", "800"]),
        ("STOP LOSS 20%.", ["20%", "20"]),
        ("Target price of $950 looks stretched.", ["$950", "950"]),
        ("A target price of $900-$950 is cited.", ["900", "950"]),
        ("The price target is $900 to $950 now.", ["900", "950"]),
        ("The street has a target price of 900-950.", ["900", "950"]),
        ("Brokers flag a $900 price target.", ["$900", "900"]),
        ("They hold a $900 target price on it.", ["$900", "900"]),
        ("price-target: 1,200.50", ["1,200.50", "1,200"]),
    ],
)
def test_level_phrases_consume_attached_amounts(text, gone):
    out, repairs = llm_guardrails.enforce_research_only(text)
    assert out.count("[level withheld]") == 1
    for fragment in gone:
        assert fragment not in out
    assert forbidden_tokens(out) == []
    assert repairs


def test_level_replacement_leaves_unrelated_numbers():
    out, _ = llm_guardrails.enforce_research_only(
        "Revenue grew 12% while the stop-loss at $800 was cited; margins were 40% in 2025."
    )
    assert out == "Revenue grew 12% while the [level withheld] was cited; margins were 40% in 2025."


@pytest.mark.parametrize(
    "text",
    [
        "Revenue grew 12% and buybacks were $10B.",
        "The buyback continues and holdings grew.",
        "Funds may hold shares through the quarter.",
    ],
)
def test_ordinary_text_with_numbers_is_unchanged(text):
    out, repairs = llm_guardrails.enforce_research_only(text)
    assert out == text
    assert repairs == []


def test_clean_research_text_passes_through_unchanged():
    clean = (
        "NVDA revenue grew in the latest 10-Q, but downside risk remains if data-center demand slows. "
        "Signal View: Neutral."
    )
    out, report = validate_and_repair_response(clean, GuardrailContext(ticker="NVDA", allowed_tickers={"NVDA"}))
    assert out == clean
    assert report.valid is True
    assert not any("research-only policy" in r for r in report.repairs)


# ── Memo endpoint ─────────────────────────────────────────────────────
class _FakeStream:
    def __init__(self, chunks):
        self.text_stream = list(chunks)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_anthropic_module(chunks):
    class _Messages:
        def stream(self, **kwargs):
            return _FakeStream(chunks)

    class _Anthropic:
        def __init__(self, api_key=None, **kwargs):
            self.messages = _Messages()

    return types.SimpleNamespace(Anthropic=_Anthropic)


class _FakeMarket:
    def stock_detail(self, ticker):
        return {"ticker": ticker, "price": 100.0, "pct": 1.0, "sector": "Technology", "industry": "Semiconductors"}

    def stock_news(self, ticker, limit=5):
        return [{"title": f"{ticker} reports quarterly results", "sentiment": "neutral"}]


class _FakeSEC:
    def ticker_filings(self, ticker, limit=6):
        return []

    def company_financials(self, ticker):
        return {}

    def company_financial_citations(self, ticker):
        return {}

    def cik_for_ticker(self, ticker):
        return "0001045810"


class _FakeMemory:
    def remember_interaction(self, **kwargs):
        return {"ok": True}


def test_memo_endpoint_withholds_model_trade_calls(monkeypatch):
    model_text = (
        "### Research Summary\nSignal View: Positive\n"
        "Recommendation: BUY NVDA with a price target of $900 and a stop-loss at $800.\n\n"
        "### Key Evidence\n- Buyback of $10B; holdings are stable.\n\n"
        "### GNN / Peer Influence\n- Peers mixed.\n\n"
        "### Risks\n- Downside risk if demand slows.\n\n"
        "### Open Questions\n- Check next 10-Q."
    )
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic_module([model_text]))
    monkeypatch.setattr(raphi_server, "_anthropic_api_key_for_scope", lambda scope: "sk-test")
    monkeypatch.setattr(raphi_server, "market", _FakeMarket())
    monkeypatch.setattr(raphi_server, "sec", _FakeSEC())
    monkeypatch.setattr(raphi_server, "memory", _FakeMemory())
    monkeypatch.setattr(raphi_server, "_portfolio_snapshot_for_scope", lambda scope: {"positions": []})
    monkeypatch.setattr(raphi_server, "_memory_context", lambda *a, **k: "")
    monkeypatch.setattr(raphi_server, "_allowed_ticker_context", lambda ticker, snap, user_scope="global": {ticker})
    monkeypatch.setattr(raphi_server, "_maybe_write_conviction", lambda **k: None)
    monkeypatch.setattr(raphi_server, "_apply_evidence_enforcement", lambda text, checks, required: (text, {"status": "pass"}))
    monkeypatch.setattr(raphi_server, "_apply_regulated_controls", lambda **k: (True, {}))
    monkeypatch.setattr(raphi_server, "assess_output", lambda *a, **k: {"high_risk": False, "findings": []})
    monkeypatch.setattr(raphi_server, "log_eval_run", lambda record: record)
    monkeypatch.setattr(raphi_server.anthropic_breaker, "allow", lambda: True)

    response = _client().post("/api/memo/NVDA", headers=API_HEADERS)

    assert response.status_code == 200
    body = response.text
    tokens = "".join(
        json.loads(line[len("data: "):])
        for block in body.split("\n\n")
        if block.startswith("event: token")
        for line in block.split("\n")
        if line.startswith("data: ")
    )
    assert "[trade call withheld]" in tokens
    assert "[level withheld]" in tokens
    assert "Buyback" in tokens
    assert forbidden_tokens(tokens) == []
    assert forbidden_tokens(body) == []


# ── Export endpoint ───────────────────────────────────────────────────
class _FakeGNN:
    def predict(self, ticker, universe):
        return {"ticker": ticker, "direction": "HOLD", "confidence": 54.8, "graph_nodes": 7, "graph_edges": 3}


def _patch_export_sources(monkeypatch):
    monkeypatch.setattr(raphi_server, "market", _FakeMarket())
    monkeypatch.setattr(raphi_server, "sec", _FakeSEC())
    monkeypatch.setattr(raphi_server, "gnn", _FakeGNN())
    monkeypatch.setattr(raphi_server, "_gnn_universe", lambda *a, **k: ["NVDA"])
    monkeypatch.setattr(raphi_server, "_load_signal_payload", lambda ticker: {"available": False, "ticker": ticker})
    monkeypatch.setattr(raphi_server, "_portfolio_snapshot_for_scope", lambda scope: {"total_value": 0, "var_95": 0, "sharpe": 0})


def test_memo_export_json_is_research_only(monkeypatch):
    _patch_export_sources(monkeypatch)

    response = _client().get("/api/memo/NVDA/export?format=json", headers=API_HEADERS)

    assert response.status_code == 200
    data = response.json()
    assert "recommendation" not in data
    assert data["signal_direction"] == "NEUTRAL"
    assert data["disclaimer"] == "Research context only; not investment advice."
    assert forbidden_tokens(json.dumps(data)) == []


def test_memo_export_markdown_is_research_only(monkeypatch):
    _patch_export_sources(monkeypatch)

    response = _client().get("/api/memo/NVDA/export", headers=API_HEADERS)

    assert response.status_code == 200
    assert "Model signal direction: NEUTRAL" in response.text
    assert "not investment advice" in response.text
    assert "Recommendation" not in response.text
    assert forbidden_tokens(response.text) == []


@pytest.mark.parametrize(
    "raw,expected",
    [("HOLD", "NEUTRAL"), ("LONG", "LONG"), ("SHORT", "SHORT"), (None, None), ("", None)],
)
def test_research_signal_direction_mapping(raw, expected):
    assert raphi_server._research_signal_direction(raw) == expected


# ── UI helpers (Node) ─────────────────────────────────────────────────
def _extract_function(source: str, name: str) -> str:
    start = source.find(f"function {name}(")
    assert start != -1, f"function {name} not found in index.html"
    i = source.index("{", source.index(")", start))
    depth = 0
    for j in range(i, len(source)):
        if source[j] == "{":
            depth += 1
        elif source[j] == "}":
            depth -= 1
            if depth == 0:
                return source[start:j + 1]
    raise AssertionError(f"unbalanced braces in {name}")


@pytest.fixture(scope="module")
def ui_results(tmp_path_factory):
    if not Path(NODE).exists():
        pytest.fail(f"node not found at {NODE}")
    source = INDEX_HTML.read_text(encoding="utf-8")
    js = "\n\n".join(_extract_function(source, n) for n in ("sigColor", "normalizeSignalDirection", "signalCountsLabel"))
    js += """
const inputs = ['BUY', 'SELL', 'HOLD', null, '', 'LONG', 'SHORT', 'NEUTRAL', 'buy', 'RISK-ON'];
const normalized = {};
for (const v of inputs) normalized[String(v)] = normalizeSignalDirection(v);
const colors = {};
for (const v of ['LONG', 'SHORT', 'NEUTRAL']) colors[v] = sigColor(v);
colors['null'] = sigColor(null);
const counts = signalCountsLabel([{direction:'LONG'},{direction:'LONG'},{direction:'SHORT'},{direction:'HOLD'}]);
const raw = signalCountsLabel([{direction:'BUY'},{direction:'SELL'},{direction:'SELL'}]);
const empty = signalCountsLabel([]);
process.stdout.write(JSON.stringify({ normalized, colors, counts, raw, empty }));
"""
    script = tmp_path_factory.mktemp("ui") / "ui.js"
    script.write_text(js, encoding="utf-8")
    proc = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_normalize_signal_direction(ui_results):
    n = ui_results["normalized"]
    assert n["BUY"] == "LONG"
    assert n["buy"] == "LONG"
    assert n["SELL"] == "SHORT"
    assert n["HOLD"] == "NEUTRAL"
    assert n["null"] == "NEUTRAL"
    assert n[""] == "NEUTRAL"
    assert n["LONG"] == "LONG"
    assert n["SHORT"] == "SHORT"
    assert n["NEUTRAL"] == "NEUTRAL"
    assert n["RISK-ON"] == "NEUTRAL"
    assert not set(n.values()) & {"BUY", "SELL", "HOLD"}


def test_sig_color_uses_research_directions(ui_results):
    c = ui_results["colors"]
    assert c["LONG"] == "var(--accent-teal)"
    assert c["SHORT"] == "var(--accent-red)"
    assert c["NEUTRAL"] == "var(--accent-warn)"
    assert c["null"] == "var(--text-muted)"
    sig_color_src = _extract_function(INDEX_HTML.read_text(encoding="utf-8"), "sigColor")
    assert forbidden_tokens(sig_color_src) == []


def test_signal_counts_label(ui_results):
    assert ui_results["counts"] == "2 long · 1 short"
    assert ui_results["raw"] == "1 long · 2 short"
    assert ui_results["empty"] == "0 long · 0 short"


def test_dashboard_sub_line_uses_signal_counts_label():
    source = INDEX_HTML.read_text(encoding="utf-8")
    assert "mcSigSub.textContent = signalCountsLabel(signals)" in source


def test_research_only_note_on_signals_and_stock_pages():
    source = INDEX_HTML.read_text(encoding="utf-8")
    note = "Model signals are research context, not investment advice."
    signals_page = source[source.index('<div id="page-signals"'):]
    signals_page = signals_page[:signals_page.index("<!-- PAGE:")]
    assert note in signals_page
    prediction_panel = source[source.index('<span class="card-title">RAPHI Prediction</span>'):]
    prediction_panel = prediction_panel[:prediction_panel.index('<span class="card-title">Company Context</span>')]
    assert note in prediction_panel


# ── UI static scan ────────────────────────────────────────────────────
# Each entry is an exact substring of the only lines allowed to match the policy:
INDEX_ALLOWLIST = {
    # nonTickerTerms stop-word list in extractTickerFromMessage: words that are
    # never treated as tickers. It is input parsing, never emitted text.
    "'A', 'AN', 'AND', 'AS', 'AT', 'BE', 'BUY', 'CALL', 'DO', 'FOR', 'GIVE', 'GO', 'HOLD',",
    "'I', 'IF', 'IN', 'IS', 'IT', 'ME', 'MY', 'NO', 'NOT', 'OF', 'ON', 'OR', 'SELL', 'SO',",
    # Portfolio table column for the user's own entered stop level (user data,
    # not a RAPHI recommendation).
    "<th>P&L</th><th>Stop Loss</th>",
}


def test_index_html_forbidden_tokens_only_on_allowlisted_lines():
    offenders = []
    used = set()
    for lineno, line in enumerate(INDEX_HTML.read_text(encoding="utf-8").splitlines(), 1):
        if not forbidden_tokens(line):
            continue
        hits = [entry for entry in INDEX_ALLOWLIST if entry in line]
        if hits:
            used.update(hits)
        else:
            offenders.append((lineno, line.strip()[:160]))
    assert not offenders, f"forbidden tokens outside the allowlist: {offenders}"
    assert used == INDEX_ALLOWLIST, f"stale allowlist entries: {INDEX_ALLOWLIST - used}"


def _stock_tab_renderer_source() -> str:
    source = INDEX_HTML.read_text(encoding="utf-8")
    start = source.index("async function renderStockTab(")
    end = min(
        i for i in (source.find("\nfunction ", start + 1), source.find("\nasync function ", start + 1)) if i != -1
    )
    return source[start:end]


def test_stock_prediction_renderer_has_no_target_tile():
    renderer = _stock_tab_renderer_source()
    assert "RAPHI Prediction" in renderer
    labels = re.findall(r'class="info-label">([^<]*)<', renderer)
    assert labels, "no info-label tiles found in renderStockTab"
    assert [label for label in labels if re.search(r"target", label, re.IGNORECASE)] == []
    assert forbidden_tokens(renderer) == []


# ── A2A agent card ────────────────────────────────────────────────────
_BUY_SELL_HOLD_RE = re.compile(r"buy\W*sell\W*hold", re.IGNORECASE)


def _assert_card_text_research_only(text: str):
    assert not _BUY_SELL_HOLD_RE.search(text)
    assert forbidden_tokens(text) == []
    assert not re.search(r"trade plan", text, re.IGNORECASE)


def test_agent_card_endpoint_is_research_only():
    # The /.well-known/ route is only mounted when RAPHI_LEGACY_A2A=1 (at import
    # time). Skip rather than fail when A2A routes are off by default.
    if os.environ.get("RAPHI_LEGACY_A2A", "0") not in ("1", "true", "yes", "on"):
        import pytest
        pytest.skip("RAPHI_LEGACY_A2A is off; /.well-known/ route not mounted")
    response = _client().get("/.well-known/agent-card.json")
    assert response.status_code == 200
    card = response.json()
    assert card.get("skills"), "agent card has no skills"
    _assert_card_text_research_only(json.dumps(card))


def test_agent_card_object_is_research_only():
    card = raphi_server._agent_card
    dumped = card.model_dump_json() if hasattr(card, "model_dump_json") else json.dumps(card, default=str)
    _assert_card_text_research_only(dumped)


# ── Standalone A2A server card (backend/a2a_server.py) ────────────────
A2A_SERVER_PY = ROOT / "backend" / "a2a_server.py"


def _a2a_server_card_source() -> str:
    # Importing a2a_server builds market/SEC/model singletons and the agent at
    # module level, so the skill and card definitions are read from the file
    # text: everything from the first AgentSkill through the AgentCard.
    text = A2A_SERVER_PY.read_text(encoding="utf-8")
    start = text.index("market_skill = AgentSkill(")
    end = text.index("# ── Server Wiring")
    return text[start:end]


def test_a2a_server_skills_are_research_only():
    source = _a2a_server_card_source()
    for skill_id in ("market_intel", "sec_research", "ml_signals", "portfolio_analysis", "investment_memo"):
        assert f'id="{skill_id}"' in source
    assert "agent_card = AgentCard(" in source
    literals = " ".join(re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', source))
    assert literals
    _assert_card_text_research_only(literals)
    assert not re.search(r"buy or sell", literals, re.IGNORECASE)
    assert "Research Memo" in literals
    assert "not investment advice" in literals
