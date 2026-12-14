"""Ask page rendering: the REAL renderAgenticResult (and the helpers it relies on)
are extracted from backend/static/index.html and executed in Node, so the tests
exercise the shipped UI code rather than a copy of it."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

INDEX_HTML = Path(__file__).resolve().parents[1] / "backend" / "static" / "index.html"
NODE = shutil.which("node") or "/opt/homebrew/bin/node"

_RENDER_FUNCTIONS = (
    "escapeHtml",
    "fmt$",
    "normalizeSignalDirection",
    "inlineMarkdown",
    "renderMarkdownTable",
    "extractMetricStrip",
    "renderProfessionalResponse",
    "renderAgenticResult",
    "renderSecSearchResults",
    "renderSecFilingData",
    "renderSignalCard",
)

XSS_IMG = "<img src=x onerror=alert(1)>"
XSS_SCRIPT = "<script>alert(1)</script>"


def _extract_function(source: str, name: str) -> str:
    """Return the full source of `function <name>(...) {...}` by brace matching,
    skipping braces inside string/template literals, regex literals and comments."""
    for prefix in (f"async function {name}(", f"function {name}("):
        start = source.find(prefix)
        if start != -1:
            break
    else:
        raise AssertionError(f"function {name} not found in index.html")
    # Opening brace of the body: first '{' after the parameter list closes.
    i = start + len(prefix)
    depth_paren = 1
    while depth_paren:
        ch = source[i]
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        i += 1
    i = source.index("{", i)

    depth = 0
    n = len(source)
    stack = []  # template-literal nesting: records brace depth at each ${
    in_template = False
    prev_significant = "{"
    while i < n:
        ch = source[i]
        if in_template:
            if ch == "\\":
                i += 2
                continue
            if ch == "`":
                in_template = False
                prev_significant = "`"
            elif ch == "$" and i + 1 < n and source[i + 1] == "{":
                stack.append(depth)
                depth += 1
                in_template = False
                i += 2
                prev_significant = "{"
                continue
            i += 1
            continue
        if ch in "\"'":
            j = i + 1
            while source[j] != ch:
                j += 2 if source[j] == "\\" else 1
            i = j + 1
            prev_significant = ch
            continue
        if ch == "`":
            in_template = True
            i += 1
            continue
        if source.startswith("//", i):
            i = source.index("\n", i)
            continue
        if source.startswith("/*", i):
            i = source.index("*/", i) + 2
            continue
        if ch == "/" and prev_significant in "(,=:[!&|?{};+-*%<>~^\n" :
            # regex literal
            j = i + 1
            in_class = False
            while True:
                c = source[j]
                if c == "\\":
                    j += 2
                    continue
                if c == "[":
                    in_class = True
                elif c == "]":
                    in_class = False
                elif c == "/" and not in_class:
                    break
                j += 1
            j += 1
            while j < n and source[j].isalpha():
                j += 1
            i = j
            prev_significant = "/"
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if stack and depth == stack[-1] + 0:
                stack.pop()
                in_template = True
                i += 1
                continue
            if depth == 0:
                return source[start : i + 1]
        if not ch.isspace():
            prev_significant = ch
        i += 1
    raise AssertionError(f"unbalanced braces extracting {name}")


@pytest.fixture(scope="module")
def html_source() -> str:
    return INDEX_HTML.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def render_js(html_source) -> str:
    return "\n\n".join(_extract_function(html_source, n) for n in _RENDER_FUNCTIONS)


def _render(render_js: str, payload, tmp_path) -> str:
    script = (
        render_js
        + "\n\nconst chunks = [];\n"
        "process.stdin.on('data', c => chunks.push(c));\n"
        "process.stdin.on('end', () => {\n"
        "  const payload = JSON.parse(Buffer.concat(chunks).toString('utf8'));\n"
        "  process.stdout.write(JSON.stringify({ html: renderAgenticResult(payload) }));\n"
        "});\n"
    )
    script_path = tmp_path / "render.js"
    script_path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [NODE, str(script_path)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)["html"]


def _render_api_surfaces(render_js: str, payload, tmp_path) -> dict:
    script = (
        render_js
        + "\n\nconst chunks = [];\n"
        "process.stdin.on('data', c => chunks.push(c));\n"
        "process.stdin.on('end', () => {\n"
        "  const payload = JSON.parse(Buffer.concat(chunks).toString('utf8'));\n"
        "  process.stdout.write(JSON.stringify({\n"
        "    search: renderSecSearchResults(payload.companies),\n"
        "    filing: renderSecFilingData(payload.filing),\n"
        "    signal: renderSignalCard(payload.signal),\n"
        "    zero: escapeHtml(0)\n"
        "  }));\n"
        "});\n"
    )
    script_path = tmp_path / "render_api_surfaces.js"
    script_path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [NODE, str(script_path)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _uncertain_payload(final_answer="The evidence is inconclusive."):
    return {
        "run_id": "run-123",
        "iteration": 6,
        "brain_descriptor": "claude-test",
        "final_answer": final_answer,
        "outcome": {
            "status": "UNCERTAIN",
            "reason": "iteration_cap",
            "survivors": ["H1", "H2"],
            "eliminated": [],
            "withheld_answer": None,
        },
        "hypotheses": [
            {"id": "H1", "claim": "Revenue decline is material", "status": "ACTIVE",
             "supporting_ev": ["ev_1"], "contradicting_ev": []},
            {"id": "H2", "claim": "Decline is mitigated", "status": "ELIMINATED",
             "supporting_ev": [], "contradicting_ev": ["ev_1"]},
        ],
        "observations": {"ev_1": "10-K risk factor text " + "x" * 900},
        "uncertainty_flags": ["uncertain:iteration_cap"],
        "output_guardrail": {"valid": True, "repairs": [], "warnings": ["missing section: risks"],
                             "missing_sections": [], "unknown_tickers": []},
    }


def test_uncertain_banner_and_hypotheses(render_js, tmp_path):
    html = _render(render_js, _uncertain_payload(), tmp_path)
    assert 'role="alert"' in html
    assert "msg-uncertain" in html
    assert "Not settled" in html
    assert "iteration_cap" not in html
    for hid, status in (("H1", "ACTIVE"), ("H2", "ELIMINATED")):
        assert hid in html
        assert status in html
    assert "<details" in html
    assert "ev_1" in html
    assert "x" * 601 not in html  # observation truncated to 600 chars
    assert "run-123" in html and "claude-test" in html
    assert "missing section: risks" in html


def test_uncertain_banner_present_with_empty_answer(render_js, tmp_path):
    html = _render(render_js, _uncertain_payload(final_answer=""), tmp_path)
    assert 'role="alert"' in html
    assert "msg-uncertain" in html
    assert "Not settled" in html


def test_concluded_label(render_js, tmp_path):
    payload = {
        "final_answer": "The decline is material.",
        "outcome": {"status": "CONCLUDED", "reason": "lone_survivor",
                    "survivors": ["H1"], "eliminated": ["H2"], "withheld_answer": None},
    }
    html = _render(render_js, payload, tmp_path)
    assert "CONCLUDED" in html
    assert "msg-uncertain" not in html
    assert "The decline is material." in html


def test_no_outcome_renders_answer_only(render_js, tmp_path):
    html = _render(render_js, {"final_answer": "Hello"}, tmp_path)
    assert "Hello" in html
    assert "UNCERTAIN" not in html
    assert "CONCLUDED" not in html


def test_server_strings_are_escaped(render_js, tmp_path):
    payload = {
        "final_answer": XSS_IMG + " " + XSS_SCRIPT,
        "outcome": {"status": "UNCERTAIN", "reason": XSS_SCRIPT},
        "hypotheses": [{"id": XSS_IMG, "claim": XSS_SCRIPT, "status": XSS_IMG}],
        "observations": {"ev_1": XSS_IMG, XSS_SCRIPT: XSS_SCRIPT},
        "run_id": XSS_IMG,
        "brain_descriptor": XSS_SCRIPT,
        "output_guardrail": {"warnings": [XSS_IMG]},
    }
    html = _render(render_js, payload, tmp_path)
    assert "<img" not in html.lower()
    assert "<script" not in html.lower()
    assert "&lt;" in html


@pytest.mark.parametrize(
    "payload",
    [None, {}, {"hypotheses": "x", "observations": 5},
     {"outcome": "bad", "hypotheses": [None, 3, "x"], "final_answer": 42,
      "output_guardrail": {"warnings": "nope"}}],
)
def test_partial_payloads_do_not_throw(render_js, tmp_path, payload):
    html = _render(render_js, payload, tmp_path)
    assert isinstance(html, str)


def test_send_chat_calls_agentic_query(html_source):
    send_chat = _extract_function(html_source, "sendChat")
    assert "/api/agentic/query" in send_chat
    assert "/api/chat" not in send_chat
    assert "getReader" not in send_chat
    assert "ticker" not in send_chat.split("JSON.stringify(", 1)[1].split(")", 1)[0]
    assert "clearInterval" in send_chat


def _sourced_payload(url="https://www.sec.gov/Archives/edgar/data/1/2/duk.htm"):
    p = _uncertain_payload()
    p["evidence_sources"] = {"ev_1": [{"label": "DUK 10-K filed 2026-02-26", "url": url}],
                             "ev_9": [{"label": "unused", "url": "https://example.com/unused"}]}
    return p


def test_evidence_used_by_the_conclusion_links_to_its_source(render_js, tmp_path):
    html = _render(render_js, _sourced_payload(), tmp_path)
    assert 'href="https://www.sec.gov/Archives/edgar/data/1/2/duk.htm"' in html
    assert "DUK 10-K filed 2026-02-26" in html and 'rel="noopener noreferrer"' in html
    assert "example.com/unused" not in html   # fetched but not used


@pytest.mark.parametrize("url", ["javascript:alert(1)", "http://x.test/", 'data:text/html,x', ""])
def test_unsafe_source_links_are_not_rendered(render_js, tmp_path, url):
    assert "agentic-sources" not in _render(render_js, _sourced_payload(url), tmp_path)


def test_source_labels_and_urls_are_escaped(render_js, tmp_path):
    p = _sourced_payload('https://x.test/"onmouseover="alert(1)')
    p["evidence_sources"]["ev_1"][0]["label"] = XSS_IMG
    html = _render(render_js, p, tmp_path)
    assert XSS_IMG not in html and '"onmouseover="' not in html


def test_sec_search_filing_and_signal_api_data_are_escaped(render_js, tmp_path):
    payload = {
        "companies": [{
            "ticker": '" onfocus="alert(1)',
            "name": XSS_IMG,
            "sic_description": XSS_SCRIPT,
        }],
        "filing": {
            "filings": [{
                "form_type": XSS_IMG,
                "filed_at": XSS_SCRIPT,
                "description": XSS_IMG,
            }],
            "financials": {
                "revenues": [{"period": XSS_SCRIPT, "value": XSS_IMG}],
            },
        },
        "signal": {"ticker": XSS_IMG, "thesis": XSS_SCRIPT},
    }

    rendered = _render_api_surfaces(render_js, payload, tmp_path)
    combined_html = "\n".join(rendered.values())

    assert "<img" not in combined_html.lower()
    assert "<script" not in combined_html.lower()
    assert 'onfocus="alert(1)' not in rendered["search"].lower()
    assert "onclick=" not in rendered["search"].lower()
    assert "data-sec-ticker=" in rendered["search"]
    assert "width:NaN%" not in rendered["filing"]
    assert "background:url(" not in rendered["filing"].lower()
    assert rendered["zero"] == "0"


def test_reasoning_is_collapsed_and_the_answer_comes_first(render_js, tmp_path):
    html = _render(render_js, _sourced_payload(), tmp_path)
    head, _, reasoning = html.partition('<details class="agentic-observations agentic-reasoning">')
    assert "How RAPHI reasoned" in reasoning and "<details" not in head and " open>" not in html
    assert "The evidence is inconclusive." in head and "DUK 10-K filed" in head
    for hidden in ("Revenue decline is material", "10-K risk factor text", "run-123"):
        assert hidden in reasoning and hidden not in head


def test_the_uncertain_banner_never_shows_an_internal_reason(render_js, tmp_path):
    html = _render(render_js, _uncertain_payload(), tmp_path)
    assert "iteration_cap" not in html and "Not settled" in html


def test_a_weighed_answer_is_not_labelled_as_settled(render_js, tmp_path):
    p = _uncertain_payload("The evidence supports more than one point.")
    p["outcome"] = {"status": "CONCLUDED", "reason": "weighed_mixed", "basis": "weighed_mixed"}
    html = _render(render_js, p, tmp_path)
    assert "Weighed: evidence is mixed" in html and ">CONCLUDED<" not in html and "weighed_mixed" not in html


def _web_payload():
    p = _uncertain_payload()
    p["observations"] = {"ev_1": "[web_research | focus: x] " + "w" * 900, "ev_2": "market data"}
    p["evidence_sources"] = {
        "ev_1": [{"label": "Reuters, 2026-11-20", "url": "https://www.reuters.com/a", "publisher": "Reuters",
                  "published": "2026-11-20", "tier": 2}],
        "ev_2": [{"label": "DUK on Yahoo Finance", "url": "https://finance.yahoo.com/quote/DUK"}]}
    p["evidence_status"] = {"ev_1": {"status": "ok", "not_used": [
        {"source": "www.reddit.com", "reason": "not a trusted source"}, {"source": XSS_IMG, "reason": XSS_SCRIPT}]}}
    return p


def test_web_sources_show_publisher_date_and_tier(render_js, tmp_path):
    head = _render(render_js, _web_payload(), tmp_path).split("How RAPHI reasoned")[0]
    for part in ("Reuters, 2026-11-20", "Tier 2", 'href="https://www.reuters.com/a"'):
        assert part in head


def test_evidence_lists_everything_retrieved_including_unused(render_js, tmp_path):
    html = _render(render_js, _web_payload(), tmp_path)
    reasoning = html.split("How RAPHI reasoned")[1]
    for part in ("w" * 900, "market data", "finance.yahoo.com/quote/DUK", "www.reddit.com", "not a trusted source"):
        assert part in reasoning
    assert XSS_IMG not in html and XSS_SCRIPT not in html
