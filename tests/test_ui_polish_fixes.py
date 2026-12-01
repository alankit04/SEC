"""Three UI fixes, tested against the REAL functions in backend/static/index.html
(extracted and executed in Node with a minimal fake DOM).

1. Stock page with no ticker: "Add to portfolio" and "Generate memo" are disabled
   until a ticker is loaded.
2. Expired or invalid session: the user is sent back to sign-in (token cleared,
   page reloaded once, landing screen says why) instead of an app full of 401s.
3. Portfolio with no holdings: every metric card shows "—" with no change line,
   never "$0" / "0.00%" / Sharpe "0.00".
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

from tests.test_ask_page_render import _extract_function

INDEX_HTML = Path(__file__).resolve().parents[1] / "backend" / "static" / "index.html"
SOURCE = INDEX_HTML.read_text()
NODE = shutil.which("node") or "/opt/homebrew/bin/node"

FAKE_DOM = r"""
const elements = {};
function el(id) {
  if (!elements[id]) elements[id] = {id, disabled: false, textContent: '', style: {}, attrs: {},
    setAttribute(k, v) { this.attrs[k] = v; }, removeAttribute(k) { delete this.attrs[k]; }};
  return elements[id];
}
const document = {getElementById: id => el(id)};
const store = () => { const m = {}; return {getItem: k => (k in m ? m[k] : null),
  setItem: (k, v) => { m[k] = String(v); }, removeItem: k => { delete m[k]; }, _m: m}; };
const localStorage = store(); const sessionStorage = store();
let reloads = 0; const location = {reload: () => { reloads += 1; }};
let liveStopped = 0; function stopLiveInterval() { liveStopped += 1; }
"""


def _node(functions, body):
    code = FAKE_DOM + "\n".join(_extract_function(SOURCE, f) for f in functions) + "\n" + body
    result = subprocess.run([NODE, "-e", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


# ── 1. stock actions need a ticker ───────────────────────────────────────────

def test_stock_action_buttons_start_disabled_in_the_markup():
    for label, btn_id in (("Add to portfolio", "stockAddBtn"), ("Generate memo", "stockMemoBtn")):
        tag = re.search(rf'<button[^>]*id="{btn_id}"[^>]*>{label}</button>', SOURCE)
        assert tag, f"{btn_id} missing"
        assert " disabled" in tag.group(0)


def test_loading_a_ticker_enables_the_stock_actions_and_clearing_disables_them():
    out = _node(["syncStockActions", "setCurrentStockTicker"], """
      let currentStockTicker = '';
      setCurrentStockTicker('AAPL');
      const on = [el('stockAddBtn').disabled, el('stockMemoBtn').disabled, currentStockTicker];
      setCurrentStockTicker('');
      const off = [el('stockAddBtn').disabled, el('stockMemoBtn').disabled];
      console.log(JSON.stringify({on, off}));
    """)
    assert out == {"on": [False, False, "AAPL"], "off": [True, True]}


def test_the_ticker_is_only_set_through_the_setter():
    direct = re.findall(r"\bcurrentStockTicker\s*=(?!=)", SOURCE)
    # the declaration and the single assignment inside setCurrentStockTicker
    assert len(direct) == 2, direct


# ── 2. expired session goes back to sign-in ──────────────────────────────────

def test_an_expired_session_clears_the_token_and_reloads_once():
    out = _node(["handleExpiredSession"], """
      let _sessionExpiredHandled = false;
      localStorage.setItem('raphi_session_token', 'old'); localStorage.setItem('raphi_user', 'a@b.co');
      handleExpiredSession(); handleExpiredSession(); handleExpiredSession();
      console.log(JSON.stringify({token: localStorage.getItem('raphi_session_token'),
        user: localStorage.getItem('raphi_user'), flag: sessionStorage.getItem('raphi_session_expired'),
        reloads, liveStopped}));
    """)
    assert out == {"token": None, "user": "a@b.co", "flag": "1", "reloads": 1, "liveStopped": 1}


def test_the_sign_in_screen_explains_why_after_an_expired_session():
    out = _node(["showExpiredSessionNotice"], """
      sessionStorage.setItem('raphi_session_expired', '1');
      showExpiredSessionNotice();
      const shown = [el('landingConnectError').textContent, el('landingConnectError').style.display];
      const flagAfter = sessionStorage.getItem('raphi_session_expired');
      el('landingConnectError').textContent = '';
      showExpiredSessionNotice();
      console.log(JSON.stringify({shown, flagAfter, second: el('landingConnectError').textContent}));
    """)
    assert out == {"shown": ["Your session expired. Sign in again.", "block"],
                   "flagAfter": None, "second": ""}


def test_every_401_goes_through_the_expired_session_handler():
    api_fetch = _extract_function(SOURCE, "apiFetch")
    assert "handleExpiredSession()" in api_fetch
    assert "showApiKeyBanner" not in SOURCE
    assert not re.search(r"status === 401\)\s*show", SOURCE)


def test_startup_shows_the_notice_on_the_landing_screen():
    boot = SOURCE[SOURCE.index("document.addEventListener('DOMContentLoaded'"):]
    boot = boot[:boot.index("\n});") ]
    assert re.search(r"showScreen\('landing'\);\s*showExpiredSessionNotice\(\);", boot)


# ── 3. empty portfolio shows dashes ──────────────────────────────────────────

FORMATTERS = ["fmt$", "fmtPct", "fmtNum"]


def test_no_holdings_means_a_dash_on_every_card_and_no_change_line():
    out = _node(FORMATTERS + ["portfolioCardValues"], """
      console.log(JSON.stringify(portfolioCardValues({positions: [], total_value: 0,
        total_pnl_pct: 0, total_pnl: 0, var_95: 0, sharpe: 0})));
    """)
    assert [c["val"] for c in out] == ["—", "—", "—", "—"]
    assert [c["delta"] for c in out] == ["", "", "", ""]


def test_holdings_still_show_real_figures():
    out = _node(FORMATTERS + ["portfolioCardValues"], """
      console.log(JSON.stringify(portfolioCardValues({positions: [{ticker: 'AAPL'}], total_value: 1500,
        total_pnl_pct: 2.5, total_pnl: 37, var_95: 40, var_99: 60, sharpe: 1.234})));
    """)
    assert out[0]["val"] != "—" and "1,500" in out[0]["val"]
    assert out[2]["val"] == "1.23"
    assert out[3]["val"] != "—"


def test_a_dash_and_an_empty_change_line_are_written_to_the_card():
    out = _node(["updateMetricCard"], """
      const v = {textContent: '$0'}, dl = {textContent: '+0.00%', style: {}};
      const card = {querySelector: s => (s === '.metric-value' ? v : dl)};
      updateMetricCard(card, {val: '—', delta: '', positive: true});
      console.log(JSON.stringify([v.textContent, dl.textContent]));
    """)
    assert out == ["—", ""]


def test_the_stress_test_does_not_project_a_zero_portfolio():
    stress = _extract_function(SOURCE, "runPortfolioStressTest")
    assert "positions" in stress and "Add a holding" in stress
    assert "d.total_value || 0" not in stress
