# RAPHI UI test report (functional and data truth only)

Date: 2026-11-23 | Branch: audit-fixes @ e2faeac (server started with `--env-file .env`, `anthropic configured: true`) | Tester: first-time user `test@example.com` | No code changed during this pass.

## Summary

- Pages tested: 13 of 13 in-app pages plus Landing/Login and Onboarding (Dashboard, Ask, Stock, Market Signals, News, Portfolio, Explainability, Decision Memo, Conviction Ledger, Research, Alerts, Model Monitoring, Settings).
- Elements classified: **61**
  - WORKS: **26**
  - BROKEN: **8**
  - FAKE: **10**
  - DEAD: **4**
  - MISLEADING: **9**
  - SIDE-EFFECT (not tested): **4**
- Ask page: both required queries ran. Q1 63.1 s -> UNCERTAIN (iteration_cap); Q2 26.5 s -> UNCERTAIN (multiple_open). The Ask endpoint is a single JSON response, so there is no time-to-first-token; first visible content arrives at total time (a live elapsed counter shows meanwhile).
- Console: no application JavaScript errors. Network: no 4xx/5xx other than the issues listed below.
- Screenshots: `ui-test-screens/` (20 files).

## Top 10 issues (by what a demo viewer hits first)

| # | Issue | Class | Evidence |
|---|---|---|---|
| 1 | Hardcoded fake recommendations a viewer meets first: Ask demo chat ('INCREASE POSITION 88%, Target $920'), the Memo page ('INCREASE POSITION 32%, stop-loss'), Research card with a real name | MISLEADING | Ask :1545-1606, Memo :1907-1950, Research :2064 |
| 2 | Landing page claims $2.4T AUM, 99.97% uptime, 4.2ms latency, 847 models - all unbacked | MISLEADING | :1184-1187 |
| 3 | Options tab for NVDA crashes the server (500) and the auth middleware turns it into a 401 -> false 'Session expired' banner on every page + false security log entries | BROKEN | raphi_server.py:1662-1696 (options), security.py try/except around the app call |
| 4 | Ask answers are UNCERTAIN for ordinary questions; 'Compare NVDA and AMD revenue trends' gathers data and shows none of it; withheld answer never displayed | BROKEN | Ask runs q1 (63.1 s) and q2 (26.5 s) |
| 5 | Generate Memo does nothing (memo page has no render target) - the working /api/memo backend is unreachable from the UI | DEAD | :3548-3552, 3624-3642 |
| 6 | Portfolio page shows $42.8M AUM and NVDA 32% / AAPL 22% beside a real $-small, one-position portfolio | FAKE | :1734-1742 |
| 7 | Stock tabs Fundamentals and SEC Filings stay on 'Loading...' forever (aborted request never retried) | BROKEN | stock page tabs |
| 8 | News page: 0 real articles but shows '847 articles today', sentiment 67/42/74, and 3 invented headlines | FAKE | :1871-1895; GET /api/news -> [] |
| 9 | Stale-UI risk: index.html is served with no Cache-Control; a tab kept an old sendChat posting to /api/chat (422) after redeploy | BROKEN | GET / has no cache headers |
| 10 | Dashboard cards stuck on 'Loading...' with an empty signal cache and miscount LONG signals as '0 BUY'; Alerts tabs and Settings toggles do nothing | BROKEN | dashboard cards, :3151, alerts tabs, settings |

## Per-page tables

### Landing

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Hero stats ($2.4T AUM, 99.97% uptime, 4.2ms latency, 847 models) | read | metrics backed by data | static text, no API, no backing system | MISLEADING | index.html:1184-1187; ui-test-screens/00-landing.jpg |
| Email field + Connect with email (test@example.com) | type + click | session issued, app opens | POST /api/auth/login -> 200, token stored, onboarding shown | WORKS | login 200 (fetch log); B2b |

### Onboarding

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| 4 focus cards, 3 risk buttons, Launch RAPHI | click all, Launch | profile saved, app opens | all selectable, Launch opens app; no request made (choices not persisted) | WORKS | ui-test-screens/01-onboarding.jpg; no /api call logged |

### Dashboard

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Metric cards: Portfolio Alpha / VaR (live) | load, then add position | live portfolio numbers | after adding AAPL: Alpha +0.0%, VaR $5, Sharpe -0.65 from /api/portfolio | WORKS | ui-test-screens/08-dashboard-final.jpg |
| SEC + ML SIGNALS card with empty signal cache | load on fresh state | count or empty state | '-' / 'Loading...' forever; /api/signals returned [] (200), no empty-state handling | BROKEN | ui-test-screens/03-dashboard-cards-loading.jpg; GET /api/signals -> [] |
| SEC + ML SIGNALS card with 1 LONG signal | load after a signal exists | 1 signal, 1 buy-side | shows '1' and '0 BUY - 0 SELL' (counts only direction=='BUY'; signal is LONG) | BROKEN | ui-test-screens/08-dashboard-final.jpg; index.html:3153 |
| PROJECT RELIABILITY card sub-line | load | value or empty state | value 57.5% shown but sub-line stays 'Loading...' | BROKEN | ui-test-screens/08-dashboard-final.jpg |
| NVDA Price + Forecast chart, '$887.40', '+$26.50 forecast', BULLISH badge | read | live chart | static SVG and literals; NVDA live price is $125.53 | FAKE | index.html:1497,1528,1640 |
| Project Capability Snapshot: '15 quarters indexed' | read | matches /api/sec/stats | static text says 15; API reports total_quarters=16 | FAKE | index.html:1505; GET /api/sec/stats |
| Portfolio Health bars (Good, 84%, 91%) | read | computed from portfolio | static literals | FAKE | index.html:2224-2226 |
| Quick Watchlist NVDA/AAPL/MSFT/TSLA/META | load | live quotes | 5 x GET /api/stock/{t} -> 200, prices rendered | WORKS | ui-test-screens/02-dashboard-first-load.jpg |
| Market Status panel | load | live index levels | GET /api/market/overview -> 200, values rendered | WORKS | ui-test-screens/02-dashboard-first-load.jpg |
| Refresh button | click | reload data | re-requests market/signals/alerts, all 200 | WORKS | fetch log |
| Export Report | not clicked | - | downloads a file | SIDE-EFFECT (not tested) | handler creates a download |
| Global search (AAPL + Enter) | type, Enter | opens AAPL analysis | opens Stock page with AAPL; /api/stock/AAPL, /news, /signals all 200 | WORKS | ui-test-screens/04-stock-aapl-via-search.jpg |

### Header

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Bell, gear, logo | click | go to Alerts / Settings / Dashboard | navigate correctly | WORKS | onclick switchPage / goHome |
| Sidebar '47 Agents Ready' badge and 'N Agent Calls' counter | read | real agent status | '47' is static; counter increments per UI request, not per agent | MISLEADING | index.html:1545 |

### All pages

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Red banner 'Session expired or invalid - sign in again' | appears after Options tab | only on a real auth failure | shown after a server 500 masked as 401; persists on every page with a valid session | MISLEADING | ui-test-screens/09-stock-technicals.jpg; Issue #3 |

### Ask

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Seeded demo conversation: 'INCREASE POSITION 88%', '+15% allocation', 'Target $920', evidence sources, risk factors (18% probability, 22% of portfolio, P/E 62x) | load page | empty chat | hardcoded fabricated recommendation shown as if produced by RAPHI | MISLEADING | index.html:1545-1606; ui-test-screens/05-ask-page-initial-fake-conversation.jpg |
| Agent Execution Timeline ('Last query 3.2s total', fixed steps with ms) | read | trace of the last real run | static content, unchanged after real queries | FAKE | index.html:1622; ui-test-screens/06-ask-query1-uncertain-iteration-cap.jpg |
| Query: "Is AAPL's supply-chain concentration a material risk?" | type, Enter | grounded answer | POST /api/agentic/query 200 in 63.1 s; UNCERTAIN banner (role=alert, 'iteration_cap'), 3 hypotheses (H2 eliminated), Evidence (6), run meta. No streaming: first visible content at 63.1 s (elapsed counter shown meanwhile) | WORKS | ui-test-screens/06-ask-query1-uncertain-iteration-cap.jpg; run ed135d9d |
| Query: 'Compare NVDA and AMD revenue trends' | type, Enter | side-by-side revenue comparison | 200 in 26.5 s; UNCERTAIN 'multiple_open', 0 eliminated, 3 open; fundamentals fetched (Evidence 2) but no comparison shown, withheld answer never displayed | BROKEN | ui-test-screens/07-ask-query2-uncertain-multiple-open.jpg; run dbccf480 |
| New Thread | click | clears chat | chat cleared | WORKS | DOM |
| Send button / Enter | click, Enter | submit | submits; locks input while in flight | WORKS | fetch log |
| Stale cached page after redeploy | first load of this tab | new UI | tab ran an old cached index.html whose sendChat posted to /api/chat (422); fresh fetch of / had the new code. Server sends no Cache-Control | BROKEN | page sendChat() vs GET /; Issue #9 |

### Stock

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Header, price, Key Metrics, Prediction (NVDA/AAPL) | load | live data | GET /api/stock/{t}, /signals, /news -> 200, values rendered | WORKS | ui-test-screens/04-stock-aapl-via-search.jpg |
| Tab Overview | click | overview | renders live | WORKS | fetch log |
| Tab Technicals | click | indicators | GET /technicals 200, RSI/MACD/SMA rendered | WORKS | ui-test-screens/09-stock-technicals.jpg |
| Tab Fundamentals | click, wait 7 s | fundamentals | 'Loading...' forever | BROKEN | 7 s wait, no content |
| Tab Options Flow (NVDA) | click | options table | GET /options -> 401; real cause is a server 500 (NaN/non-JSON values) masked by auth middleware. AAPL returns 200 | BROKEN | curl: NVDA 401 / AAPL 200; TestClient: NVDA 500; Issue #3 |
| Tab SEC Filings | click, wait 7 s | filings list | 'Loading...' forever; /filings request aborted by a second page load and never retried (API itself returns 200) | BROKEN | fetch log: filings ERR signal is aborted |
| Add to Portfolio | click | position added with feedback | POST /api/portfolio/positions 200, dashboard cards update; no toast or visible confirmation | WORKS | fetch log; dashboard values changed |
| Generate Memo | click | generate memo via /api/memo | no request sent; memo page lacks .memo-content/.memo-output so generateMemo() returns silently; shows the static memo | DEAD | index.html:3548-3552, 3624-3642; server log: no POST /api/memo |

### Signals

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Signal cards (equities/macro/crypto/fixed income) | load | live signals | 14 live signals from /api/signals and /api/cross-asset/signals | WORKS | ui-test-screens/10-signals.jpg |
| Tabs All / Equities / Macro / Crypto / Fixed Income | click each | filter list | each re-queries and re-renders (BTC-USD, TLT, ...) | WORKS | fetch log |
| Filter button | click | filter | re-fetches /api/signals and re-renders | WORKS | fetch log |
| Create Signal | click | creates a signal | no create request; just opens the Stock page for the current ticker | MISLEADING | index.html:4520 (createSignalFromCurrentTicker) |

### News

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Headline list (3 articles) | load | live articles | GET /api/news returns articles=[] (0); the 3 headlines on screen are hardcoded | FAKE | ui-test-screens/11-news.jpg; GET /api/news |
| '847 articles today', Sentiment Index 67/42/74, 'Very Bullish', trending 'AI Chips +284%' | read | live counts | static; API market_sentiment=50 | FAKE | index.html:1871,1889,1895 |
| Filter Sources panel and chips (All/Positive/Negative/SEC/Market) | click | list filtered | chips only show a toast 'News filter applied'; nothing filtered | MISLEADING | index.html:4530-4537 |

### Portfolio

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Stress Test, Run Scenario | click | scenario results | call /api/portfolio, render results (values ~$0 with one small position) | WORKS | fetch log |
| '$42.8M Total AUM', donut NVDA 32% / AAPL 22% / META (Short) 18% / Others (12 pos.) 28% | read | actual holdings | hardcoded; contradicts live panel 'No valid holdings available' and the real 1-position portfolio | FAKE | index.html:1734-1742; ui-test-screens/12-portfolio.jpg |
| VaR card '+12% vs yesterday', Sharpe 'Top decile', risk heatmap | read | computed | static literals/graphic | FAKE | index.html:1726; ui-test-screens/12-portfolio.jpg |

### Explainability

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| NVDA Forecast tab (SHAP feature importance) | load | live feature attributions | values rendered from /api/stock/NVDA/signals | WORKS | ui-test-screens/13-shap.jpg |
| Tabs Portfolio Drivers, Model Comparison | click | content | render (empty-state / table) | WORKS | fetch log |
| Export SHAP Report | not clicked | - | downloads a file | SIDE-EFFECT (not tested) | exportShapReport() :4491 |

### Memo

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Memo page body: 'NVDA - Generated by RAPHI - March 6, 2026', 'INCREASE POSITION 32% (+15%)', price range, stop-loss, 90-day horizon, evidence sources | load | empty until generated | static memo with a BUY-style recommendation, price range and stop-loss presented as RAPHI output | MISLEADING | index.html:1907-1950; ui-test-screens/14-memo.jpg |
| Download Memo / Share Memo | not clicked | - | download/share of the static memo text | SIDE-EFFECT (not tested) | downloadMemo(), shareMemo() |

### Convictions

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Stat cards and ledger table | load | live ledger | GET /api/convictions/stats and /ledger -> 200; 2 rows (NVDA, May 2026); whether rows are per-user is unverified | WORKS | ui-test-screens/15-convictions.jpg |
| Ticker and window selects | change | filter | re-queries /ledger (200); ticker select has only 'All Tickers' | WORKS | fetch log |

### Research

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Templates, New Research | click | templates panel / blank note | both open local panels; no save/persist | WORKS | ui-test-screens/16-research.jpg |
| Seeded card 'NVDA - AI Chip Dominance Thesis - Updated 2h ago - Alankrit K. - Shared with team'; claims 'Collaborative, Version controlled, Team sharing' | read | user's own notes | hardcoded card with a person's name and sharing claims; no backend | MISLEADING | index.html:2064 |

### Alerts

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Alert rows | load | live alerts | rows from /api/alerts (model accuracy, VaR breach, NVDA watch) | WORKS | ui-test-screens/17-alerts.jpg |
| Header '5 active alerts', tab 'Active (5)' | read | real counts | static; 3 live rows shown | FAKE | index.html:1969 |
| Tabs Active / Triggered / All Alerts | click each | filter list | no change in rows or DOM | DEAD | probe: rows unchanged |
| + Create Alert | click | alert created | adds a local-only alert (localStorage); 'multi-channel delivery' has no backend | WORKS | index.html:4561 (createAlert) |

### Models

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| Cards: ENSEMBLE 55.3%, LSTM 57.5%, '+2.1% 30D' | load | live | accuracies from /api/models/performance; '+2.1% 30D' is static | FAKE | index.html:2017; ui-test-screens/18-models.jpg |
| 'AVG. INFERENCE 4.2ms - Triton Server' | read | real serving metric | static; no Triton server exists in this project | MISLEADING | index.html:2017 |
| Retrain All, Run Backtest | not clicked | - | Retrain All -> POST /api/gnn/train; Run Backtest -> GET /api/models/performance (read-only) | SIDE-EFFECT (not tested) | index.html:4577 (retrainAllModels), :4591 (runModelBacktest) |

### Settings

| Element | Action | Expected | Actual | Class | Evidence |
|---|---|---|---|---|---|
| 10 toggles (Data Sources, AI Models, Notifications: Slack, Email Digest, SMS Critical Alerts) | inspect only (no save) | persisted settings | onclick only toggles a CSS class; no input, no Save button, no API call; Slack/SMS claims have no integration | DEAD | index.html:2107-2109; ui-test-screens/19-settings.jpg |
| API key / watchlist inputs | inspect | form to set key/watchlist | page has 0 inputs; PUT /api/settings exists but is unreachable from the UI | DEAD | 0 inputs on page |

## Side-effect controls (recorded, NOT clicked)

| Control | Endpoint / effect | Role check | Approval gate | Where |
|---|---|---|---|---|
| Dashboard 'Export Report' | download (client-side) | n/a | n/a | index.html:1424 |
| Explainability 'Export SHAP Report' | download | n/a | n/a | exportShapReport() :4491 |
| Memo 'Download Memo' / 'Share Memo' | download/share | n/a | n/a | downloadMemo() :4539, shareMemo() :4546 |
| Models 'Retrain All' | POST /api/gnn/train | none (no role check) | yes, self-approved by UI header | raphi_server.py:1336-1339 |
| Models 'Run Backtest' | GET /api/models/performance (read-only) | none | none | index.html:4591 |
| (not in UI) POST /api/models/retrain | model retrain | none | yes | raphi_server.py:1999-2002 |
| (not in UI) POST /api/autonomy/behavior | writes behavior event | none | none | raphi_server.py:1983 |
| (not in UI) POST /api/autonomy/monitor/start, .../jobs/{id}/stop | starts/stops monitor jobs | none (role only passed to objective) | yes | raphi_server.py:2086, 2125 |
| (not in UI) DELETE /api/user-data | deletes user data | analyst+ | yes + confirm='DELETE' | raphi_server.py:4327 |
| (not in UI) POST /api/review/{id}/approve|reject | review decision | analyst+ | none | raphi_server.py:1088, 1103 |
| Settings (no Save control exists) | PUT /api/settings (not callable from UI) | none | yes, self-approved | raphi_server.py:4383-4394 |

## Additional findings and notes

- **New P1 - auth middleware masks server errors as 401.** In `backend/security.py` the session-token branch wraps `await self.app(...)` in `try ... except Exception: pass`, so any downstream exception falls through to the API-key check and returns `401 Unauthorized` plus a false 'Unauthorized A2A access attempt' security log. Reproduced: `GET /api/stock/NVDA/options` is 401 with a session token but 500 through the API-key path (AAPL is 200).
- **New P1 - NVDA options endpoint returns a 500** (cause not investigated; likely non-JSON-safe values). `raphi_server.py:1662-1696`.
- **P1 - UI shows 'Session expired' for any 401 and never clears it**, and the banner persists across pages.
- **Side-effect gates are cosmetic for the browser:** `apiFetch` auto-adds `X-Action-Approval: approved` to every non-GET call (`index.html:2356-2357`), so the approval gate on gnn/train, settings, delete is self-approved.
- **Role gaps:** training/retrain/autonomy endpoints and PUT /api/settings (which can write a provider API key) have no role check; B6c covers settings.
- **Convictions ledger scoping unverified:** the 2 NVDA rows (May 2026) appeared for a brand-new user; check whether the ledger is global.
- **Add to Portfolio gives no feedback** (no toast), although the write succeeds.
- **Chat history counter/lists:** the sidebar 'Agent Calls' counter increments on UI requests, not agent calls.
- **Test-environment notes:** the first Ask query ran on a stale cached page and failed with 422; all reported Ask results are from a hard-reloaded page. Console showed only 3 Chrome-extension channel errors, no application JS errors. All non-2xx API responses seen: options 401 (masked 500), the stale-page /api/chat 422, and client-side request aborts caused by switching tabs quickly.
- **Method limits:** pages were exercised through the UI (real clicks for navigation, search and the Ask page; DOM `.click()` for in-page controls); `alert/confirm/prompt` were replaced by non-blocking recorders to protect the browser extension. `.firecrawl` and other repo files untouched. Items not classified because they were not reachable or not verified: Model Accuracy chart data, Model Registry row data, convictions row provenance.
