# RAPHI audit: corrected version (13 Dec 2026)

Branch `audit-fixes`. No paid calls were made and no code was changed.

How to read the markers:
- **✓**: I checked it against today's code, git history or run logs.
- ***(30 Nov)*** / ***(1 Dec)***: taken from `STATUS.md` or `PROJECT_EXECUTION_MAP.md` and not rechecked.
- ***(unverified)***: a plausible claim I did not confirm.

This replaces the first version. The section at the end lists what changed and why.

## The short version

The architecture is sound, and the evidence-handling and guardrail layers are well above typical. The main question path *has* produced cited answers, but only 3 times, all with Claude on 1 Dec, and those answers were poorly grounded. Today no model can produce a usable answer:

- Claude has no credits.
- The base Qwen model fetches evidence but never cites it.
- Qwen with the trained adapter is blocked on every request and gathers nothing.

The eval log also fails to record citations on this path, so answer quality can't currently be measured.

## Fixed since the 30 Nov audit ✓

- Company names resolve to tickers. I tested Apple → AAPL, Microsoft → MSFT and Duke Energy → DUK (`raphi_server.py:4651-4658`).
- Follow-up questions see earlier turns (`react_loop.py:118-128`).
- The live quote-support policy is on the question path (`raphi_server.py:4639`).
- The tool permission check runs on the main path (`react_loop.py:451`).
- SEC source links are rendered in the UI. I traced them from `state.py:215` to `index.html:3505-3548` but did not test in a browser.
- Tests now default to the production path (`tests/conftest.py`).
- Sign-in, roles and cookie sessions are in place, but uncommitted.

## P0: blocks real use or deployment

| # | Problem | Evidence |
|---|---|---|
| 1 | **The work exists only on this laptop.** <br>• 34 commits are unpushed; `origin/main` dates from 5 June. <br>• 40 files are uncommitted: 25 unstaged, 8 staged, 7 untracked. They include sign-in (`user_store.py`, `security.py`), the console, `Dockerfile`, `fly.toml`, `DEPLOY.md`, the loop and prompt changes, `citation_index.py`, `index.html` and tests. <br>• The training pipeline (`backend/finetune/`) *is* committed. | ✓ `git status`, `git rev-list origin/main..HEAD` |
| 2 | **No model currently produces a usable cited answer.** <br>• Claude: no credits. <br>• Base Qwen: never writes `Update:` lines, repeats the same tool call and gets blocked. <br>• Qwen with the adapter: never states hypotheses, so every request is blocked. | ✓ reproduced; the 8 Dec MSFT runs used `default_model` |
| 3 | **Fixed (13 Dec, uncommitted): the research routes are now limited and capped.** <br>• `/agentic/query` (`:4709`) and `/agentic/query/stream` (`:4723`) allow `RAPHI_RESEARCH_RATE_LIMIT_PER_MINUTE` runs a minute (default 5). `/chat` (10/min), `/memo/{ticker}` (5/min) and `/auth/login` (10/min) were already limited. <br>• Limits count against the signed-in account, falling back to client IP (`_rate_limit_key`, `:324`). <br>• At most `RAPHI_MAX_CONCURRENT_RUNS` research runs at once (default 3, `:352`); past that, `/agentic/query` returns 503 with `Retry-After: 30` and the stream sends a "busy" `error` event. Tests: `tests/test_traffic_limits.py`. <br>• Still open: no `SlowAPIMiddleware`, so the `200/minute` default likely never applies to undecorated routes; limits live in process memory (fine for one Fly machine, not for several). | ✓ |
| 4 | **Fixed (13 Dec, uncommitted): users are told apart on Fly.** Anonymous requests are keyed by the proxy-set `Fly-Client-IP` header when `FLY_APP_NAME` is set (off Fly the header is ignored, since clients can forge it). `--forwarded-allow-ips="*"` was deliberately *not* used: it would let a client claim `127.0.0.1` and get loopback trust. | ✓ |
| 5 | **The eval log can't score the main path.** Every ReAct run is logged with `citations: []` and an empty `evidence_enforcement`, even when the answer cited sources. Citation-precision metrics silently skip it. | ✓ eval ledger |
| 6 | **Live company figures come from a Yahoo snapshot, not SEC data.** <br>• Nothing provides a quarterly series. <br>• The dated XBRL route gives annual revenue, year-over-year growth and the latest quarter only. <br>• Yahoo is failing today: yfinance raises `YAHOO! FINANCE IS CURRENTLY DOWN!`. | ✓ `adapters.py:161`, `point_in_time.py` |

## Answer quality ✓

The 3 Claude runs on Duke Energy (1 Dec) cited sources but reasoned badly:

- They ruled out "a recent material event" using a table fragment from `ev_6`: "Impairment of assets and other charges 47 3".
- They backed "the risks aren't material" with a Yahoo price snapshot (`ev_2`).

The quote check passed both, because it confirms a quote *exists* in the source, not that it *proves* the claim.

## Backend and API

- **One very large server file.** `raphi_server.py` is about 4,900 lines with about 68 routes. Split it into route modules before adding more.
- **Legacy code: don't delete it yet.** Several modules I first listed as dead are live:

  | Module | Status |
  |---|---|
  | `planner.py` | Live: does the company-name lookup (`raphi_server.py:701`, `:4656`). ✓ |
  | `a2a_executor_v2.py` | Imported (`:69`) and instantiated at startup (`:290`). ✓ |
  | `agent_loop.py` | Wired fallback when `RAPHI_REACT_LOOP` is off (`:4647`). ✓ |
  | `raphi/tokenizer/` | Unused by the app, but has its own tests (`tests/test_tokenizer.py`). ✓ |
  | `backend/main.py`, `a2a_server.py`, `reflector.py`, citation and graph-memory stubs | Candidates. *(unverified)* |

  Retire the feature flags first, then delete the code behind them.
- **The session secret can double as the API key.** If `RAPHI_SESSION_SECRET` is unset, cookies are signed with `RAPHI_API_KEY` (`security.py:182`). Make the session secret required in production. ✓
  - `SessionCipher` (`security.py:413`) falls back to a hostname-derived key, but it only protects the retired A2A `sessions.json` (`a2a_executor_v2.py:168`). Low priority. ✓
- **`pickle.load` runs in 8 live places:** `ml_model.py:150`, and `raphi_server.py:1108, 2022, 2051, 2643, 3396, 4065`. The cache (`.model_cache`) is in the app directory, not on the `/app/data` volume, so exploiting it needs write access to the server. Move to JSON when convenient. ✓
- **MCP returns invalid JSON for long results.** Output is cut at 8,000 characters with "...(truncated)" (`raphi_mcp_server.py:941`). ✓
- **The question routes have no concurrency limit.** They run with `asyncio.to_thread`, and Python's default thread pool on a 2-CPU machine is 6 workers. Six slow questions (up to 8 model turns plus 30-second tool timeouts) would stall every other request that uses the pool. This figure is calculated, not measured. ✓
- **The portfolio isn't per user.** There is one global `PortfolioManager()` (`raphi_server.py:147`), and the MCP portfolio tool uses it too. ✓
- **The no-advice governance check never fires on the main path.** `intent="agentic"` is hard-coded (`react_loop.py:131`, `raphi_server.py:4794`). ✓

## Frontend

- **The whole UI is one file.** `index.html` is 4,157 lines with inline JavaScript: no build step, no types, no front-end tests. Fine for a demo; split it if it keeps growing. ✓
- **The voice console has not been tested.** `/console` has 197 lines of JS. *(unverified)*
- **There are dead JS functions,** including `searchSEC`, `saveWatchlist` and `rotateRaphiKey`. *(1 Dec)*

## Data

- **SEC quarterly data covers 2022Q1 to 2026Q3,** about 13 GB. There is no automated refresh. ✓
- **Deployment uploads only 4 quarters** (2025Q4 to 2026Q3) plus `citation_index.sqlite` (`DEPLOY.md:37`). The deployed app loses the multi-year history. ✓
- **README is stale.** It says "16 quarters 2022Q1–2025Q4" (`README.md:54`) and calls the classifier "fine-tuned" (`:58`). ✓
- **News may return nothing.** Firecrawl credits have run out. I couldn't recheck news today because Yahoo is down. *(30 Nov)*
- **`portfolio.json` stores a junk `'; DROP TABLE--` position.** The API filters it out. *(30 Nov)*
- **No data-quality checks run automatically.** *(unverified)*

## ML and training

### Trading-signal model (`backend/ml_model.py`) ✓

- **There is no future-data leak,** but the fundamentals do nothing. P/E and revenue growth are a single constant per ticker (`:124-126`, `:165-166`), so the model is purely price-based.
- **The target is close to a coin flip:** whether the price is higher after 5 days.
- **It is trained per stock on about 600 rows with one chronological 80/20 split.** The split has a 5-row boundary overlap, which is minor.
- **The LSTM doesn't exist.** It is claimed only in `.claude/agents/ml-signals.md:4` and a comment in `reflector.py:54`; README doesn't mention it.
  - `torch` isn't installed, so the graph model runs its numpy fallback.

### Local Qwen with the LoRA adapter

- **It can't handle open questions.** It was trained only on questions where the hypotheses are given. ✓ reproduced
- **The adapter only loads when the request names the model `default_model`.** ✓
- **The training data has problems:** lessons are one-sided, about a third teach the wrong answer, and labels come from a volatility rule. *(30 Nov)*

### Filing classifier

- It was never trained, so it falls back to Claude. *(30 Nov)*

## Evals

- **The harness is well designed:** it measures citation precision, unsupported-claim rate and tool routing.
- **There is almost no real data on the main path.** Of 1,588 run files, only 6 came through the ReAct loop:

  | Brain | Runs | Note |
  |---|---|---|
  | Claude | 3 | 1 Dec |
  | Qwen with adapter | 2 | Your 8 Dec MSFT runs |
  | Scripted | 1 | |

  The 159 runs with citations all come from the legacy chat route in May. ✓
- **The local-model exam is too small to be informative:** 20 questions, and always answering NOT_MATERIAL scores 10/20. *(30 Nov)*
- **Release gates aren't in CI.** `scripts/run_release_gates.py` exists but `.github/workflows/ci.yml` runs only pytest, compileall and a Docker build. ✓

## Monitoring

- **Error tracking is off.** `init_sentry()` does nothing (`security.py:390`), even though `sentry-sdk` is in requirements. ✓
- **The health check is static.** `/api/health` always returns "ok" (`raphi_server.py:1161-1175`). It doesn't check the data volume, the SEC data or whether the model is reachable. ✓
- **There is some data but no aggregation or alerts.** Each run records `latency_ms` and token timings, and admin APIs exist for run records (`:1249`) and release-gate status (`:1360`). Nothing aggregates this, alerts on it or tracks cost. ✓

## Guardrails (the strongest area)

**Present:**
- Input classification (CP1).
- Output validation and repair (CP2).
- Injection redaction on retrieved content (CP3).
- Tool permission gate (CP4).
- Verbatim quote check.
- The entailment verifier.
- A decision rule that returns CONCLUDED, WEIGHED or INSUFFICIENT.
- Stale, metadata-only and unavailable evidence can't decide an answer.

**Gaps:**
- **The verifier is only as good as the model running it.** With `RAPHI_BRAIN=qwen`, Qwen verifies itself (`factory.py`). ✓
- **A verbatim quote can still be irrelevant.** See "Answer quality" above. ✓
- **Injection detection is pattern-based.** Treat it as one layer, not the defence.
- **The no-advice rule relies on the prompt alone,** because the governance check never fires.

## Tests, CI and deploy

- **1,172 tests pass, 2 skipped.** This is from your run; I didn't repeat it.
- **CI hasn't run on any of the 34 unpushed commits.** CI uses Python 3.13; you develop on 3.14. ✓
- **The local MLX model can't run on Fly.** The deployed app depends on Claude or a hosted endpoint.
- **Every visit after an idle period waits for a cold start,** because `min_machines_running = 0` in `fly.toml`. ✓
- **There is no capacity plan.** `fly.toml` sets no `[http_service.concurrency]` limits, and the single data volume ties the app to one machine. Run a controlled load test before opening it up. ✓

## Not built yet

- A quarterly SEC fundamentals series on the live path.
- A reliable news source.
- A trained filing classifier.
- The LSTM, which the agent description claims.
- A local model that handles open questions.
- Per-user portfolios.
- An automated SEC data refresh.
- Monitoring aggregation and alerts.
- The Fly deployment.

## Recommended order

1. **Commit and push.** Claude can commit; you push.
2. **Before any deploy:**
   - ~~Rate-limit both agentic routes per account~~ (done, uncommitted).
   - ~~Cap concurrent research runs~~ (done, uncommitted).
   - ~~Tell users apart on Fly~~ (done via `Fly-Client-IP`, uncommitted).
   - Install `SlowAPIMiddleware`, or drop the misleading `200/minute` default.
   - Load-test one Fly machine before opening it up.
   - Make `RAPHI_SESSION_SECRET` required.
3. **Record ReAct citations in the eval log** so quality can be measured.
4. **Add Anthropic credits, rerun a small question set end to end, and judge the answers by hand.**
5. **Tighten entailment** so table fragments and price snapshots can't settle materiality questions.
6. **Switch live fundamentals to SEC XBRL with a quarterly series.** Yahoo is unreliable.
7. **Add a real health check, turn on Sentry, and aggregate latency, tokens and refusals.**
8. **Rework or drop the signal model.** It is price-only against a near coin-flip target, so it must beat a naive baseline to stay.
9. **Retrain Qwen on open questions** once Claude can generate the examples.
10. **Retire the legacy flags, then delete the code behind them and split the server file.**

## What changed from the first version

**Retracted:**

| Original claim | Correction |
|---|---|
| "RAPHI has never produced a cited answer." | 3 Claude ReAct runs on 1 Dec produced cited answers, though poorly grounded. |
| "The trading model predicts with future data." | It doesn't; the constant fundamentals are simply uninformative. |
| "README claims an LSTM." | Only the agent definition and a code comment do. |
| Delete `planner.py`, `a2a_executor_v2.py`, `agent_loop.py`, `raphi/tokenizer/` | All four are live or tested. |
| Weak session encryption with an unset `RAPHI_SESSION_KEY` affects sign-in. | It affects only the retired A2A file. The sign-in issue is the cookie secret falling back to the API key. |
| `pickle` files on the data volume. | The cache is not on the volume. |
| "Tests write to the eval log." | The new files are your 8 Dec Qwen runs. |
| "The whole training pipeline is uncommitted." | `backend/finetune/` is committed. |
| "The quote-support check is offline." | Only with Claude; with Qwen, Qwen runs it. |

**Sharpened:**
- The rate-limit cause, plus the discovery that the two agentic research routes have no limit. (A first draft also said `/chat` and `/memo` were unlimited; that was wrong, as they are limited to 10/min and 5/min.)
- The thread-pool figure (6 workers).
- Yahoo's outage today.
- The admin monitoring APIs that already exist.

**Added:**
- The eval log doesn't record ReAct citations.
- Cited answers can be grounded in irrelevant quotes.
