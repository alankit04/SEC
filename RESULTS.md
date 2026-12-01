# Results: steps 2, 3, 5, 6

30 Nov 2026, branch `audit-fixes`. Plan: [STATUS.md](STATUS.md). Training, tokenizer and UI design were left frozen; the only UI change is the source links in step 5.

## Outcome

| Step | Pass check | Result |
|---|---|---|
| 1. Commit | All work committed | **Done**: `3cdf8e6` |
| 1. Push | Branch on GitHub | **Failed**: no GitHub login available here (see below) |
| 2. Tests | 0 failures, no real data changed | **Pass** |
| 3. Company names | Duke Energy, Apple, Microsoft resolve | **Pass** |
| 5. Timeouts | Hung tool unavailable within 30 s | **Pass** |
| 5. Links | Every cited item opens its SEC page | **Partial**: filings link to the exact SEC document; market numbers link to Yahoo Finance |
| 6. Browser run | Cited answer with a working link | **Not passed** |

Spend: **$1.37 of $3.00** (54 Claude calls, `claude-opus-4-8`, computed from metered tokens at $5/$25 per million).
Tests: **833 passed, 0 failed** (was 781 passed, 8 failed).
Servers on 8080 and 8081 are stopped.

## Needs you

1. **Push.** `git push -u origin audit-fixes` from your own terminal. All 18 commits, and the step 2–6 changes, are still only on this laptop. The repo is public.
2. **Step 2–6 changes are not committed.** You asked me to commit before these steps, so they are left for your review: 11 modified files, 3 new test files, and this file.
3. **`.codex-runs/`** is now ignored and untracked, but 21 older files remain in unpushed history and will become public on push. I found no secrets or email in the unpushed changes. `ui-test-report.md` does describe missing role checks.

## Step 2: tests

- Tests now write to a temporary folder, and any write to real data is blocked and fails the run. Hashes of 1,642 real files were identical before and after two full runs.
- Tests no longer see the Anthropic or Firecrawl keys, or the live Neo4j.
- Bugs fixed: swapped save-folder code in `autonomy_controller.py`; run records dropped the reasoning trajectory (`eval_logger.py`); chat returned HTTP 422 for a new user's first ticker (`raphi_server.py`).
- That 422 is what STATUS.md listed as three "copy only" failures. My guess there (local state) was right, but it hid a real bug.
- Two stale tests updated. The chat test now expects the quality gate to withhold an uncited answer.

## Step 3: company names

- Names, possessives, share classes and SEC state tags resolve: Duke Energy, Apple's, Microsoft's, Alphabet, Berkshire Hathaway, Bank of America.
- The browser run showed the entry guard rejecting the target question as small talk. Fixed.
- Limits: one-word names must be capitalised; short forms such as "JPMorgan" and "Ford" don't resolve.

## Step 5: timeouts and links

- Evidence fetches stop after 30 s (`RAPHI_EVIDENCE_TIMEOUT_S`). An abandoned fetch finishes in the background.
- Filing links used to open an EDGAR search list. They now open the document.
- The answer shows links for evidence it cites or that changed a hypothesis. I opened the Duke 10-Q link in the browser; it loaded the right filing.

## Step 6: live runs with Claude

| Question | Where | Result |
|---|---|---|
| Duke Energy: material downside risk? | Browser | UNCERTAIN (`iteration_cap`) |
| Same | API | UNCERTAIN (`multiple_open`) |
| Same | API | UNCERTAIN (`iteration_cap`) |
| Apple: main risk factors in the latest 10-K? | API | UNCERTAIN (`iteration_cap`) |
| Is Microsoft's debt a concern? | API | CONCLUDED, but not sound (below) |
| Same | Browser | UNCERTAIN, flagged unsupported |

One more Duke run ($0.21, 8 calls) happened on an interim server restart. I didn't see its result.

**The one conclusion can't be trusted.** "Leverage is high" was ruled out with `net_income=142630993920`. No debt figure was ever retrieved. In one Duke run, leverage risk was ruled out with `beta=0.308`.

**Why (verified in these runs)**
- Live `financial_fundamentals` has no debt, cash or interest figures.
- `material_events` returns filing lists without text, and can't be used as evidence. It was requested in all four API runs.
- Live filing lookup covers 180 days, so Duke's annual report was out of range and a 10-Q list of forward-looking factors was used.
- Ask passes no verifier, so a quote only has to exist, not to refute the claim.
- Claude writes its own overlapping hypotheses, so several often stay open at the 8-step limit.

**Guess:** debt figures and a 400-day filing window would help most. Step 4 (fixed answers) would reduce `multiple_open`, but wouldn't make the evidence better.

**Also seen:** the Ask route runs its loop inside an async handler, so it likely blocks other requests while an answer is being prepared (read, not measured).
