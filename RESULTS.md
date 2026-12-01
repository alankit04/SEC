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

---

# Results: letters A to D

30 Nov 2026. One commit per letter, plus a small C follow-up: `4587ba8` A, `e2b49a3` B, `d9fb27b` and `41e2fac` C, `bb898ff` D. **907 tests pass.** Spend: $0.37 of $1.

## Duke Energy question with Claude, before and after

One run each, so treat differences as indicative.

| | Before (A) | After (D) |
|---|---|---|
| Total time | 71.1 s | 55.2 s |
| First visible update | none until the answer, 71.1 s | 0.25 s (first finding 9.7 s) |
| Cost | $0.236 | $0.138 |
| Claude time | 64.9 s (92%) | 51.4 s (93%) |
| Time waiting on tools | 5.8 s | 3.6 s |
| Claude turns | 8 | 7 |
| Input tokens: full price / cached read / cache write | 24,457 / 0 / 0 | 2,293 / 18,151 / 4,807 |
| Output tokens | 4,528 | 3,491 |
| Outcome | UNCERTAIN | Weighed answer |

## Breakdown before (A)

| Turn | Claude ms | Input | Output | Tool | Tool ms |
|---|---|---|---|---|---|
| 1 | 6,360 | 768 | 377 | filing_disclosure | 1,824 |
| 2 | 5,121 | 1,658 | 390 | financial_fundamentals | 862 |
| 3 | 8,252 | 1,972 | 576 | material_events (no text) | 490 |
| 4 | 9,293 | 2,533 | 657 | filing_disclosure | 703 |
| 5 | 7,042 | 3,379 | 498 | material_events (no text) | 24 |
| 6 | 9,521 | 3,938 | 679 | filing_disclosure | 1,305 |
| 7 | 6,457 | 4,941 | 441 | market_state | 621 |
| 8 | 12,866 | 5,268 | 910 | none | 0 |

## Scope notes

- B applies to free-form questions. Fixed-answer runs (training, exam) keep their rules and prompts, so scores stay comparable.
- B leaves the single-survivor rules alone: a lone explanation without support, or with a bad citation, is still UNCERTAIN.
- Quotes are verified to exist, not to support the claim. The Duke answer calls the risks "boilerplate" citing net income and beta, and rules out an event-driven risk using an impairment line. **The wording is better; the judgement is not.**
- Remaining time is almost all Claude writing (about 500 tokens a turn). Shorter replies or fewer turns would cut it; faster tools would not.
- Other users' requests are no longer blocked while an answer is prepared (tested). If the reader leaves, the run stops before the next Claude call.

---

# Results: web_research

30 Nov 2026, `983abc1`. **992 tests pass.** Duke Energy question with Claude, one run, $0.17 of $1 (Firecrawl credits are separate and not metered).

| | Before web (D) | With web_research |
|---|---|---|
| Total time | 55.2 s | 115.2 s |
| Waiting on tools | 3.6 s | 55.0 s (two web calls: 26.5 s and 23.0 s) |
| Claude time | 51.4 s | 59.9 s |
| Cost (Claude) | $0.138 | $0.167 |
| Outcome | Weighed | Weighed, evidence mixed |

**Web sources returned to the brain (all tier 1)**

| Source | Published | What it contributed |
|---|---|---|
| investors.duke-energy.com, equity units offering (both calls) | 2026-08-11 | Forward-looking boilerplate |
| investors.duke-energy.com, convertible notes | 2026-03-10 | Forward-looking boilerplate |
| federalregister.gov, coal ash rule | 2026-04-13 | Passing mention of Duke |

Dropped: nyserda.ny.gov (no date), content.leg.colorado.gov and apnews.com (do not mention Duke), wsj.com (older than 18 months).

**No web quote changed a hypothesis in this run.** The mechanism works (tests cover a web quote eliminating a hypothesis), but this run's answer rests on the same Yahoo figures and the 10-Q. With short focuses, a direct check found better pages for "rate case ruling": two NC Attorney General releases (July and August 2026) and an SEC 8-K.

**Reasoning is still unsound.** `beta 0.308` was used to support leverage risk; an earlier run used it to rule leverage risk out. A $189M charge was used to rule out all regulatory and environmental risk.

**Decisions made**
- Allow-list: any domain outside tiers 1 and 2 is refused before it is read.
- Company pages count as tier 1 only on investor or newsroom addresses.
- A date is always required, even for historical questions; a "modified" date does not count.
- Any page containing an instruction aimed at the AI is dropped whole.
- Not offered in training or exam runs, or for dated questions.

**Known problems, not fixed**
- Long focuses from the brain match legal boilerplate instead of facts.
- Each web call takes 19-27 s against the 30 s limit; some pages failed to load in the 10 s allowed.
- The output guardrail adds "Unverified ticker references: EU" to the answer (it reads "EU&I" as a ticker).
- Claude's last reply hit its 1,024-token limit.
