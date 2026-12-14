# Refactor results: one orchestrator, one evidence contract

30 Nov 2026, branch `audit-fixes`. **P1-P4 and D1 are committed. P5 is incomplete: the Anthropic account ran out of credit.**

## Verdict

**The new code is better on soundness, not better at answering, and the comparison is unfinished.**

- Sound: 1 elimination was accepted in 4 paid runs, and it holds up. The old code accepted `net_income` and `beta` against leverage.
- Answers: 0 of 4 paid questions were settled. In the six baseline runs, 1 was "concluded", unsoundly.
- Time (50-59 s) and cost ($0.11-0.15) are close to the last measured old run without web search (55 s, $0.14).
- Not run: 2 of 3 Duke repeats, the second Microsoft run, Nvidia (new), Boeing and Nvidia (old).

Firecrawl was never called. It is now off unless `RAPHI_FIRECRAWL=1`.

## Phases

| Phase | Commit | Tests | Acceptance check |
|---|---|---|---|
| P1 contract, adapters | `b4a97be` | 1,012 | Pass: 10 golden transcripts identical to the old code |
| P2 new kinds | `0af10c7` | 1,073 | Pass: adapter, tier, precedence, stale, duplicate and contradiction tests. Goldens changed only in the live prompt; training and exam goldens unchanged |
| P3 validity | `5d36ce0` | 1,119 | Pass, with one judgement call (below) |
| P4 decision rule | `f77a13e` | 1,146 | Pass: a test per branch, including abstain |
| D1 routing (no phase named it) | `75ae0cd` | 1,153 | Chat runs the loop; A2A routes are off |
| P5 evaluation | not committed | 1,154 | **Incomplete** |

The spec says 833 tests; the suite had 992 when this started.

**P3 replay with the real verifier (Haiku 5.5).** All of these are rejected: net income for leverage, beta for leverage (both claims), the $189M charge for regulation, filing-record lists, the impairment line.
Judgement call: the Microsoft refinancing quote ("access to capital markets to continue to be sufficient...") passed before and is now rejected. It is management's own forecast, so I don't count it as previously valid. Known-good eliminations from the tests pass.
On 25 labelled pairs, 3 runs each: 24 right, the same one wrong each time (too strict), no false accepts. All 15 held-out pairs were right.

## P5: the six RESULTS.md questions

Baseline values are from RESULTS.md and the saved runs. Per-run time, first update, calls and cost were not recorded for those runs; together, seven runs cost $1.37 over 54 calls (including one Duke run outside this table). Yahoo news was down, so `news` returned nothing.

| # | Question | Old outcome | Old sound? | New outcome | New sound? | New sources by tier | Wall | First update | Calls (Opus + Haiku) | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Duke, browser | UNCERTAIN | Not saved | INSUFFICIENT * | Yes: nothing eliminated | T1 x2 (1 stale), T4 x1 | 59.3 s | 0.4 s | 6 + 0 | $0.145 |
| 2 | Duke, API | UNCERTAIN | Yes: nothing eliminated | **Not run** | | | | | | |
| 3 | Duke, API | UNCERTAIN | No: beta for leverage | **Not run** | | | | | | |
| 4 | Apple risk factors | UNCERTAIN | No: "boilerplate" ruled out with a margin sentence | INSUFFICIENT | Yes: nothing eliminated | T1 x1, T1 records x1, T4 x1 | 49.8 s | 0.3 s | 6 + 0 | $0.117 |
| 5 | Microsoft debt, API | CONCLUDED | No: net income for leverage | INSUFFICIENT | Yes: "leverage high and coverage thin" ruled out with 50.9x interest coverage | T1 x2, T4 x1 | 53.9 s | 0.3 s | 8 + 2 | $0.111 |
| 6 | Microsoft debt, browser | UNCERTAIN | Not saved | **Not run** | | | | | | |

\* Run before a fix made during P5: filing records could merge into a citable filing. The run's one filing quote came from filing text.

## P5: the four new questions

| Question | Old | New | New sound? | Sources | Wall | First update | Calls | Cost |
|---|---|---|---|---|---|---|---|---|
| Clear yes: Is Boeing's debt a material risk? | **Not run** | INSUFFICIENT: **wrong to abstain** | Yes: nothing eliminated | T1 x1 | 49.6 s | 0.3 s | 8 + 1 | $0.116 |
| Clear no: Is Nvidia's debt a material risk? | **Not run** | **Not run** (credit error on call 1) | | | | | | $0 |
| Non-finance: capital of France? | Redirected | Redirected | Not applicable | none | 0.1 s | 0.1 s | 0 | $0 |
| Unknown: Is Zorblax Industries' debt a concern? | Generic redirect | Generic redirect | Not applicable | none | 0.1 s | 0.1 s | 0 | $0 |

The last reply never says the company wasn't recognised. Old and new behave the same.

## Cost

**$0.505 of $2.00.** Four Opus runs $0.489 (including $0.0006 of Haiku), verifier calibration and replay $0.016. Three later calls failed with "credit balance is too low", at no charge.

## Why it abstains

1. **A rejected elimination discards the whole turn, including its evidence requests.** Boeing lost 6 of 8 turns repeating one rejected quote and fetched only one source. Likely the biggest fix.
2. **WEIGHED needs two independent T1/T2 documents.** The brain took repeated passages from one filing. It used `filing_search` in two of the four runs (3 requests) and gained no second document.
3. **Repeats use up the budget.** Duke and Apple spent 5 of 10 requests on sources they already had.
4. **Descriptive questions don't fit.** "What are Apple's risk factors?" has no competing answers, so a good cited draft was withheld.

## Other problems found, not fixed

- SEC's data service lags: Duke's newest tagged debt is March 2026 although a September 10-Q exists, so it is marked stale.
- Computed figures carry one source: Microsoft's interest coverage comes from the 10-K but is labelled 10-Q.
- The output guardrail still adds false notes ("Unverified ticker references: EU", "NOT").
- The Sources list on the Ask page still shows ids such as `ev_1`.
- Contradiction detection covers tagged figures, and evidence for and against one hypothesis. Two texts that disagree are not detected.
- Writing new citations to the real index will fail (old table layout). Reading it was broken and is fixed.

Fixed on the way: SEC full-text search always returned nothing; Yahoo's current news format was misread (unit-tested only, since Yahoo news was down).

## Choices I made

- **Stale filings:** a 10-K is current until the next 10-K; a 10-Q or tagged figure until any newer period; an 8-K for 90 days. Undated web or news is stale.
- **Yahoo figures are T4.** A wire story carried by Yahoo counts as T3. CNBC is T4 (not in your list).
- **Web pages outside tiers 1-3 are still refused when read live**, as in your earlier request. T4 applies to Yahoo and the citation index.
- **Subject match** uses the claim's own words first, so a leverage claim can't be declared to be about net income.
- **Supports** count toward WEIGHED only if they are on subject, and at least one must be current.
- **D4 "different kind":** after any unavailable result, that kind is closed for that company in the run.
- **Training and exam runs keep their rules, kinds and prompts.**
- **Legacy flags remain, off by default:** `RAPHI_LEGACY_CHAT_AGENTIC`, `RAPHI_LEGACY_A2A`, `RAPHI_REACT_LOOP=0`.
- **Tests changed on purpose:** outcome names on the ask route, web evidence now one id per source, and fakes that returned identical results (now merged).
