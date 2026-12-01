# RAPHI status audit

Read-only audit, 30 Nov 2026, branch `audit-fixes` at `c0f7fe2`. No code was changed and no paid API was called.
**Verified** = read in code, read in a log, or measured during this audit. **Guess** = not proven.

## 1. STATE

**Entry points (verified)**

| Entry point | Path | Status |
|---|---|---|
| FastAPI app | `backend/raphi_server.py`, port 9999, ~75 routes | Runs |
| Ask page | `POST /api/agentic/query` (`raphi_server.py:4525`) → `raphi/orchestrators/react_loop.py:68` | Runs; see section 5 |
| Memo | `POST /api/memo/{ticker}` (`:3892`), one Claude call | Wired to the UI; not run in this audit |
| Chat | `POST /api/chat` (`:3213`) | Live, but the UI never calls it |
| A2A agents | `backend/a2a_executor_v2.py`, Claude Agent SDK | Wired; not run |
| MCP | `backend/raphi_mcp_server.py`, 20 tools | Wired; not run |
| Brain choice | `raphi/brain/factory.py:12`, env `RAPHI_BRAIN` | Defaults to Claude |

**Runs end to end:** server start, login, the Ask request and response, the local model server, training, and the exam. No live Ask question reached a cited answer.

**Dead, duplicated or stale (verified)**
- No production importer: `backend/main.py` (22 routes), `backend/a2a_server.py`, `raphi/memory/citation_index.py`, `raphi/memory/graph_memory.py`, `raphi/tools/citation_tools.py`, `raphi/tokenizer/`.
- Duplicated agent loop: `agent_loop.py`, `planner.py` and `reflector.py` remain as the fallback when `RAPHI_REACT_LOOP` is off.
- Broken fallback: `SECData(base_path=None)` at `tool_executor.py:115`. `Path(None)` raises `TypeError` (read, not executed).
- Filing classifier: no trained model. `data/finetune/model/` doesn't exist, so it uses Claude (`filing_classifier.py:209`).
- GraphSAGE: `torch` isn't installed, so the numpy/sklearn fallback runs.
- `README.md:54,58` is stale (16 quarters; "fine-tuned" classifier).
- The process on port 9999 started on 23 Nov without `--reload`; 26 Python files are newer. `index.html` is read per request.

**Git (verified)**
- 17 commits ahead of `origin/main`; `origin` has no other branch. `origin/main` is dated 5 June.
- 52 uncommitted entries before this file: 20 modified files (+2,301/−1,967) and 32 untracked, including 7,201 lines of Python.
- Uncommitted work includes the whole brain-training pipeline, `point_in_time.py`, `qwen.py` and the UI redesign.
- Last 20 commits: 17 from the 22–26 Nov audit-fix series, 3 from 3–5 June. No commits from 5 June to 22 Nov.

## 2. TESTS

**Repo run: 781 passed, 8 failed.** That run wrote test data into the real ledger, memory and caches, so I repeated it in a copy with no `.env` or stored data: **778 passed, 11 failed**.

| Root cause | Tests | Evidence |
|---|---|---|
| Product bug: `AutonomyController._ensure_dir` uses `self.state_file`, which that class never sets | 5 in `test_autonomy_controller.py` | `autonomy_controller.py:85`; called at `:98` |
| Product gap: `build_run_record` drops `trajectory` | 1 in `test_trajectory_capture.py` | `eval_logger.py:32-62` |
| Stale test: expects 16 quarters, there are 19 | 1 in `test_sec_data_paths.py:15` | `assert 19 == 16` |
| Chat fallback text missing from the response | 1 in `test_raphi_server_chat_agentic.py:198` | Guess: related to the failed eval gate (`eval_passed: false`) |
| Copy only: HTTP 422 instead of 200 | 2 in `test_agentic_route_default.py`, 1 in `test_raphi_server_chat_agentic.py` | Guess: depends on local state or test order. The first two showed no error when rerun as a file; the third wasn't rerun |

The suite is not isolated: about 7 ledger rows are added per run, and 1,574 run files have accumulated.

## 3. TRAINING

| Track | Code | Data | Result |
|---|---|---|---|
| **Own brain** | `local_brain.py`, `behaviour_lessons.py` | 180 rule-written lessons, 60 companies (153 train / 27 validation) | Trained once, 29 Nov |
| Cloud brain | `train_brain.py` (LoRA r16, lr 1e-4, 2 epochs; QLoRA on CUDA) | `brain_sft.jsonl` doesn't exist | Never run on real data |
| Filing classifier | `label_builder.py`, `train.py` (Qwen2.5-3B, lr 2e-4, 3 epochs) | 431 records, 40 tickers, 31 May | No trained model |
| Outcome labels | `ground_truth.py`, `run_labeling.py` | 99,153 labelled cells, 8,282 tickers, 16 June | Done; see section 4 |

**Latest run (verified: `mlx_train_console.log`, `adapter_config.json`)**
- Base: `mlx-community/Qwen2.5-7B-Instruct-4bit`. LoRA rank 8, scale 20, last 16 layers, Adam, lr 1e-5, batch 1, max length 4096, prompt masked. 11.5M weights trained (0.151%).
- 300/300 iterations, about 2 passes over 153 lessons, finished 29 Nov 21:26, exit 0.
- Validation loss: 3.052 (iter 1), 0.076 (50), 0.030 (100), 0.014 (150), 0.013 (200), 0.011 (250), 0.024 (300).
- Training loss: 1.942 (iter 10) to 0.001 (iter 300).

| Exam, 20 held-out questions | Before | After |
|---|---|---|
| Concluded | 4 | 16 |
| Correct | 2 | 7 |
| MATERIAL recall | 20% | 0% |
| NOT_MATERIAL recall | 0% | 70% |

Always answering NOT_MATERIAL scores 10/20.

**Is the checkpoint loaded at inference? Not by default.** No app code starts or references the adapter; only training tools and tests do. It is used only if someone starts the model server with `--adapter` and sets `RAPHI_BRAIN=qwen`, the endpoint, and model `default_model`.

## 4. WHY TRAINING ISN'T WORKING

**Verified causes, most important first**

1. **The model learned the lesson mix, not the evidence.** On lessons teaching the MATERIAL-side reply, it got **0 of 26** (21 training, 5 validation). On NOT_MATERIAL-side lessons I tested, 36 of 36. On 10 number-reading prompts it gave "H1" 22–32% whatever the evidence; H1 is 12 of 42 (28.6%) in those training lessons.
2. **Loss can't detect this.** Replies average about 85 tokens, of which the H1/H2 choice is one. Also, 26 of 27 validation lessons have the same template as a training lesson (15 templates in 153; spans and tickers removed).
3. **Lessons are unbalanced.** Numbers: 30 H2 vs 12 H1. Filings: 42 "no risk" vs 9 "risk found".
4. **Lessons often teach the wrong final answer.** Against real outcomes: 22 right, 20 wrong, 18 unsettled, of 60. Nothing filters lessons by truth (`behaviour_lessons.py:169-208`).
5. **Training prompts don't match live prompts.** All 180 lessons have fixed hypotheses and an as-of date; the server sends neither (`raphi_server.py:4599`). No lesson shows `Hypotheses:` being written, which live questions need.
6. **The labels are questionable.** "MATERIAL" means a fall beyond 1.5 × the stock's own volatility (`ground_truth.py:75`, `:96`).
   - The most volatile tenth typically needs a 96% fall; its MATERIAL rate is 9.7%, versus 35.4% for the calmest tenth.
   - 11,820 of 77,138 NOT_MATERIAL cells (15%) had a market-adjusted fall of at least 50% at their worst.
   - MATERIAL rate by date runs from 3.7% (June 2020) to 48.7% (Dec 2019), so the date alone predicts much of the answer.
7. **The split leaks across share classes.** No ticker overlaps, but 325 of 1,656 held-out tickers share a company ID with a training ticker. No exam ticker shares one with a lesson company, so this did not affect exam1.
8. **The exam is weak.** 20 questions; 4 had no usable evidence; no trivial baseline is reported (`scoreboard.py:107`).
9. **`train.py:118-120` splits rows, not companies**, so the same company can be on both sides.

**Ruled out (verified):** truncation (longest lesson 2,188 tokens, limit 4,096); divergence; adapter not applied in the final exam (the first "after" run had that fault and is excluded).

**Guesses**
- The label's volatility rule works against the teacher's "losses mean MATERIAL" rule.
- The Dec 2019 spike is the COVID crash leaking through the market adjustment.
- Survivorship bias: the label universe is a company list saved in April 2026.
- Rebalancing would fix the one-sided output. Learning rate isn't the main problem, but no variation was tested.

## 5. BLOCKERS: one question, one cited answer, working UI

Tested in an isolated copy with the free local models. **Claude, the default brain, was not tested because it costs money.**

| # | Blocker | Evidence |
|---|---|---|
| 1 | Plain company names fail. "Apple's latest 10-K" returned `no_valid_ticker` in 1 s; "Microsoft's debt" extracts nothing | `planner.py:36-74`; chat's name lookup (`raphi_server.py:593`) isn't used by Ask |
| 2 | Local models never form hypotheses. "Duke Energy (DUK)… material downside risk" ended `UNCERTAIN (no_survivors)` with 0 evidence: trained 97 s, untrained 68 s | Trained: 7 × `gate_denied`. Untrained: mostly `unknown_hypothesis` |
| 3 | The trained model is one-sided, so fixing 2 alone gives an answer that isn't trustworthy | Section 4, item 1 |
| 4 | Live Ask passes no verifier, so even eliminations aren't semantically checked | `raphi_server.py:4599`, `react_loop.py:219` |
| 5 | No source links: the UI shows evidence text but never reads the evidence packets that hold URLs | `index.html:3451-3459`; no `retrieval_results` in the file |
| 6 | No tool timeout in the Ask path | `evidence_resolver` calls `call_tool` directly; earlier review, not re-run |
| 7 | The running server is stale | Section 1 |
| 8 | Ask reads the global portfolio, not the user's | `tool_executor.py:162` (portfolio questions only) |

## 6. NEXT STEPS

Target: **type "Does Duke Energy face a material downside risk?" and get one answer with working filing links.**

| # | Step | Files | Pass check |
|---|---|---|---|
| 1 | Commit and push (your action) | All uncommitted work | `git status` clean; branch on GitHub |
| 2 | Isolate the tests; fix the 8 repo failures | `tests/conftest.py`, `autonomy_controller.py`, `eval_logger.py`, stale tests | 0 failures, and no file outside the test temp folder changes |
| 3 | Resolve company names in Ask | `raphi_server.py`, `planner.py` | Duke Energy, Apple and Microsoft questions resolve to DUK, AAPL, MSFT |
| 4 | Give live risk questions the two fixed answers | `raphi_server.py`, `brain_dataset.py` | DUK question with local Qwen: at least 1 evidence item, 0 `gate_denied`. Tests plumbing only, not quality |
| 5 | Add tool timeouts and show source links | `evidence_resolver.py`, `index.html` | A hung tool becomes "unavailable" within 30 s; every cited item opens its SEC page |
| 6 | Restart and run the slice in a browser | No code | Cited answer with a working link. Repeat with Claude only if you approve the cost |
| 7 | Prove the target is learnable before training again: fix the label and split, then run a simple statistical baseline | `ground_truth.py`, `trajectories.py`, new baseline script | At least 200 held-out questions, no shared company IDs; balanced accuracy above 50% with its 95% interval excluding 50%. If not, change the question |

Waiting for approval of a step before any code changes.
