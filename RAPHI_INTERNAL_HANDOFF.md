# RAPHI — Internal Technical Handoff

**Generated:** 2026-12-06  
**Branch:** `audit-fixes`  
**HEAD:** `8cf6139` ("docs: project execution map — verified end-to-end audit of RAPHI architecture")  
**Repo:** `/Users/alan/Desktop/SEC Data`  
**Server:** `backend/raphi_server.py` on port 9999  

---

## What RAPHI Is

Local-first agentic AI financial research system. Not a trading bot — research and signal context only.

| Component | Description |
|-----------|-------------|
| A2A + MCP | Agent-to-Agent + Model Context Protocol tool orchestration |
| Claude Agent SDK | Agentic routing via `a2a_executor_v2.py` |
| SEC EDGAR | 16 quarters (2022Q1–2025Q4), 9,460+ companies, ~54.9M data points |
| XGBoost + LSTM + GraphSAGE | Price signal models |
| Fine-tuned local LLM | Qwen2.5-7B for classification (in progress — Phase B) |
| Durable graph memory | Citation indexing, deterministic guardrails |

**Three execution paths:**
1. Raw `client.messages.stream` chat
2. SDK agentic loop `a2a_executor_v2.py` (the "smart" path, black box, can't run own model)
3. Deterministic `/api/agentic/query` → `research_workflow.py` → now replaced by `react_loop.py` (Phase A)

---

## Git Status (as of 2026-12-06)

**Branch:** `audit-fixes`, 34 commits ahead of `660bad4` (the external handoff's assumed base).  
**Uncommitted files (16 modified, 1 untracked):**

| File | Status |
|------|--------|
| `backend/citation_index.py` | staged |
| `backend/raphi_server.py` | unstaged |
| `backend/static/index.html` | unstaged |
| `raphi/orchestrators/react_loop.py` | unstaged |
| `tests/conftest.py` | staged |
| `tests/test_agentic_api.py` | staged |
| `tests/test_agentic_route_default.py` | staged |
| `tests/test_ask_page_render.py` | unstaged |
| `tests/test_input_guardrail.py` | staged |
| `tests/test_output_guardrail.py` | staged |
| `tests/test_raphi_ai_system_e2e.py` | staged |
| `tests/test_raphi_server_chat_agentic.py` | staged |
| `tests/test_raphi_server_live_surfaces.py` | unstaged |
| `tests/test_research_only_language.py` | staged |
| `tests/test_ui_no_hardcoded_content.py` | unstaged |
| `tests/test_ui_polish_fixes.py` | unstaged |
| `REFACTOR_RESULTS.md` | untracked |

**Files that exist locally but are NOT on `main`:**
- `raphi/orchestrators/react_loop.py` ✓ (the whole Phase A brain — local/uncommitted)
- `backend/crypto_p384.py` ✗ (patch adds this)
- `backend/ai_firewall.py` ✗ (patch adds this)
- `raphi/orchestrators/evidence_resolver.py` ✓ (note: in `raphi/orchestrators/`, not `backend/`)

---

## Full Session History

### Sessions 1–2 (Pre-audit + Full Audit)

**Session 1:** `raphi/` orchestration package was fully written but completely stranded — no server endpoint called any of it. Every agentic query returned 404.

**Session 2:** 77 issues found (6 Critical, 19 High, 34 Medium, 18 Low). All C1–C6 and H1–H19 fixed.

**Critical fixes:**
| ID | File | Fix |
|----|------|-----|
| C1 | `raphi_server.py` | Added `POST /api/agentic/query` — entire raphi/ pipeline was unreachable |
| C2 | `ticker_registry.py` | `GraphMemory` class didn't exist → switched to `get_graph_memory()` factory |
| C3 | `evidence_collector.py` | Called non-existent methods → converts `state.retrieval_results` directly |
| C4 | `agent_loop.py` | Stub returned `[Stub] Agentic loop ran` to real users → wired `run_research_workflow` |
| C5 | `graph_memory.py` | `export_user_data`/`delete_user_data` unreachable (bad indent inside static method) |
| C6 | `tests/` | All agentic tests returned 404 (resolved by C1) |

### Session 3 — Medium Fixes + Fine-Tune Pipeline

Fixes: M1 (duplicate call), M3 (dynamic quarters), M5 (filesystem-driven quarter discovery), M22 (per-tool timeouts + Firecrawl fallback chain + required tool abort).

Fine-tune classifier pipeline built (6 files):
- `backend/finetune/label_builder.py` — builds JSONL training data (event study + triple barrier)
- `backend/finetune/train.py` — QLoRA fine-tuning on Qwen2.5-3B-Instruct
- `backend/filing_classifier.py` — inference wrapper (local model or Claude Haiku fallback)
- `raphi/orchestrators/tool_executor.py` — ml_signal tool runs FilingClassifier
- `raphi/orchestrators/reflector.py` — detects price vs filing signal disagreement → retryable
- Self-correction loop: M19 (`_apply_plan_changes`/`_clear_failed_results`/retry) + M20 (reflector populates `suggested_plan_changes`)

### Session 4 — label_builder Rewrite

Complete rewrite of label math from raw return + fixed threshold to industry-standard event study:
1. Alpha = stock 21-day return − SPY 21-day return
2. Pre-event vol = std of 20 daily returns before filing
3. Horizon vol = `daily_vol × √21`
4. Z-score = alpha / horizon_vol
5. Triple barrier (Lopez de Prado): walk days 1–21, label when first barrier hit (+1.5σ → MATERIAL risk flag, -1.5σ → no-risk, day 21 → hold)

8 bugs fixed including a critical 16× inflation bug (`daily_vol × √(21/252)` → `daily_vol × √21`).

Also in session 4: entire UI removed (dashboard, landing site, package.json, generate_dashboard_data.py).

### Session 5 — 40-Ticker Pilot

- 430 records written, 22 skipped (all too-recent 2026 filings needing 21-day window)
- yfinance thread-safety bug found and fixed (`_yf_lock = threading.Lock()`)
- sp500 full run deferred to June 10 (waiting for all 2026 windows to close)

### Session 6 — Neo4j Knowledge Graph Phase 1+2

- `DEFAULT_WATCHLIST` removed from settings
- Neo4j knowledge graph built in `knowledge_graph.py` (Phase 1 + 2)

### Session 7 — Bug Sweep

- M27–M34 all fixed
- 206 tests passing
- 3 orphan re-export stubs identified (M13/M14/M17)
- M4/M6–M9/M11/M15/M16/M21 confirmed already resolved

### Session 8 — Architecture Audit + ReAct Design

Honest assessment: two disconnected systems, missing LLM brain. The deterministic agentic route's `final_answer` was an f-string of state fields (the "state-dump bug") — never called an LLM.

Designed the ReAct Brain (Phase A):
- LangGraph hypothesis-elimination loop
- Replaceable Brain interface (`Brain.generate(prompt, stops) -> BrainOutput`)
- Evidence-ontology action space (not a tool list)
- Anti-hallucination via verbatim-span grounding

### Session 9 — Phase A ReAct Brain Complete

**All 14 TDD tasks (0–13) implemented. 284 tests green. ALL LOCAL/UNCOMMITTED on main (HEAD 660bad4).**

Files created:
| Task | Files |
|------|-------|
| T0 | `langgraph` dep, `raphi/brain/__init__.py` |
| T1 | `raphi/orchestrators/state.py` += `Hypothesis`, `EvidenceRequest`, `ReasonStep`, new WorkflowState fields |
| T2 | `raphi/brain/interface.py` (`Brain` Protocol, `BrainOutput`, `BrainError`) |
| T3 | `raphi/brain/scripted.py` (ScriptedBrain) + `raphi/brain/factory.py` (get_brain, lazy) |
| T4 | `raphi/orchestrators/transcript_parser.py` |
| T5 | `raphi/orchestrators/grounding.py` (citation_exists, span_grounded, validate_elimination, validate_answer, SemanticVerifier) |
| T6 | Lifted `call_tool` to module scope; `raphi/orchestrators/evidence_resolver.py` |
| T7 | `raphi/orchestrators/cp4_tool_gate.py` |
| T8 | `raphi/orchestrators/prompt_assembler.py` |
| T9 | `raphi/orchestrators/react_loop.py` (LangGraph loop) |
| T10 | `raphi/orchestrators/governance_node.py` |
| T11 | `raphi/brain/claude.py` (ClaudeBrain, anthropic lazy in generate) |
| T12 | `raphi/orchestrators/trajectory.py`; `backend/eval_logger.py` += trajectory |
| T13 | `backend/raphi_server.py` += `_select_agentic_runner()` with `RAPHI_REACT_LOOP=1` env flag |

**Live-validated end-to-end** against real Claude (claude-opus-4-8) + real SEC/EDGAR. Loop runs end-to-end, eliminates wrong hypotheses on grounded cited filing evidence, verbatim-span check accepts real eliminations and rejects fabricated ones.

**5 post-plan fixes from live runs:**
1. `ClaudeBrain` no longer forwards `temperature` (400 error on claude-opus-4-8)
2. `evidence_resolver.py` — `filing_disclosure` now fetches actual filing TEXT via `get_filing_text()`, not just metadata
3. `cp4_tool_gate.py` — `MAX_PER_KIND` 2→3, `MAX_TOTAL_REQUESTS` 8→10
4. `prompt_assembler.py` — added MATERIALITY nudge
5. `react_loop.py` — `ITERATION_CAP` 6→8; lone-survivor finalize added

---

## Guardrails — Four Control Planes

### CP1 — Input Entry Gate ✅ SHIPPED
- File: `backend/input_guardrail.py`
- `classify_input_bucket(query) -> "finance" | "general"`
- No LLM. Finance signals: SEC/filing/10-k, market/price/stock, portfolio/var/sharpe, tickers.
- Wired: `/api/agentic/query` right after `sanitize_user_input()`
- General → short-circuits with RAPHI intro message (never enters loop)

### CP2 — Output Gate ✅ SHIPPED
- In `backend/raphi_server.py`
- `_apply_agentic_output_guardrail(state)` runs `validate_and_repair_response()`
- Finance path only. Surfaces report as `data["output_guardrail"]`

### CP3 — Retrieval Gate ✅ SHIPPED
- File: `backend/retrieval_guardrail.py`
- `screen_retrieval_result(tool_name, result)` — recursively screens for injection patterns
- Wired: `raphi/orchestrators/tool_executor.py:240`
- Reuses `security._INJECTION_RE`. Numbers/bools/None pass unchanged.

### CP4 — Tool Gate ◐ PARTIAL
- EXISTS on A2A/SDK path (`a2a_executor_v2.py` `_scoped_tool_guard` + `allowed_tools` + `max_turns=2`)
- DEFERRED on ReAct route — port `_scoped_tool_guard` as CP4 for `react_loop.py` when brain is production-ready

---

## Phase B — Own Brain "Beat Claude" Experiment

### Design B
- Per-(ticker, as_of) question: "Does this ticker face material downside risk over next 12 months?"
- Ground truth = real forward price outcome (beta-adjusted abnormal return vs SPY, 1.5σ vol-scaled barrier)
- 3-arm controlled experiment: Claude / base Qwen-7B / tuned Qwen-7B, all through SAME ReAct loop, scored vs ground truth

### Full Labeling DONE
- 10,368 tickers × 15 anchors = 99,153 scorable labels
- MATERIAL: 22,015 (22.2%) / NOT_MATERIAL: 77,138 (77.8%)
- Output: `data/finetune/ground_truth_labels.jsonl` (12 MB)

### Steps Built (all LOCAL/UNCOMMITTED)

| Step | File | Status |
|------|------|--------|
| 1 | `backend/finetune/ground_truth.py` | DONE — beta-adjusted labeling |
| 2 | `backend/finetune/brain_dataset.py` | DONE — 65-ticker experiment split |
| 3 | `backend/finetune/trajectories.py` + `raphi/brain/recording.py` | DONE — RecordingBrain, generate/build-sft |
| 4 | `backend/finetune/train_brain.py` | DONE — PEP 723 uv script, TRL 1.19 SFTTrainer, QLoRA |
| 5 | `backend/finetune/scoreboard.py` | DONE — 3-arm eval (claude/qwen/qwen:<model>) |
| Local path | `backend/finetune/local_brain.py` | DONE — MLX local server on :8080 |
| Brain Lab | `backend/finetune/brain_lab.py` | DONE — offline HTML report |
| Behaviour lessons | `backend/finetune/behaviour_lessons.py` | DONE — 180 lessons |

### Local Qwen LoRA Training Results (this session)
- **Training:** 2000 iterations, final val loss 0.018, adapter at `data/finetune/clf_adapter/`
- **Exam (clf_exam1):** 58% accuracy, MATERIAL recall 24% (up from 0%), NOT_MATERIAL recall 91%
- **Previous baseline (300-step imbalanced):** accuracy 35%, MATERIAL recall 0%, NOT_MATERIAL recall 70%
- **Cause of remaining gap:** lessons imbalanced (numbers→NOT_MATERIAL 30 vs →MATERIAL 12)

### Universe (as of 2026-11-29)
- Switched from 65-ticker experiment to ALL 8,282 labelled tickers
- `trajectories.universe_split()`: 80/20 split BY COMPANY → 6,626 train / 1,656 held-out
- `TUNING_QUESTIONS` (6 questions used for rule tuning) always excluded from exam

---

## Recent Refactor — Evidence Contract (2026-11-30)

Branch `audit-fixes`, 33+ unpushed commits. New files committed:

```
raphi/evidence/
  contract.py     — EvidencePolicy, EvidenceResult
  adapters.py     — normalize raw tool output to EvidenceResult
  normalizer.py
  screen.py
  passages.py
  result.py
raphi/orchestrators/
  validity.py     — elimination validity (subject match, entailment verifier)
  decision.py     — CONCLUDED | WEIGHED | INSUFFICIENT
tests/golden/     — golden trace tests
```

**Status:** P1–P4 + D1 committed. P5 (eval comparison) blocked by Anthropic credit ($0.505 of $2 used, credit exhausted).

**Known finding:** a rejected elimination discards the whole step including evidence requests (Boeing lost 6 of 8 turns to this). Legacy `agent_loop`/`planner`/`reflector` removal deferred until parity proven.

**Firecrawl:** credits exceeded. Off unless `RAPHI_FIRECRAWL=1`.

**Web research:** `backend/web_research.py` committed. Allow-list tiers 1/2, Firecrawl v2, max 2/run, cached subject+focus+day, live only.

---

## 833 Tests (current suite)

```
tests/conftest.py blocks writes to real data (redirect guard)
tests/test_agentic_api.py
tests/test_agentic_route_default.py
tests/test_ask_page_render.py
tests/test_input_guardrail.py        — CP1
tests/test_output_guardrail.py       — CP2
tests/test_retrieval_guardrail.py    — CP3
tests/test_raphi_ai_system_e2e.py
tests/test_raphi_server_chat_agentic.py
tests/test_raphi_server_live_surfaces.py
tests/test_research_only_language.py
tests/test_ui_no_hardcoded_content.py
tests/test_ui_polish_fixes.py
tests/test_react_loop.py             — incl. test_hallucinated_elimination_is_rejected
tests/test_brain_*.py                — brain interface / scripted / claude / boundary guard
tests/test_grounding.py              — 7 cases incl. 2 adversarial
tests/test_cp4_tool_gate.py          — 7 cases
tests/test_evidence_resolver.py
tests/test_transcript_parser.py
tests/test_prompt_assembler.py
tests/test_governance_node.py
tests/test_trajectory_capture.py
tests/test_brain_lab.py
tests/test_local_brain.py
tests/test_behaviour_lessons.py
tests/test_scoreboard.py
tests/test_train_brain.py
tests/test_trajectory_generation.py
tests/golden/                        — golden trace fixtures
8 unrelated tests (consistently failing, pre-existing)
```

---

## Pending / Blockers

| Item | Blocker |
|------|---------|
| P5 eval comparison (old vs new evidence contract on Boeing/Nvidia/Duke/MSFT) | Anthropic credits exhausted |
| Phase B step 3 live run (Claude trajectories ~$0.40/question) | No credits + explicit no-spend rule |
| Phase B step 4 HF Jobs GPU training | Requires uploading SFT data to HF (user must approve) |
| Phase B step 5 scoreboard live run | Credits + Inference Endpoint |
| sp500 full label run | Was June 10 2026; check if completed |
| CP4 tool gate on ReAct route | Need user to approve wiring `_scoped_tool_guard` into `react_loop.py` |
| Lone-survivor convergence (material vs actively-mitigated) | Deeper retrieval/reasoning problem; not knob-tuning |
| SemanticVerifier wired into live loop | Built + fixture-tested; not yet used by `react_loop.py` |
| Push audit-fixes to origin | `osxkeychain` has no GitHub login; user must run `git push` |
| Legacy `agent_loop`/`planner`/`reflector` removal | Deferred until refactor parity proven |

---

## Key Architecture Decisions (Permanent)

| Decision | Reason |
|----------|--------|
| Brain interface is `Brain.generate(prompt, stops) -> BrainOutput` text in/out only | Makes Claude 100% replaceable; zero-anthropic-import guard enforced by test |
| LangGraph drives control flow only; WorkflowState lives in closure | LangGraph reconstructs channel state between nodes and would drop live brain objects |
| Evidence ontology (kinds) not tool list | Abstracts retrieval intent from implementation; resolver maps kind+focus → concrete calls |
| GraphSAGE (SAGEConv) not GATConv | User rejected graph attention; do not propose GATConv |
| Watchlist empty until user populates it | Never inject hardcoded stock lists as fallback defaults |
| All crypto via `backend/crypto_p384.py` (P-384 only) | NIST secp384r1 for signing (ES384 JWT) + encryption (ECIES + AES-256-GCM); replaces HMAC/HS256/Fernet |
| Never read role/user/tenant from request headers in route code | Security rule from B13 |
| New pydantic request bodies: `extra="forbid"` | Security rule from B13 |
| Session token HttpOnly only; never in JavaScript-readable scope | Security rule from C9 |
| No inline `<script>` or `on*=` attributes | CSP rule from C9 |
| Firecrawl off unless `RAPHI_FIRECRAWL=1` | Credits exceeded |
| Do not commit or push unless explicitly told | Standing user rule |
| No `Co-Authored-By: Claude` trailers | Standing user rule |

---

## File Map (non-obvious locations)

| Thing you're looking for | Actual path |
|--------------------------|-------------|
| ReAct loop | `raphi/orchestrators/react_loop.py` |
| Brain interface | `raphi/brain/interface.py` |
| Claude brain | `raphi/brain/claude.py` |
| Scripted brain (for tests) | `raphi/brain/scripted.py` |
| Brain factory | `raphi/brain/factory.py` |
| Evidence resolver | `raphi/orchestrators/evidence_resolver.py` |
| CP4 tool gate | `raphi/orchestrators/cp4_tool_gate.py` |
| Prompt assembler | `raphi/orchestrators/prompt_assembler.py` |
| Grounding checks | `raphi/orchestrators/grounding.py` |
| Governance node | `raphi/orchestrators/governance_node.py` |
| CP1 input gate | `backend/input_guardrail.py` |
| CP3 retrieval gate | `backend/retrieval_guardrail.py` |
| Evidence contract | `raphi/evidence/contract.py` |
| Elimination validity | `raphi/orchestrators/validity.py` |
| Decision rule | `raphi/orchestrators/decision.py` |
| Local MLX brain server | `backend/finetune/local_brain.py` |
| Brain Lab HTML report | `data/finetune/lab/brain_lab.html` |
| Behaviour lessons | `backend/finetune/behaviour_lessons.py` |
| Classifier adapter (trained) | `data/finetune/clf_adapter/` |
| Ground truth labels | `data/finetune/ground_truth_labels.jsonl` |
| Scoreboard results | `data/finetune/scoreboard/` |
| Trajectory generator | `backend/finetune/trajectories.py` |
| HF Jobs training script | `backend/finetune/train_brain.py` |
| Web research | `backend/web_research.py` |
| P-384 crypto (patch adds) | `backend/crypto_p384.py` |
| AI firewall (patch adds) | `backend/ai_firewall.py` |
| Security hardening | `backend/security.py` |

---

## Environment / Runtime

| Variable | Effect |
|----------|--------|
| `RAPHI_REACT_LOOP=1` | Routes `/api/agentic/query` through `react_loop.py` (default: legacy `research_workflow.py`) |
| `RAPHI_BRAIN=claude\|scripted\|qwen` | Which brain to use inside the loop |
| `RAPHI_PUBLIC_URL` | Agent card + MCP server base URL |
| `RAPHI_FIRECRAWL=1` | Re-enables Firecrawl (off by default, credits exceeded) |
| `RAPHI_EVIDENCE_CACHE` | Evidence cache for agentic route |
| `.env` file | Contains `ANTHROPIC_API_KEY` (never printed) |
| MLX brain server | Runs on `:8080`, model must be `"default_model"` for adapter to load |
| MLX trained brain server | Runs on `:8081` |

---

## What's Next (Recommended Order)

1. **Add Anthropic credits** — P5 eval, live Claude trajectories for Phase B, sp500 run if not yet done
2. **CP4 tool gate on ReAct route** — port `_scoped_tool_guard` from `a2a_executor_v2.py` into `react_loop.py`
3. **Wire SemanticVerifier into live loop** — it's built and fixture-tested, just not wired
4. **Rebalance behaviour lessons** — MATERIAL recall stuck at 24%; cause is imbalanced lessons (numbers→NOT_MATERIAL 30 vs →MATERIAL 12)
5. **Phase B step 3 live run** — Claude trajectories to build SFT data (~$0.40/question, user must approve)
6. **Phase B step 4** — HF Jobs GPU training (requires uploading to HF private repo, user must approve)
7. **Legacy removal** — delete `agent_loop.py`, `planner.py`, `reflector.py` after proving `react_loop.py` parity
8. **Push `audit-fixes`** — user runs `git push` (osxkeychain blocks automated push)
