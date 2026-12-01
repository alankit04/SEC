# RAPHI — Project Execution Map

**Audit date**: 2026-11-30  **Branch**: `audit-fixes` at `15f68a8`  
**Method**: read-only; no application code changed; no paid API calls made.  
**Labels**: `(V)` = verified (read in source, measured in a probe, or confirmed in a run record); `(A)` = assumed (not directly executed; derived from surrounding code).

---

## 0. Quick Summary

RAPHI is a FastAPI server + LangGraph ReAct orchestrator + 20-tool MCP layer, backed by Claude (default) or a local Qwen brain. The stated goal is: type a risk question → get a cited answer with live SEC filing links.

**Current state**: The ReAct loop runs and produces structured answers when given a scripted or local Qwen brain. The default Claude brain fails at every live call because the Anthropic credit balance is zero (V). No live Ask has produced a cited answer with working SEC filing links in this codebase (V: confirmed from eval_runs.jsonl — 1,598 rows, only 4 agentic, none with working source links).

---

## 1. Entry Points (V)

| Entry | File:line | Method | Active Path | Status |
|---|---|---|---|---|
| Ask — stream | `raphi_server.py:4623` | POST `/api/agentic/query/stream` | ReAct loop | **ACTIVE** — UI uses this exclusively |
| Ask — non-stream | `raphi_server.py:4617` | POST `/api/agentic/query` | ReAct loop | **ACTIVE** — same logic, JSON response |
| Chat | `raphi_server.py:3292` | POST `/api/chat` | `_chat_through_the_loop` | **ACTIVE** — UI never calls it |
| Memo | `raphi_server.py:3975` | POST `/api/memo/{ticker}` | One direct Claude call | **BROKEN** — returns 503 (no key) |
| MCP bridge | `raphi_server.py:369` | POST `/mcp` | 20 tools in-process | **ACTIVE** |
| MCP stdio | `raphi_mcp_server.py` | stdio launch | 20 tools | **ACTIVE** — needs RAPHI_INTERNAL_TOKEN |
| A2A swarm | `a2a_executor_v2.py` | POST `/` (retired) | (retired) | **DEAD** — returns 405; behind `RAPHI_LEGACY_A2A=1` |
| Old app | `backend/main.py` | 22 routes | (never imported) | **DEAD** — uvicorn command imports `raphi_server`, not `main` |

---

## 2. Feature Flags (V)

| Flag | Default | Effect when ON |
|---|---|---|
| `RAPHI_REACT_LOOP` | `1` | Routes Ask to ReAct loop (default) |
| `RAPHI_LEGACY_CHAT_AGENTIC` | `0` | Routes `/api/chat` to legacy agent loop + direct Anthropic stream |
| `RAPHI_LEGACY_A2A` | `0` | Mounts A2A swarm routes (Claude Agent SDK) |
| `RAPHI_FIRECRAWL` | `0` | Enables Firecrawl web research (credits exhausted) |
| `RAPHI_BRAIN` | `claude` | `claude` / `qwen` / `scripted` |
| `RAPHI_VERIFIER_MODEL` | `claude-haiku-5-5` | Brain for EntailmentVerifier (needs key) |
| `RAPHI_EVIDENCE_TIMEOUT_S` | `30` | Per-fetch timeout in evidence resolver |
| `RAPHI_EVIDENCE_CACHE` | unset | File-backed evidence cache |
| `RAPHI_PROMPT_CACHE` | unset | Anthropic prompt-cache header |
| `RAPHI_CLAUDE_TIMEOUT_S` | unset | Claude API call timeout |
| `RAPHI_CHAT_MAX_RETRIES` | unset | Chat retry limit |

**Critical test-suite conflict (V)**: `tests/conftest.py` sets `RAPHI_REACT_LOOP=0`, `RAPHI_LEGACY_CHAT_AGENTIC=1`, `RAPHI_LEGACY_A2A=1`. Most route tests exercise **legacy paths**; the production ReAct path is under-covered.

---

## 3. Full Ask Execution Chain (V — 238 functions traced with sys.setprofile)

```
Request
  → TokenAuth (raphi_server.py:320)              [RAPHI_API_KEY check]
  → agentic_query_stream:4623
    → sanitize_user_input:633                     [CP1 injection check → HTTP 400]
    → _run_agentic:4683
      → classify_input_bucket                     [CP1: general / research / recommendation]
           general  → greeting, no loop           [⚠ no output_guardrail key in response]
           research / recommendation → continues
      → _company_mentions:633                     [extract ticker mentions from text]
      → _resolve_react_tickers:4587               [validate tickers; none → INSUFFICIENT]
      → _select_agentic_runner:4565               [→ live wrapper + live_policy()]
      → apply_governance                          [⚠ intent="agentic" hardcoded → recommendation branch never fires]
      → run_react_loop:107  (react_loop.py)       [LangGraph, ITERATION_CAP=8, MAX_REQUESTS_PER_TURN=3]
          → reason:146
              → build_prompt (prompt_assembler.py)
              → brain.generate (factory.py:12 → ClaudeBrain / QwenBrain / ScriptedBrain)
              → parse_step (transcript_parser.py)
              → required_families (validity.py:78)
              → route_after_reason:661 → act OR finalize
          → act:505
              → refuse:408
                  → check_request (cp4_tool_gate.py)  [⚠ CP4 NOT wired on this path]
              → fetch:430
                  → evidence_resolver.resolve:98
                      → _ROUTES dispatch
                      → adapters: filing_text / filing_search / debt_and_leverage / news / web_research
                      → call_tool:140 (tool_executor.py)
                          → cache check
                          → _call_tool:160
                              → raphi_mcp_server.call_in_process:258
                                  → edgar_live.py / point_in_time.py / yfinance / etc.
              → record:438
                  → normalize_* (normalizer.py) → Evidence objects
                  → screen.guard_text:16 (CP3 retrieval gate)
                  → screen.find_duplicate:51
                  → evidence_sources:123 (normalizer.py)
                  → screen.numeric_conflicts:80
                  → validate_elimination
                      → rule_on_elimination:174 (validity.py)
                          → subject_match:92
                          → EntailmentVerifier.judge:124   [⚠ calls Claude Haiku — also needs key]
                      → rule_on_support:209
          → finalize:536
              → decide:53 (decision.py) → CONCLUDED / WEIGHED / INSUFFICIENT
              → concluded_text / weighed_text / insufficient_text (answer_text.py)
              → grounding (grounding.py)
              → record_outcome:540
      → apply_governance (again on final answer)
      → _apply_agentic_output_guardrail:4808      [CP2: llm_guardrails.validate_and_repair_response]
      → _log_agentic_run:4772
          → build_run_record (eval_logger.py)     [⚠ drops 'trajectory' field]
          → log_eval_run → _append_immutable_ledger → eval_runs.jsonl
    ← SSE events streamed back (step / token / done / error)
```

---

## 4. Mermaid Diagrams

### 4.1 Complete Execution Chain

```mermaid
flowchart TD
    classDef active fill:#1a7f37,color:#fff,stroke:#105928
    classDef partial fill:#9a6700,color:#fff,stroke:#7a5300
    classDef dead fill:#57606a,color:#fff,stroke:#3d444d
    classDef broken fill:#cf222e,color:#fff,stroke:#a40e26

    BROWSER["Browser · index.html"]

    subgraph MW["Middleware · raphi_server.py"]
        TAUTH["TokenAuth:320 — RAPHI_API_KEY"]
        SANIT["sanitize_user_input:633 — injection → 400"]
    end

    subgraph HANDLER["Ask Handler · raphi_server.py:4617-4808"]
        CLASS["classify_input_bucket — CP1\ngeneral / research / recommendation"]
        TICKERS["_resolve_react_tickers:4587\nno ticker → INSUFFICIENT"]
        RUNNER["_select_agentic_runner:4565\nlive wrapper + live_policy()"]
        GOV["apply_governance\nintent=agentic hard-coded\n⚠ recommendation never fires"]
        OGUARD["_apply_agentic_output_guardrail:4808\nCP2: validate_and_repair_response"]
        EVLOG["_log_agentic_run:4772\n→ eval_runs.jsonl 1598 rows"]
    end

    GREET["Greeting response — no loop"]

    subgraph REACT["ReAct Loop · react_loop.py:107 · RAPHI_REACT_LOOP=1 default"]
        REASON["reason:146\nbuild_prompt → brain.generate → parse_step"]
        ROUTENODE["route_after_reason:661"]
        ACT["act:505 — refuse:408 → fetch:430 → record:438"]
        FIN["finalize:536 — decide → answer_text → grounding"]
    end

    subgraph BRAINS["Brain · raphi/brain/"]
        BFACT["factory.py:12 — RAPHI_BRAIN"]
        BCLAUDE["ClaudeBrain\nCREDIT EXHAUSTED"]
        BQWEN["QwenBrain — :8080 / :8081\nRAPHI_BRAIN=qwen"]
    end

    subgraph EVPIPE["Evidence Pipeline · raphi/evidence/"]
        RESOL["evidence_resolver.py:98\n_ROUTES dispatch · 30s timeout"]
        ADAPT["adapters.py\nfiling_text / filing_search / debt\nnews (empty) / web (off)"]
        CTOOL["tool_executor.py:140\ncall_tool → cache → call_in_process"]
        MCPS["raphi_mcp_server.py — 20 tools"]
        EDLV["edgar_live.py"]
        PIT["point_in_time.py:336\nXBRL bounded to as_of"]
        YFIN["yfinance — news returns empty"]
        NORM["normalizer.py — normalize_* → Evidence"]
        SCR["screen.py — guard_text(CP3)\nfind_duplicate · numeric_conflicts"]
        VALID["validity.py\nsubject_match + EntailmentVerifier\n⚠ verifier needs Claude key"]
        DEC["decision.py:53\nCONCLUDED / WEIGHED / INSUFFICIENT"]
    end

    BROWSER -->|"POST /api/agentic/query/stream"| TAUTH
    TAUTH --> SANIT
    SANIT --> CLASS
    CLASS -->|"general"| GREET
    CLASS -->|"research / recommendation"| TICKERS
    TICKERS -->|"no ticker"| EVLOG
    TICKERS -->|"ticker found"| RUNNER
    RUNNER --> GOV
    GOV --> REACT

    REASON --> BFACT
    BFACT --> BCLAUDE
    BFACT -.->|"RAPHI_BRAIN=qwen"| BQWEN
    REASON --> ROUTENODE
    ROUTENODE -->|"needs evidence"| ACT
    ROUTENODE -->|"done or cap"| FIN

    ACT --> RESOL
    RESOL --> ADAPT
    ADAPT --> CTOOL
    CTOOL --> MCPS
    MCPS --> EDLV
    MCPS --> PIT
    MCPS --> YFIN
    CTOOL --> NORM
    NORM --> SCR
    SCR --> VALID
    VALID -->|"ruling"| ACT

    FIN --> DEC
    FIN --> OGUARD
    OGUARD --> EVLOG
    EVLOG -->|"SSE events"| BROWSER

    class BROWSER,TAUTH,SANIT,CLASS,TICKERS,RUNNER,GOV,OGUARD,EVLOG active
    class REASON,ROUTENODE,ACT,FIN,RESOL,ADAPT,CTOOL,MCPS,EDLV,PIT,NORM,SCR,VALID,DEC active
    class GREET active
    class BCLAUDE broken
    class BQWEN partial
    class YFIN partial
```

### 4.2 Orchestration Paths (Feature Flags)

```mermaid
flowchart LR
    Q["User question"]

    subgraph ASK["POST /api/agentic/query"]
        FLAG1{"RAPHI_REACT_LOOP"}
        REACT_PATH["ReAct loop\nreact_loop.py\nDEFAULT"]
        LEG_PATH["Legacy pipeline\nagent_loop → planner →\nresearch_workflow → reflector\nOutputs state dump, not NL"]
    end

    subgraph CHAT["POST /api/chat"]
        FLAG2{"RAPHI_LEGACY_\nCHAT_AGENTIC"}
        CHAT_REACT["_chat_through_the_loop\nDEFAULT — UI never calls"]
        CHAT_LEG["Legacy swarm +\ndirect Anthropic stream"]
    end

    subgraph MEMO["POST /api/memo/{ticker}"]
        MEMO1["One direct Claude call\n503 — no key"]
    end

    subgraph A2A_BOX["A2A Swarm (retired)"]
        FLAG3{"RAPHI_LEGACY_A2A"}
        A2A_RUN["a2a_executor_v2.py\nClaude Agent SDK · max_turns=2\n6 figma tools missing"]
        A2A_405["POST / → 405 DEFAULT"]
    end

    Q --> ASK
    Q -.->|"UI never calls"| CHAT
    Q -.->|"UI calls for memo"| MEMO

    FLAG1 -->|"=1 DEFAULT"| REACT_PATH
    FLAG1 -->|"=0"| LEG_PATH
    FLAG2 -->|"=0 DEFAULT"| CHAT_REACT
    FLAG2 -->|"=1"| CHAT_LEG
    FLAG3 -->|"=0 DEFAULT"| A2A_405
    FLAG3 -->|"=1"| A2A_RUN
```

### 4.3 Evidence Pipeline

```mermaid
flowchart TD
    REQ["EvidenceRequest\nkind · subject · focus · discriminates"]

    ROUTES{"_ROUTES dispatch\nevidence_resolver.py"}

    FT["filing_text\n10-K / 10-Q text\n→ edgar_live.search_filings"]
    FS["filing_search\nFulltext EDGAR\n→ search_filings_fulltext"]
    DL["debt_and_leverage\nXBRL + ratios\n→ point_in_time.debt_as_of:336"]
    NW["news\nyfinance.Ticker.news\n⚠ returns empty list"]
    WR["web_research\nFirecrawl search\nRAPIHI_FIRECRAWL=0 — OFF"]
    LP["latest_periods\nxbrl_fundamentals baseline"]

    TExec["tool_executor.py:140\ncall_tool → cache → call_in_process\n→ raphi_mcp_server"]

    subgraph NORM_BOX["Normalization · normalizer.py"]
        NF["normalize_filing"]
        ND["normalize_debt"]
        NFS["normalize_filing_search"]
        NN["normalize_news"]
        NW2["normalize_web"]
        NT["normalize_tool"]
    end

    subgraph SCR_BOX["Screening · screen.py"]
        GT["guard_text:16 — CP3 retrieval gate"]
        DD["find_duplicate:51 — dedup"]
        NC["numeric_conflicts:80 — flag contradictions"]
    end

    subgraph VAL_BOX["Validation · validity.py"]
        SM["subject_match:92\nticker / company families"]
        EV["EntailmentVerifier.judge:124\nHaiku LLM check\n⚠ needs Claude key"]
        RE["rule_on_elimination:174\nruling: SUPPORTED / REJECTED"]
        RS["rule_on_support:209"]
    end

    REQ --> ROUTES
    ROUTES --> FT
    ROUTES --> FS
    ROUTES --> DL
    ROUTES --> NW
    ROUTES --> WR
    ROUTES --> LP

    FT --> TExec
    FS --> TExec
    DL --> TExec
    NW --> TExec
    WR --> TExec
    LP --> TExec

    TExec --> NORM_BOX
    NORM_BOX --> SCR_BOX
    SCR_BOX --> VAL_BOX
```

### 4.4 Frontend / Backend Communication (V)

```mermaid
flowchart LR
    subgraph BROWSER_BOX["index.html — 4,090 lines"]
        SEND["sendChat:3629\nPOST /api/agentic/query/stream"]
        READ["readAgenticStream:3605\nEventSource SSE consumer"]
        RENDER["renderAgenticResult:3425\nShows CONCLUDED / WEIGHED / INSUFFICIENT"]
        SOURCES["Sources list\nshows ev_N ids\n⚠ no URL links — source_url not surfaced"]
        MEMO_UI["fetchSSEMemo:2971\nPOST /api/memo/{ticker}"]
    end

    subgraph SSE_BOX["SSE Event Types (stream path)"]
        E_STEP["step — {type, action, observation}"]
        E_TOKEN["token — {text}"]
        E_DONE["done — {outcome, final_answer, sources, evidence}"]
        E_ERR["error — {message}"]
    end

    subgraph ROUTES_BOX["raphi_server.py routes"]
        R_STREAM["POST /api/agentic/query/stream:4623\nSSE via queue + thread"]
        R_QUERY["POST /api/agentic/query:4617\nnon-streaming JSON"]
        R_MEMO["POST /api/memo/{ticker}:3975\nSSE — 503 no key"]
        R_HEALTH["GET /api/health:1096\ncomponent status JSON"]
        R_SETTINGS["GET/PUT /api/settings:4440,4521"]
        R_MCP["POST /mcp:369 — tool bridge"]
        R_AUTH["POST /api/auth/login:421\nloopback only — Docker blocks it"]
    end

    SEND --> R_STREAM
    MEMO_UI --> R_MEMO
    R_STREAM --> E_STEP
    R_STREAM --> E_TOKEN
    R_STREAM --> E_DONE
    R_STREAM --> E_ERR
    E_DONE --> READ
    READ --> RENDER
    RENDER --> SOURCES
```

---

## 5. Component Status Table (V = verified, A = assumed)

| Component | File | Status | Notes |
|---|---|---|---|
| FastAPI server | `raphi_server.py` (4,856 lines) | ACTIVE | Running on :9999 but stale — started Nov 23, 26 source files are newer (V) |
| ReAct loop | `react_loop.py` (687 lines) | ACTIVE | LangGraph, 8 iters, 3 fetches/turn (V) |
| Brain — Claude | `brain/claude.py` | **BROKEN** | Anthropic credit exhausted; every call fails (V) |
| Brain — Qwen | `brain/qwen.py` | PARTIAL | Needs `RAPHI_BRAIN=qwen` + server on :8080/:8081; trained model is one-sided (V) |
| Brain — scripted | `brain/scripted.py` | ACTIVE | Test/probe use only (V) |
| Evidence resolver | `evidence_resolver.py` | ACTIVE | Dispatches to 6 adapters; 30s timeout thread (V) |
| Evidence adapters | `evidence/adapters.py` | ACTIVE | filing_text / filing_search / debt / news (empty) / web (off) (V) |
| Normalizer | `evidence/normalizer.py` | ACTIVE | Converts raw tool output to Evidence objects (V) |
| Screen | `evidence/screen.py` | ACTIVE | guard_text (CP3) / dedup / numeric_conflicts (V) |
| Validity | `orchestrators/validity.py` | PARTIAL | subject_match works; EntailmentVerifier.judge needs live Claude (V) |
| Decision | `orchestrators/decision.py` | ACTIVE | CONCLUDED / WEIGHED / INSUFFICIENT (V) |
| Answer text | `orchestrators/answer_text.py` | ACTIVE | Formats final answer string (V) |
| Prompt assembler | `orchestrators/prompt_assembler.py` | ACTIVE | Builds brain prompt from state (V) |
| Transcript parser | `orchestrators/transcript_parser.py` | ACTIVE | Parses brain output to Step (V) |
| Grounding | `orchestrators/grounding.py` | ACTIVE | Anchors claims to evidence (V) |
| State | `orchestrators/state.py` | ACTIVE | Mutable loop state; `model_signals` only populated by legacy path (V) |
| Governance node | `orchestrators/governance_node.py` | PARTIAL | `intent="agentic"` hard-coded at `raphi_server.py:4692`; recommendation branch never fires; `model_signals` always empty on ReAct path (V) |
| Input guardrail | `guardrails/input_guardrail.py` | ACTIVE | CP1 — classifies query bucket (V) |
| LLM guardrails | `guardrails/llm_guardrails.py` | ACTIVE | CP2 — validates/repairs output (V) |
| Retrieval guardrail | `guardrails/retrieval_guardrail.py` | ACTIVE | CP3 — guard_text wired at `tool_executor.py:240` (V) |
| CP4 tool gate | `orchestrators/cp4_tool_gate.py` | PARTIAL | Wired on A2A path only; not on ReAct path (V) |
| MCP server | `raphi_mcp_server.py` | ACTIVE | 20 tools, in-process or HTTP; `stock_detail` / `sec_filings` truncate at 8,000 chars → invalid JSON to external MCP (V) |
| Tool executor | `orchestrators/tool_executor.py` | ACTIVE | Cache, Firecrawl fallback (off), CP4 not wired (V) |
| edgar_live | `edgar_live.py` | ACTIVE | EDGAR/SEC API; fulltext search fixed (V) |
| point_in_time | `point_in_time.py` | ACTIVE | XBRL/debt bounded to as_of (V) |
| Legacy agent loop | `raphi/agent_loop.py` | LEGACY | Behind `RAPHI_REACT_LOOP=0`; outputs state dump not NL (V) |
| Planner | `raphi/planner.py` | LEGACY | Behind `RAPHI_REACT_LOOP=0` (V) |
| Reflector | `raphi/reflector.py` | LEGACY | Flags `missing_model_provenance` even when ml_signal ran (V) |
| Research workflow | `raphi/workflows/research_workflow.py` | LEGACY | Behind `RAPHI_REACT_LOOP=0`; only place model_signals is populated (V) |
| A2A executor | `backend/a2a_executor_v2.py` | DEAD | POST / → 405; 6 `figma_*` tools in ALLOWED_TOOLS that don't exist (V) |
| A2A server | `backend/a2a_server.py` | DEAD | Never imported by uvicorn command (V) |
| Main (old app) | `backend/main.py` | DEAD | 636 lines, 22 routes; never imported (V) |
| Citation index | `raphi/memory/citation_index.py` | **BROKEN** | Write fails: `citation_fts` missing column `user_scope` (V) |
| Graph memory | `raphi/memory/graph_memory.py` | DEAD | Re-export stub only (V) |
| Citation tools | `raphi/tools/citation_tools.py` | DEAD | Orphan stub (V) |
| Tokenizer | `raphi/tokenizer/` | DEAD | BPE/corpus/gpt4; not imported anywhere in serving path (V) |
| Neo4j graph | `knowledge_graph.py` | DEAD | `neo4j` package missing; not running (V) |
| GNN model | `raphi/ml/gnn_model.py` | PARTIAL | `torch` missing; numpy-sage fallback runs (V) |
| XGBoost/ML | `raphi/ml/` | PARTIAL | `.model_cache` has 13 models; ml_signal tool works (V) |
| LoRA adapter | `data/finetune/mlx_adapter/` | PARTIAL | Trained 300 iters; one-sided — predicts NOT_MATERIAL for all inputs (V) |
| Brain Lab | `backend/finetune/brain_lab.py` | ACTIVE | Offline HTML report at `data/finetune/lab/` (V) |
| Firecrawl | `backend/firecrawl_client.py` | DEAD | `RAPHI_FIRECRAWL=0`; credits exceeded (V) |
| Docker / Neo4j | `docker-compose.demo.yml` | PARTIAL | Defined but not running (V) |
| `.claude/launch.json` | — | DEAD | Points to nonexistent `server.js` and `a2a_server.js` (V) |
| `.claude/agents/` | 5 agent defs | DEAD | A2A swarm retired; `RAPHI_LEGACY_A2A=0` (V) |

---

## 6. Data Flow: Evidence → Citations → Answer

```
1.  Brain emits:  "Action: filing_disclosure\n
                   Action Input: subject=MSFT; focus=risk factors; discriminates=H1,H2"
2.  act()     →   refuse():408        [CP4 NOT wired; check_request runs but gate is no-op]
3.  fetch()   →   evidence_resolver.resolve(request)   [30 s timeout thread]
4.             →  adapter (e.g. filing_text)
5.             →  call_tool → call_in_process → edgar_live.search_filings / xbrl_fundamentals
6.  record()  →   normalize_filing() → Evidence(id, observation_text, tier, status, source_url, …)
7.             →  guard_text() [CP3]  →  find_duplicate()  →  evidence_sources()  →  numeric_conflicts()
8.  Next prompt: "Observations so far:\n  ev_1: [filing_disclosure | focus: risk factors] …"
9.  Brain emits:  "H1 [eliminated] obs=ev_1 span='…adverse…'"
10. record()  →   rule_on_elimination(state, H1, "ev_1", span, policy)
                    → subject_match()          [ticker/company family match]
                    → EntailmentVerifier.judge()  [⚠ Haiku LLM call — also needs key]
                    → Ruling(verdict=SUPPORTED / REJECTED, reason)
11. finalize()→   decide(state) → Decision(outcome=CONCLUDED, evidence_ids=["ev_1"], …)
12.           →   concluded_text() / weighed_text() / insufficient_text()
13.           →   grounding()           [anchor claims to source citations]
14. CP2       →   _apply_agentic_output_guardrail → validate_and_repair_response
15. UI done   →   renderAgenticResult()
16.           →   Sources list shows "ev_1"       [⚠ source_url NOT surfaced — no SEC link]
```

**Citation gap**: `evidence_sources()` in `normalizer.py:123` extracts `source_url` into the evidence packet. The SSE `done` event carries `sources` and `evidence`. The UI's `renderAgenticResult:3425` reads `evidence` and renders `ev_N` ids in `<code>` tags but never reads `source_url`. Evidence packets have real EDGAR URLs but they never reach the page.

---

## 7. Failure Points and Fallbacks

| # | Component | Failure | Fallback | State |
|---|---|---|---|---|
| F1 | ClaudeBrain | Credit exhausted → all Claude calls fail | None | 🔴 BROKEN — every live Ask fails |
| F2 | EntailmentVerifier | Needs Claude Haiku (also dead) | SemanticVerifier in legacy/tests only | 🔴 Verifier calls also fail |
| F3 | Citation index write | `citation_fts` missing `user_scope` column | Silently fails; reads succeed on copy | 🔴 BROKEN |
| F4 | Follow-up questions | `history` param accepted but unused — every follow-up → greeting | None | 🔴 BUG (`react_loop.py:107` — history accepted, never used) |
| F5 | Company name resolution | "Apple's latest 10-K" → `no_valid_ticker` | None — `_company_mentions` lookup not wired to Ask | 🔴 BUG |
| F6 | Governance recommendation | `intent="agentic"` hardcoded at `:4692` | Never fires | 🟡 SILENT MISS |
| F7 | `model_signals` on ReAct | Only populated by `research_workflow.py:119` (legacy) | governance always sees empty list on ReAct path | 🟡 SILENT MISS |
| F8 | Running server stale | Nov 23 start, 26 files newer | Restart required | 🟡 STALE |
| F9 | UI source links | `ev_N` ids shown; `source_url` not surfaced in `renderAgenticResult` | None | 🔴 BUG |
| F10 | Memo | Needs Anthropic key | Returns 503 | 🔴 (same as F1) |
| F11 | news adapter | yfinance.Ticker.news returns `[]` | Returns empty evidence | 🟡 DATA GAP |
| F12 | web_research | Firecrawl credits exceeded | `RAPHI_FIRECRAWL=0` — off | 🔴 OFF |
| F13 | General queries | No `output_guardrail` key in response dict | KeyError in callers that expect it | 🟡 PARTIAL |
| F14 | Portfolio | Global `PortfolioManager` (not per-user) | None — Ask reads global portfolio | 🟡 DESIGN GAP |
| F15 | MCP truncation | `stock_detail` / `sec_filings` truncated at 8,000 chars → invalid JSON to external MCP clients | None | 🟡 BUG |
| F16 | torch missing | GNN uses numpy-sage fallback | numpy-sage works | 🟡 DEGRADED |
| F17 | neo4j / psycopg missing | Knowledge graph unavailable | In-memory fallback; `psycopg` in `requirements.txt` but not installed | 🟡 DEGRADED |
| F18 | conftest legacy flags | Tests run `RAPHI_REACT_LOOP=0` by default | 12 test files override with `setenv` | 🟡 TEST GAP |
| F19 | SQL injection in portfolio.json | `'; DROP TABLE--` present in positions | Sanitized at API boundary | 🟡 DATA |
| F20 | A2A figma tools | 6 `figma_*` tools in ALLOWED_TOOLS that don't exist in MCP | A2A not running | 🟡 (A2A retired) |
| F21 | CP4 not on ReAct | `cp4_tool_gate.py` check runs but gate is no-op on this path | Only wired on A2A path (`a2a_executor_v2._scoped_tool_guard`) | 🟡 GAP |

---

## 8. Project Health

### 8.1 Tests (V)

- **1,154 passed, 0 failed** — branch `audit-fixes`, 2026-11-30 (68 s, 95 test files)
- **Conftest default**: `RAPHI_REACT_LOOP=0`, `RAPHI_LEGACY_CHAT_AGENTIC=1`, `RAPHI_LEGACY_A2A=1`  
  → Most route tests exercise **legacy paths**; production ReAct path is under-tested
- **12 test files** override flags with `setenv`
- **Test isolation gap**: ~7 ledger rows and 1 run file added per run; 1,574 run files accumulated
- **eval_runs.jsonl**: 1,598 rows; 1,209 legacy-chat (May 2026, `claude-opus-4-5`); only **4 agentic** rows; 297 test-polluted

### 8.2 Git State (V)

| Item | Value |
|---|---|
| Branch | `audit-fixes` at `15f68a8` |
| Ahead of origin/main | 33 commits (`origin/main` = `660bad4`, dated 5 June 2026) |
| Untracked | `REFACTOR_RESULTS.md`, `PROJECT_EXECUTION_MAP.md`, `PROJECT_EXECUTION_MAP.mmd` |
| Other branches | `backup-before-undo`; tag `backup/pre-deattribution` |
| Push status | Blocked — no GitHub login configured |
| Running server | Started Nov 23; 26 source files newer than the running process |

### 8.3 .claude/agents/ (V)

| Agent | Model | Status | Notes |
|---|---|---|---|
| `memo-synthesizer` | claude-opus-4-5 | DEAD | A2A retired; `RAPHI_LEGACY_A2A=0` |
| `market-analyst` | (see def) | DEAD | Same |
| `sec-researcher` | (see def) | DEAD | Same |
| `ml-signals` | (see def) | DEAD | Same |
| `portfolio-risk` | (see def) | DEAD | Same |

### 8.4 MCP Tools (V — 20 tools verified callable in-process)

- All 20 tools reachable via `call_in_process`
- `stock_detail` and `sec_filings`: truncated at 8,000 chars → **invalid JSON** to external MCP clients
- `web_citations`: returns "no results" (citation index write bug, F3)
- External MCP clients: need running server + `RAPHI_INTERNAL_TOKEN`
- A2A `ALLOWED_TOOLS`: lists 6 `figma_*` tools that don't exist in MCP (V)
- `mmdc` (Mermaid CLI) not installed; Mermaid diagrams in this file were not locally validated

### 8.5 Unused / Dead Code (V)

**Unreachable from server or MCP server** (static import graph):
- `backend/a2a_server.py` — not imported by any active entry point
- `backend/a2a_test_client.py` — standalone test script
- `backend/main.py` — 636 lines, 22 routes; completely bypassed
- `backend/hooks/` — 4 files; not registered in `.claude/settings.json`
- `raphi/memory/citation_index.py`, `graph_memory.py` — re-export stubs
- `raphi/tools/citation_tools.py` — orphan stub
- `raphi/tokenizer/bpe.py`, `corpus.py`, `gpt4.py` — not imported
- `script.py`, `scripts/run_eval_harness.py`, `scripts/run_release_gates.py` — offline CLIs

**Dead Python functions** (single internal reference or none):
`a2a_executor_v2._tool_guard`, `edgar_live.get_recent_8k`, `edgar_live.get_form4_transactions`, `eval_harness.evaluate_run_record`, `eval_logger.verify_immutable_ledger`, `brain_dataset.build_split`, `user_data_store.is_valid_identity_component`, `user_data_store.append_jsonl`

**Dead JS functions** (index.html, never called):
`searchSEC`, `saveWatchlist`, `resolveSafeChatTicker`, `revealRaphiKey`, `rotateRaphiKey`

### 8.6 Data / Storage State (V)

| Item | State |
|---|---|
| `eval_runs.jsonl` | 1,598 rows; 4 agentic; 297 test-polluted; eval passed 151/1,279 |
| `data/eval_runs/` | 1,586 run files |
| `memory.json` | 731 KB (local JSON fallback; Neo4j not configured) |
| `portfolio.json` | Contains `'; DROP TABLE--` garbage position (sanitized at API layer) |
| `settings.json` | watchlist = ASST, PLTR |
| `.model_cache/` | 13 ticker models + `gnn_state.pkl` (Nov 30) |
| Citation index | 37 sources (NVDA ×36 + ASST); write fails (F3) |
| Review queue | Has items (not drained) |
| `data/finetune/` | `behaviour_sft.jsonl` (180 lessons), `lab/` (Brain Lab), `mlx_adapter/` (trained LoRA) |

---

## 9. Distance from Intended Product

**Intended product**: Type "Does Duke Energy face a material downside risk?" → one cited answer with working SEC filing links.

| Requirement | Status | Root Cause |
|---|---|---|
| Question accepted by API | ✅ Works | — |
| Ticker resolved from symbol (DUK) | ✅ Works | — |
| Ticker resolved from company name | ❌ Fails | `_company_mentions` lookup not wired to Ask path (F5) |
| Brain generates hypotheses | ❌ Fails live | Claude credit exhausted (F1) |
| Brain generates hypotheses (Qwen) | ❌ Partial | Qwen 7B can't form hypotheses without task-specific prompting; trained model is one-sided (V) |
| SEC evidence fetched | ✅ Works | — |
| Evidence semantically validated | ❌ Partial | subject_match works; EntailmentVerifier needs Claude (F2) |
| Decision reached | ✅ Works | With scripted brain: CONCLUDED / WEIGHED / INSUFFICIENT |
| Answer formatted and returned | ✅ Works | — |
| Answer displayed in UI | ✅ Works | — |
| **SEC filing links shown** | ❌ Missing | UI shows `ev_N` ids; `source_url` not surfaced (F9) |
| Follow-up questions | ❌ Broken | `history` param ignored; every follow-up → greeting (F4) |
| Memo feature | ❌ Broken | Returns 503 — no Claude key (F10) |
| News evidence | ❌ Empty | yfinance returns `[]` (F11) |
| Web research | ❌ Off | Firecrawl credits exceeded (F12) |
| Running server = current code | ❌ Stale | 26 newer files; needs restart (F7) |

**Primary blocker**: Anthropic API credit is exhausted. Topping up credit would immediately unblock Claude brain, EntailmentVerifier, and Memo. The UI source-link gap (F9) and history-ignored bug (F4) are independent and fixable without credit.

**Minimum viable path to one working cited answer**:
1. Top up Anthropic credit (or use local Qwen with improved prompting)
2. Fix company name resolution — wire `_company_mentions` lookup to `_resolve_react_tickers`
3. Surface `source_url` from evidence packets in `renderAgenticResult:3425`
4. Restart server on current code with `--reload`

---

## Appendix A: CI / Deployment (V unless noted)

| Item | State |
|---|---|
| `.github/workflows/ci.yml` | Exists; never run — branch unpushed; CI uses Python 3.13; local is 3.14 |
| `docker-compose.demo.yml` | Defined; Neo4j service defined but not running |
| Local server | Running on :9999, started Nov 23 — stale |
| Brain Lab HTTP | Running on :8765 (`python3 -m http.server`) |
| Qwen base server | Running on :8080 (MLX, untrained `default_model`) |
| Qwen trained server | Running on :8081 (MLX, LoRA adapter loaded) |
| Neo4j | Not running; `neo4j` package not installed |

## Appendix B: Key Environment Variables

```
RAPHI_API_KEY             Server auth token (unprotected if unset)
ANTHROPIC_API_KEY         Claude brain key (exhausted)
RAPHI_BRAIN               claude|qwen|scripted  (default: claude)
RAPHI_REACT_LOOP          1=ReAct (default) / 0=legacy
RAPHI_LEGACY_A2A          0=retired A2A (default)
RAPHI_LEGACY_CHAT_AGENTIC 0=default / 1=legacy swarm
RAPHI_FIRECRAWL           0=off (default; credits exceeded)
RAPHI_VERIFIER_MODEL      claude-haiku-5-5 (also needs key)
RAPHI_EVIDENCE_TIMEOUT_S  30
NEO4J_URI / NEO4J_USER    Neo4j (not running; package missing)
```

---

*Probe scripts: `/private/tmp/.../scratchpad/audit2/` (graph.py, routes.py, e2e.py, legacy.py, dead.py, stdio.py, render.py + JSON outputs). No application code was modified during the audit.*
