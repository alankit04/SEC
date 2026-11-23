# RAPHI — Project Overview (Context Primer)

> Purpose of this document: give another AI (or a new engineer) a complete, accurate
> mental model of what RAPHI is, the problem it solves, how it works end to end, and —
> honestly — what is and isn't finished. Written to be pasted into a fresh session as
> grounding context. It does not hide the rough edges; a primer that pretends the
> system is perfect just produces confident wrong answers downstream.

---

## 1. What RAPHI is, in one paragraph

RAPHI is a **local-first agentic AI platform for financial research** over SEC/EDGAR
data. You ask it a question about a public company ("Is AAPL's supply-chain
concentration a material risk?", "Compare NVDA and AMD revenue trends", "Should I
be worried about this 10-K?"), and it reasons like an analyst: it forms competing
hypotheses, pulls real evidence from SEC filings, market data, and ML models, and
returns a conclusion **grounded in cited, verbatim evidence** — not a vibes-based
LLM guess. The differentiator is not "an LLM that talks about stocks"; it is a
system engineered so that every conclusion is traceable to a real source span, and
so that the model **cannot silently hallucinate** an elimination or a citation.

## 2. The problem being solved

General LLMs answer financial questions fluently and are frequently, invisibly
wrong: they invent numbers, treat scary-sounding boilerplate as material risk, and
cite sources that don't say what they claim. For financial decisions that failure
mode is unacceptable. RAPHI's thesis:

- **Reasoning must be grounded.** Every claim that changes a conclusion must quote a
  verbatim span from a real retrieved document, or it is rejected.
- **Reasoning must be disciplined.** The system reasons by *elimination* over
  competing hypotheses, so it converges on an answer for a stated reason rather than
  pattern-matching to a plausible-sounding one.
- **The hard judgment is materiality.** The core intellectual task is deciding
  whether a disclosed risk is *financially material* versus *boilerplate* or
  *already mitigated* — which requires fusing filing language with financial data
  (revenue concentration, margins, size), not reading the filing alone.

## 3. The single most important thing to understand: there are TWO engines

RAPHI currently contains **two separate agentic systems** that share a data/tool
layer but are not unified. Any statement about "how RAPHI works" must specify which.

### Engine A — the multi-agent subagent swarm (Claude Agent SDK + A2A)
- Entry point: `backend/a2a_executor_v2.py`, served over Google's **A2A**
  (Agent-to-Agent) protocol via `backend/a2a_server.py`.
- Runs on Anthropic's **Claude Agent SDK**.
- Uses **6 subagents** (see §6) in a hub-and-spoke pattern: one orchestrator
  (`memo-synthesizer`) fans out to 4 specialists in parallel, then synthesizes.

### Engine B — the owned ReAct brain (RAPHI's own orchestration)
- Located in `raphi/orchestrators/`.
- Does **not** use the 6 subagents. It is a single reasoning brain in a loop.
- Two variants:
  - `agent_loop.py` — a *deterministic* pipeline (perceive → classify intent →
    classify risk → onboard tickers → build plan → execute → reflect).
  - `react_loop.py` — the newer *owned ReAct brain*: a LangGraph
    hypothesis-elimination loop with a replaceable model behind a strict boundary.
    **This is the differentiated, grounded engine and the strategic direction.**

**Both engines call the same 20 MCP tools underneath.** They are not wired
together; unifying them onto one spine is the primary open architectural task.

## 4. Data layer (what RAPHI actually knows)

- **Local SEC/EDGAR dataset:** ~9,457 companies, 15 quarters (2022Q1–2025Q4) of
  XBRL financials and filing metadata.
- **Live EDGAR:** on-demand full filing text fetch (`backend/edgar_live.py`,
  `get_filing_text`) and full-text search.
- **Market data:** prices, fundamentals, news (via the market tools; yfinance-backed).
- **ML models:** XGBoost/LSTM ensemble trading signals with SHAP attribution; a
  **GraphSAGE** GNN (SAGEConv — graph attention was deliberately rejected) for
  relational/supply-chain signals.
- **Neo4j knowledge graph:** company relationships / graph memory
  (`backend/knowledge_graph.py`, `graph_memory.py`).
- **Web:** Firecrawl search/scrape for live external context, with citation tracking.

## 5. The MCP tool layer — exactly 20 tools, 1 server

All served by `backend/raphi_mcp_server.py` (the `raphi` MCP server). This is the
shared substrate both engines call.

| Group | Tools |
|---|---|
| Market (3) | `market_overview`, `stock_detail`, `stock_news` |
| SEC – local (4) | `sec_filings`, `sec_search`, `sec_universe`, `sec_industries` |
| ML / GNN (4) | `ml_signal`, `gnn_signal`, `gnn_status`, `gnn_train` |
| Portfolio (2) | `portfolio_snapshot`, `portfolio_alerts` |
| Memory (2) | `memory_status`, `memory_retrieve` |
| EDGAR – live (2) | `edgar_live_filings`, `edgar_search_fulltext` |
| Web (3) | `firecrawl_scrape`, `firecrawl_search`, `web_citations` |

The server adds caching metadata and TTLs per tool, and versions data by
`(tool, scope, data_version)`. Individual agents are scoped to a *subset* of these
20 — e.g. `memo-synthesizer` sees only 5.

## 6. The agent layer (Engine A) — 6 subagents

Defined in `.claude/agents/*.md`.

| Agent | Role |
|---|---|
| **memo-synthesizer** | Orchestrator. Receives "analyze TICKER", dispatches specialists via the `Task` tool in parallel, synthesizes a BUY/SELL/HOLD memo (via the `investment-memo` skill). |
| market-analyst | Price, technicals, fundamentals, news sentiment. |
| sec-researcher | 10-K/10-Q analysis, XBRL financials, filing comparisons. |
| ml-signals | XGBoost/LSTM predictions + SHAP feature attribution. |
| portfolio-risk | VaR, Sharpe, alpha, P&L attribution, risk alerts. |
| data-validator | Standalone ETL QA (validates `dashboard_data.js` after ETL runs — not part of the memo flow). |

Orchestration shape:
```
User / A2A client
   └─ memo-synthesizer            (conductor)
        ├─ market-analyst         (specialist, parallel)
        ├─ sec-researcher
        ├─ ml-signals
        └─ portfolio-risk
             └─ each calls its scoped MCP tools → backend/data
```

## 7. The owned ReAct brain (Engine B) — how it actually works

This is the heart of the differentiated system. Flow through `raphi/orchestrators/`:

1. **Prompt assembly** (`prompt_assembler.py`): builds a model-independent prompt
   teaching a strict grammar — restate the user's real `Need:`, list 2–4
   falsifiable `Hypotheses:`, each turn request the single piece of evidence that
   best separates open hypotheses, update statuses, and finish with one `Answer:`.
   Every elimination must quote a verbatim span. The prompt lists the **evidence
   ontology** (not tool names) the brain may request.

2. **The Brain boundary** (`raphi/brain/`): the single most important abstraction.
   The loop talks ONLY to a `Brain` protocol —
   `generate(prompt, stops, max_tokens, temperature) -> BrainOutput(text, stop_reason)`.
   No model SDK type may cross this boundary; every model/transport failure surfaces
   as `BrainError`. Concrete brains (`claude.py`, a scripted test double in
   `scripted.py`) are lazy-imported. `factory.get_brain()` is the ONLY place model
   choice exists — swapping models = one new class + one factory line.

3. **The loop** (`react_loop.py`): built on **LangGraph** with nodes `reason → act →
   finalize`. `ITERATION_CAP = 8`. The brain reasons; when it emits an action, the
   loop resolves evidence, screens it, and feeds the observation back; when it emits
   an answer (or a lone hypothesis survives), it finalizes. Hypothesis statuses are
   `open | eliminated | strengthened`.

4. **Evidence resolution** (`evidence_resolver.py`): maps the brain's abstract
   evidence request (e.g. `filing_disclosure`) to concrete MCP tools. For filings it
   fetches real EDGAR text (up to 120k chars) and extracts focus-relevant passages.
   Returns `ResolvedEvidence(observation_text, packets)`. Evidence kinds:
   `filing_disclosure, financial_fundamentals, material_events, market_state,
   model_signal, portfolio_context`.

5. **Grounding** (`grounding.py`): deterministic anti-hallucination.
   `validate_elimination` requires (a) the cited observation exists and (b) the
   quoted span is literally present in it — turning "did the model make this up?"
   into a substring test. `validate_answer` requires the final answer to cite only
   observations that actually changed a hypothesis's status. A `SemanticVerifier`
   (an LLM judge that confirms a span actually bears on the hypothesis) is defined
   here too.

## 8. Guardrails — four control planes

Safety wraps the pipeline (input untrusted, model powerful inside, output
untrusted):
- **CP1 – input gate** (`input_guardrail.py`): classifies/sanitizes the incoming
  query and routes it.
- **CP2 – output gate** (`llm_guardrails.py`): validates/repairs the final response.
- **CP3 – retrieval gate** (`retrieval_guardrail.py`): screens external tool output
  before it reaches the brain (wired at `tool_executor.py`).
- **CP4 – tool gate** (`cp4_tool_gate.py` on the ReAct route;
  `_scoped_tool_guard` on the A2A/SDK route): screens every tool request
  (valid subject, budget, caps) before it executes.

## 9. End-to-end data flow (ReAct engine)

```
Query
  └─ CP1 input gate (sanitize + route)
       └─ ReAct brain loop (LangGraph)
            ├─ reason: brain emits Need / Hypotheses / Update / Action
            ├─ CP4 tool gate screens the evidence request
            ├─ evidence_resolver → MCP tool → real SEC/market/ML data
            ├─ CP3 retrieval gate screens the observation
            ├─ grounding: verbatim-span check on every elimination
            └─ finalize: grounded Answer (or lone-survivor synthesis)
       └─ governance + CP2 output gate
  └─ Answer + citations (+ run trace via eval_logger)
```

## 10. Honest state — what works and what doesn't

**Works and is validated:**
- The ReAct brain runs end-to-end, live-validated against real Claude
  (`claude-opus-4-8`) and real SEC/EDGAR. Grounded hypothesis-elimination works.
- ~284 tests green.
- The four guardrail planes are shipped.
- Real filing text does reach the brain when retrieval succeeds.

**Known gaps (verified in code — do not paper over these):**
1. **Two engines are disconnected.** The subagent swarm and the ReAct brain don't
   know about each other. Unifying onto one spine is the top structural task.
2. **Silent retrieval degradation.** In `evidence_resolver._resolve_filing`, if the
   filing-text fetch fails, it silently falls back to returning *metadata* (form,
   date, ticker) with no flag. The brain then reasons over metadata believing it's
   evidence. This should set a `degraded` flag, not fail silently.
3. **Passage extraction is keyword windows, not semantic.** `_extract_passages` does
   literal substring matching; if focus terms don't appear verbatim it falls back to
   the first 1500 chars (a 10-K's cover page). No embeddings/vector search exist
   (any claim of ChromaDB is false).
4. **Grounding is shallow.** `validate_elimination` only checks that a span is a
   literal substring — it does NOT check the span is *relevant* to the hypothesis.
   The `SemanticVerifier` that would check relevance **exists but is never called by
   the loop** (dead code, one wire away from live). The material/mitigated/
   boilerplate definitions are enforced by nothing.
5. **Materiality convergence is the open research problem**, not a tuning knob: the
   loop often can't cleanly separate "material" from "mitigated/boilerplate" because
   that requires deeper retrieval + fusion of financials, which the current
   evidence layer doesn't fully supply.

**Consequence:** model quality (e.g. using a frontier model as the brain) raises the
*ceiling* of judgment, but retrieval quality and the unwired semantic grounding set
where that ceiling actually sits. The brain and the evidence layer are coupled; you
cannot fix one without the other.

## 11. Model strategy (in flight)

- **Runtime brain:** currently Claude behind the Brain boundary. Candidates for
  swap-in include large API models (e.g. GLM-family MoE, DeepSeek) — these go in the
  *runtime brain* seat, accessed via API, not self-hosted.
- **Owned/fine-tuned brain (Phase B, exploratory):** a small self-hostable model
  (Qwen2.5-7B class) fine-tuned via QLoRA to potentially replace the API brain.
  Ground-truth labeling is done (real forward price outcome, beta-adjusted;
  ~99k scorable labels over a ~10k-stock universe). Trajectory generation +
  training are the remaining steps. Note: a 753B-class model is NOT a fine-tune
  target — it's a runtime-brain-via-API candidate only.

## 12. Tech stack

Python · LangGraph (ReAct control flow) · Claude Agent SDK + A2A protocol (subagent
engine) · MCP (tool layer) · XGBoost/LSTM + SHAP (signals) · PyTorch Geometric
GraphSAGE (GNN) · Neo4j (knowledge graph / graph memory) · Firecrawl (web) ·
FastAPI (server) · yfinance (market data). Eval/trace via `backend/eval_logger.py`.

## 13. Key files (fastest way to read the system)

| Concern | File |
|---|---|
| ReAct loop | `raphi/orchestrators/react_loop.py` |
| Prompt grammar | `raphi/orchestrators/prompt_assembler.py` |
| Transcript parsing | `raphi/orchestrators/transcript_parser.py` |
| Evidence resolution | `raphi/orchestrators/evidence_resolver.py` |
| Grounding / verifier | `raphi/orchestrators/grounding.py` |
| Model boundary | `raphi/brain/{interface,factory,claude,scripted}.py` |
| Tool gate (CP4) | `raphi/orchestrators/cp4_tool_gate.py` |
| Deterministic pipeline | `raphi/orchestrators/agent_loop.py` |
| Subagent executor (A2A) | `backend/a2a_executor_v2.py` |
| MCP tool server (20 tools) | `backend/raphi_mcp_server.py` |
| Subagent definitions | `.claude/agents/*.md` |

---

*Status as of this writing: Engine B (ReAct brain) Phase A complete, local and
uncommitted on `main`. The described gaps in §10 are real and verified in code.*
