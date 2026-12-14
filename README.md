# RAPHI

RAPHI is an agentic AI for financial research.

It takes a question, plans which data sources to query, collects evidence across SEC filings, market data, and ML signals, evaluates whether the evidence is sufficient, and returns a cited, grounded response. It runs locally — no third-party cloud required for data retrieval.

---

## Workflow

```mermaid
flowchart TD
    A([User Query]) --> B{Input Guardrail}

    B -->|Identity / General| C([Natural Response])
    B -->|Out of Scope| D([Redirect])
    B -->|Finance Query| E[Perceive and Classify Intent]

    E --> F[Build Tool Plan]
    F --> G[Execute Tools]

    subgraph Data Sources
        G --> T1[SEC Filings\nEDGAR Live API]
        G --> T2[Market Data\nYahoo Finance]
        G --> T3[ML Signal\nXGBoost + GB + GraphSAGE]
        G --> T4[News and Web]
        G --> T5[Portfolio Snapshot]
    end

    T1 & T2 & T3 & T4 & T5 --> H[Collect and Evaluate Evidence]
    H --> I[Reflect]

    I -->|Pass| J[Synthesize Answer]
    I -->|Conflict or missing data| F

    J --> K[Output Guardrail]
    K --> L([Response to User])
```

---

## Components

| Component | File | What It Does |
|---|---|---|
| API Server | `backend/raphi_server.py` | FastAPI + A2A server on port 9999. Entry point for all queries and the chat UI. |
| MCP Tool Server | `backend/raphi_mcp_server.py` | Exposes RAPHI's tools via Model Context Protocol for external agent use. |
| Agent Loop | `raphi/orchestrators/agent_loop.py` | Orchestrates the full pipeline — perceive, plan, execute, reflect, answer. |
| Planner | `raphi/orchestrators/planner.py` | Classifies intent, extracts tickers, builds the tool execution plan. |
| Tool Executor | `raphi/orchestrators/tool_executor.py` | Runs each tool step with per-tool timeouts and Firecrawl fallback chain. |
| Reflector | `raphi/orchestrators/reflector.py` | Checks whether results are sufficient. Detects signal conflicts and missing provenance. |
| Research Workflow | `raphi/workflows/research_workflow.py` | End-to-end pipeline: plan, execute, reflect, evidence collection, recommendation governance. |
| Trending Workflow | `raphi/workflows/trending_stocks_workflow.py` | Discovers trending tickers from live market screeners. No hardcoded defaults. |
| SEC Data | `backend/sec_data.py` | Local SEC EDGAR database — 9,460+ companies, 16 quarters (2022 Q1 – 2025 Q4). |
| EDGAR Live | `backend/edgar_live.py` | Live EDGAR API — real-time filings, 8-K events, Form 4 insider transactions. |
| Market Data | `backend/market_data.py` | Live market quotes, fundamentals, and news via Yahoo Finance. |
| GNN Signal Engine | `backend/gnn_model.py` | GraphSAGE peer-influence model. Graph-neighbor signals using 2-layer SAGEConv. |
| Filing Classifier | `backend/filing_classifier.py` | Fine-tuned Qwen2.5 classifier: BUY / SELL / HOLD signal from SEC filing text. Falls back to Claude Haiku before local model is trained. |
| Guardrails | `backend/llm_guardrails.py` | Post-generation safety layer. Softens overconfident language, enforces risk framing, validates memo schema. |
| Graph Memory | `backend/graph_memory.py` | Durable memory store. Persists research context and interaction history across sessions. |
| Knowledge Graph | `backend/knowledge_graph.py` | Neo4j graph of companies, sectors, peers, and GNN-derived correlations. |
| Eval Harness | `backend/eval_harness.py` | Automated evaluation of response quality — citation presence, signal coverage, honesty checks. |

---

## How It Works

A query enters the system and is immediately classified into one of three categories: a general or identity question, a finance query, or something out of scope. Only finance queries proceed into the research pipeline.

For a finance query, the planner extracts tickers and classifies intent — SEC research, company analysis, model signal, portfolio risk, investment memo, or recommendation. Based on intent, it builds a specific set of tool steps.

Tools execute against live data sources. SEC filings come from the EDGAR API first, falling back to the local bulk database. Market data, news, and ML signals are fetched in parallel. The ML signal combines XGBoost and Gradient Boosting predictions with GraphSAGE peer-influence scores when the GNN model is trained.

Once results are collected, the reflector evaluates them. If a required tool failed, or if the price model and the filing classifier disagree on direction, the system marks the result as retryable and adjusts the plan — skipping failed steps, adding targeted follow-up calls — before re-running. This loop is bounded to a maximum of two attempts.

Evidence packets are assembled with freshness checks and citation links. For recommendation queries, a governance layer always downgrades to research-only output until a proper approval gate is configured.

The final response passes through the output guardrail before reaching the user.

---

## How to Run

**Requirements:** Python 3.11+

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r backend/requirements.txt

# 3. Set environment variables
# Create a file named .env in the repo root (it is gitignored) containing:
#   RAPHI_API_KEY=your-local-api-key
#   ANTHROPIC_API_KEY=your-anthropic-api-key
# Optional:
#   FIRECRAWL_API_KEY=your-firecrawl-api-key
#   NEO4J_URI=..., NEO4J_USER=..., NEO4J_PASSWORD=...
#   RAPHI_SESSION_SECRET=a-long-random-string
```

```bash
# 4. Start the server (from the repo root, with the virtual environment active)
uvicorn backend.raphi_server:app --host 127.0.0.1 --port 9999 --env-file .env
```

People sign in with Clerk: set CLERK_PUBLISHABLE_KEY, and RAPHI_SESSION_SECRET (separate from RAPHI_API_KEY), then open http://localhost:9999. Scripts and the MCP bridge use RAPHI_API_KEY. See DEPLOY.md for Clerk setup.

The server does not load `.env` by itself; `--env-file .env` is what makes `ANTHROPIC_API_KEY` and the other variables visible to it.

```bash
# 5. Open the UI
# http://localhost:9999
```

```bash
# 6. Run the test suite
pytest -q
```

The server runs on `127.0.0.1:9999`. The UI and REST API are served from the same process. The ReAct loop answers every question (Ask, `/api/agentic/query`, chat).

### Configuration flags

| Variable | Default | Effect |
|---|---|---|
| `RAPHI_REACT_LOOP` | on | The ReAct hypothesis-elimination loop is the agentic engine. Set to `0` (or `false`/`no`/`off`) to use the deprecated legacy rule-based pipeline. |
| `RAPHI_LEGACY_CHAT_AGENTIC` | off | Deprecated. Set to `1` to put the old chat pipeline back on `/api/chat`, which otherwise runs the ReAct loop. |
| `RAPHI_LEGACY_A2A` | off | Deprecated. Set to `1` to serve the retired A2A agent swarm routes (`POST /`, `/.well-known/*`). |
| `RAPHI_FIRECRAWL` | off | Set to `1` to let `web_research` use Firecrawl (paid credits) when the citation index has nothing. |
| `RAPHI_VERIFIER_MODEL` | `claude-haiku-5-5` | The small model that checks whether a quote refutes a hypothesis. |
| `CLERK_PUBLISHABLE_KEY` | unset | Clerk publishable key (`pk_test_…`/`pk_live_…`). People sign in with Clerk; without it the page shows "sign-in is not set up". |
| `RAPHI_CLERK_ALLOWED_USERS` | unset | Comma-separated emails or Clerk user ids allowed to sign in. Unset: anyone your Clerk instance lets sign in. |
| `RAPHI_CLERK_AUTHORIZED_PARTIES` | this site | Origins a Clerk token's `azp` may name. Default: the origin of the request. |
| `RAPHI_IDP_ADMIN_SUBJECTS` | unset | Emails or Clerk user ids that get the `admin` role. Everyone else is `analyst`. |
| `RAPHI_SESSION_SECRET` | unset | Signs RAPHI's browser session cookie, issued by `POST /api/auth/clerk`. If unset, `RAPHI_API_KEY` is used. Set it to a value separate from `RAPHI_API_KEY`. |
| `RAPHI_RESEARCH_RATE_LIMIT_PER_MINUTE` | `5` | Research runs (`/api/agentic/query`, `/api/agentic/query/stream`) allowed per minute, per signed-in account (or per client IP when signed out). |
| `RAPHI_MAX_CONCURRENT_RUNS` | `3` | Research runs allowed at once across all users. Extra requests get 503 (or a "busy" stream error) instead of queueing. |

---

## What RAPHI Does Not Do

- **Does not execute trades.** RAPHI has no connection to any brokerage, exchange, or order management system.
- **Does not provide regulated financial advice.** Outputs are research context. They are not investment recommendations under any securities regulation.
- **Does not guarantee data accuracy.** Market data and SEC filings are retrieved from external sources. Verify independently before acting on any output.
- **Model signals are not trade instructions.** XGBoost, Gradient Boosting, and GraphSAGE signals are probabilistic research context — not entry or exit signals for live trading.
- **Does not guess when evidence is missing.** The ReAct hypothesis-elimination loop is the default agentic engine. Answers it cannot ground in retrieved evidence are returned as explicit UNCERTAIN results rather than guesses. The legacy rule-based pipeline remains only behind `RAPHI_REACT_LOOP=0` and is deprecated.
- **The local filing classifier requires training.** The fine-tuned Qwen2.5 model needs to complete the training run on GPU before it replaces the Claude Haiku fallback.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) for full terms.

Copyright 2026 alankit04
