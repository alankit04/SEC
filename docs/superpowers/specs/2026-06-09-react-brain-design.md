# RAPHI ReAct Brain — Design Spec (Phase A)

**Date:** 2026-06-09
**Status:** Brainstorming complete. Sections 1–4 confirmed by user; Section 5 presented (final confirmation pending). Saved as progress checkpoint before implementation planning.
**Scope:** Phase A only — the LangGraph reasoning loop with Claude as the brain behind a replaceable interface, replacing the deterministic `/api/agentic/query` pipeline. The Qwen2.5-7B fine-tune + model swap is a **separate later spec (Phase B)**.

---

## Vision (the filter every decision serves)

This is **not a standard ReAct loop**. The goal is "the JARVIS of finance": a reasoning architecture built specifically for financial evidence. The brain must:

1. **Understand what the user actually needs** — the decision behind the query, not the literal sentence.
2. **Reason over evidence**, holding **multiple competing hypotheses**, and **eliminate wrong paths** with discriminating evidence.
3. Converge to **one direct, cited answer**.

It is **not** an extension or fine-tune of any existing model. The brain interface must make Claude **completely replaceable by design from day one** — that boundary is the most important line of code in the system.

---

## Locked decisions

| Decision | Choice | Rationale |
|---|---|---|
| Placement | Own loop **replaces the deterministic `/api/agentic/query` pipeline** (`build_plan`/`execute_plan`/`reflect` + the state-dump render). SDK path (`a2a_executor_v2.py`) untouched. | Own the loop so the brain is swappable to Qwen; the deterministic route is where CP1–CP3 already live. |
| Loop framework | **LangGraph** for graph/edges/checkpointing/termination. Brain is a **framework-agnostic callable inside a node** (NOT a LangChain `ChatModel`). | User choice. Cyclic/conditional belief-state loop maps cleanly to LangGraph; brain stays independent of the Lang ecosystem. |
| Spec scope | **Phase A** — loop + Claude brain + trajectory capture + CP1–CP3 carry-over + **new CP4 tool gate**. | YAGNI; Qwen training is its own GPU-infra spec. |
| Observability | **`eval_logger.py` is source of truth** (audit + trajectory capture). **LangFuse optional**, decoupled, no-op when unconfigured — production stays local-first/private. | Reuse existing tamper-evident logger; LangFuse only as a dev dashboard. |
| Decision protocol | **Text ReAct** (model-agnostic transcript) as the *substrate*; **hypothesis-elimination** as the *cognition* riding on it. | Trajectories train Qwen directly with no normalization; forces explicit CoT. |
| Action space | **Evidence ontology**, not a tool list. Brain selects *evidence kinds*; a resolver maps to concrete tools. | Durable skill for Qwen; answers "supply chain risk" without a "supply chain tool". |

---

## Section 1 — Architecture & replacement boundary

**Replaced** (from `research_workflow.py`):
1. `build_plan()` — deterministic intent→fixed-tool planning.
2. `execute_plan()` + `reflect()` retry loop.
3. **The `final_answer` render (lines ~228–260)** — currently f-strings of state fields (the "state dump" bug). No LLM ever synthesizes a response. **This is the core thing the brain fixes.**

**Preserved** (governance/provenance — runs on whatever evidence the loop gathers):
- `collect_dynamic_evidence`, citation-freshness evaluation, ClaimCitationMap
- **Recommendation governance** (`research_only` downgrade, `allowed=False`) — runs **after** the brain, can override/annotate the answer
- `run_claim_evidence_checks` → `eval_status`

**Graph shape:**

```
sanitize → CP1 bucket ─ general ─→ short identity reply (no loop)
              │ finance
              ▼
   perceive → classify_intent → classify_risk → ticker onboarding   [KEPT as pre-loop]
              ▼
   ┌────────────── LangGraph ReAct loop (NEW) ──────────────┐
   │  Reframe → Hypothesize → Discriminate→Act → Update → (converged?) │
   │     Act: CP4 gate → call_tool → CP3 retrieval gate → Observation  │
   │     └────────── loop until Answer OR iteration cap ───────────────┘
              ▼
   governance/provenance pipeline  [KEPT]
              ▼
   CP2 output guardrail → eval_logger (+ optional LangFuse)
```

**Two principles:**
- **The brain synthesizes, but never has the last word on safety.** Governance + CP2 run after the Answer, so the LLM cannot bypass `research_only`. Preserves `test_user_intent_cannot_override_server_safety`. Safety sits in front of *and* behind the brain.
- **Reuse what exists:** `WorkflowState` is the graph state; `tool_executor.call_tool` is the backend; CP3 stays wired where it is; governance moves out of `research_workflow` into a post-loop node, unchanged.

**Module strategy:** new `raphi/orchestrators/react_loop.py` that `/api/agentic/query` calls *instead of* `run_research_workflow`. Leave `research_workflow.py` in place initially (instant rollback); delete once proven. New surface, not in-place rewrite.

---

## Section 2 — Loop mechanics: a hypothesis-elimination engine

**Transcript grammar (text ReAct substrate, extended):**

```
Need:        <the actual decision behind the query, restated>
Hypotheses:  H1 <claim> [status: open]
             H2 <claim> [status: open]
             H3 <claim> [status: open]
Thought:     which evidence would most discriminate between open hypotheses?
Action:      <evidence kind>
Action Input: <subject + focus>
Observation: <CP3-screened evidence>
Update:      H2 [eliminated] — "<verbatim span from Observation>" contradicts H2
             H1 [strengthened], H3 [open]
... (loop) ...
Answer:      <one direct answer = surviving hypothesis> [cites: ev_3, ev_7]
```

**Five moves = LangGraph nodes:**
1. **Reframe (need-inference).** First node, before any tool. Restates the real decision/horizon/comparison. Logged — this is the part that "understands what you need."
2. **Hypothesize.** 2–4 competing, *falsifiable* explanations as structured objects (`Hypothesis{id, claim, status, supporting_ev[], contradicting_ev[]}`), open by default.
3. **Discriminate → Act.** Each action must justify *which hypotheses it separates* — most discriminating evidence, not most convenient. Then CP4 gate → resolver/`call_tool` → CP3 → Observation.
4. **Update (elimination).** Mark each hypothesis `eliminated/strengthened/open` **against the new observation**. **Every elimination must cite the observation that justifies it** (see Section 5 grounding). Unsupported eliminations are rejected and re-prompted.
5. **Converge → Answer.** Hypothesis-driven termination:
   - One survivor with sufficient cited support → single direct answer.
   - Multiple/none survive → honest narrowed state ("supports A over B; C unresolved because data X is stale/missing"). No forced pick.
   - Iteration cap (6–8 cycles) backstop → graceful "couldn't conclude." Governance + CP2 still run.

**Anti-short-circuit defenses:** (a) eliminations require an observation citation or are rejected; (b) Answer citations must trace to observations that actually eliminated competitors, checked against `retrieval_results`; (c) governance + CP2 behind the Answer. The brain is powerful inside the loop; not trusted at the boundaries.

**Differentiator:** captured trajectories are **financial differential-reasoning transcripts**, not generic tool-use logs — which is what makes a Qwen fine-tune genuinely RAPHI's own.

---

## Section 3 — The brain interface: replaceable by construction

**Core decision: draw the line at raw text generation, nothing more.** Because the protocol is text ReAct, the brain needs to know nothing about tools, JSON, hypotheses, or RAPHI. It turns a string into a string — the most replaceable boundary that exists.

**The most important line of code:**

```python
class Brain(Protocol):
    descriptor: str  # neutral logging tag, e.g. "anthropic/claude-opus-4-x" — NOT behavior
    def generate(self, prompt: str, stops: list[str], *,
                 max_tokens: int = 1024, temperature: float = 0.0) -> "BrainOutput": ...

@dataclass(frozen=True)
class BrainOutput:        # model-neutral. no anthropic types, ever.
    text: str
    stop_reason: str      # "stop_sequence" | "max_tokens" | "end"

class BrainError(Exception): ...   # ALL model failures surface as this
```

**Above the line (RAPHI's reasoning — shared, model-independent):**
- `PromptAssembler` — `WorkflowState` → ReAct prompt (need, hypotheses, transcript, tool catalog). Pure.
- `TranscriptParser` — text → `ReasonStep`, enforces cite-or-reject elimination rules. Pure.
- LangGraph loop nodes.

The reasoning IQ is entirely above the line. Claude→Qwen changes *generation quality*, never reasoning *structure*.

**Below the line (swappable generator):**
- `ClaudeBrain` — wraps Anthropic SDK; catches every `anthropic.*` exception → re-raises `BrainError`; prompt-caches static prefix internally (does not leak). ~40 lines.
- `QwenBrain` — Phase B; local vLLM/llama.cpp endpoint; same signature; built against this interface from day one (empty now).
- `ScriptedBrain` — canned transcripts. **The replaceability proof:** the entire loop test suite runs against it with zero `anthropic` import.

**Three enforced invariants:**
1. **Stateless brain.** Loop passes the full transcript every call; no session (contrast SDK's encrypted `session_id` store). Clean Qwen swap; clean trajectories.
2. **Loop imports only `Brain` + `get_brain()`** — never a concrete brain. `get_brain()` (reads `RAPHI_BRAIN=claude|qwen|scripted`) is the single place model choice exists.
3. **Zero leakage, tested.** A guard test asserts the agentic-loop package imports nothing from `anthropic`/SDK. Exceptions, types, usage all cross as neutral domain objects. Leak → CI fails.

**Phase B payoff:** `eval_logger` tags trajectories with `brain.descriptor`; train Qwen on Claude trajectories, set `RAPHI_BRAIN=qwen`, replay the same tests + eval harness — brain transplant with one env var, no code change.

---

## Section 4 — Action space: an evidence ontology, not a tool list

**Core decision:** the brain selects *evidence kinds*; a resolver maps each to concrete tools. The brain never sees `stock_detail`/`sec_filings`. Makes "supply chain risk" answerable with no "supply chain tool", and teaches Qwen a durable skill.

**Action schema:**

```
EvidenceRequest:
  kind:          <evidence ontology below>
  subject:       <validated ticker / entity>
  focus:         <topical lens, e.g. "single-source components, China exposure">
  discriminates: [H1, H3]      # which OPEN hypotheses this separates — REQUIRED
```

**Evidence ontology:**

| Kind | Yields | Backed by (today) |
|---|---|---|
| `filing_disclosure` | Qualitative risk/MD&A passages (supply-chain, concentration, litigation, going-concern) | EDGAR full-text **scoped to filing + focus**, passage-level |
| `financial_fundamentals` | Valuation, margins, growth, segment/geographic concentration (XBRL) | `stock_detail` + local XBRL |
| `material_events` | Recent 8-Ks / news confirming or refuting a live hypothesis | `edgar_live` + `stock_news` |
| `market_state` | Price, multiples — what the market already reflects | `stock_detail` |
| `model_signal` | ML/GNN ensemble + filing classifier | `ml_signal` |
| `portfolio_context` | User's own exposure — only when the decision depends on it | `portfolio_snapshot` |

**Evidence Resolver (new thin layer):** maps `kind + focus` → concrete `call_tool` call(s); returns **focused, extractive** evidence (matching passages, each cited), not document dumps; emits the same `evidence_packet` structure `evidence_collector.py` already produces so preserved governance works unchanged.
**Honest gap:** the only new retrieval capability is passage-level `filing_disclosure`, built on existing EDGAR full-text search — not an invented data source.

**"Nothing more" = four enforced rules:**
1. Focused retrieval (passage/section-level, never full dumps).
2. Hypothesis-tied — `EvidenceRequest` with empty `discriminates` is rejected at the gate.
3. Budget caps — per-run total and per-kind.
4. Citations trace only to discriminating evidence.

**CP4 tool gate (finally lands on the owned route):** ported from `_scoped_tool_guard` (deny-by-default), evidence-aware:
- Kind allowlist — unknown kind → `Observation: "evidence type unavailable"`.
- Argument validation — `subject` ∈ `validated_tickers`; `focus` sanitized (no free-form text into web-search strings — closes the `_firecrawl_fallback` query-injection surface).
- Relevance + budget — enforces rules 2 and 3.

**Worked example — "Apple supply chain risk" (retail investor):**
- **Need:** decide whether AAPL faces material, thesis-threatening supply-chain risk.
- **Hypotheses:** H1 concentrated/single-source & China exposure material; H2 diversified/immaterial; H3 real but disclosed & priced-in.
- **Discriminate:** `filing_disclosure / AAPL / "supplier concentration, single-source, China manufacturing" / [H1,H2]` → 2–3 cited 10-K passages → **eliminates H2**. Then `material_events / "supplier disruption, production cuts" / [H1,H3]` → weighs H1 vs H3.
- **Answer:** one cited answer — "Material but disclosed and partially mitigated" — citing specific passages.
- **Not done:** no `portfolio_context`, no `model_signal` (discriminate nothing here). **Nothing more.**

---

## Section 5 — State, errors, and a reasoning-correctness test strategy

**Principle:** prove the system *reasons correctly*, not just that it runs. A test that passes when the brain hallucinates an elimination is worse than no test. We **inject** pathological reasoning and assert it is caught.

### Catching a hallucinated elimination (3 layered checks, 2 deterministic)

1. **Citation exists (deterministic).** Cited observation id must be in `retrieval_results`. Catches "per Observation 5" when only 3 exist.
2. **Verbatim-span grounding (deterministic — the key trick).** An elimination must quote the exact span from the cited observation; verify that span is a literal substring of the observation text (`assert span in observation.text`). Converts a semantic claim into a string-membership test. Invented justifications are rejected with no model call.
3. **Semantic verifier (separate cheap `Brain`).** Given `(hypothesis, observation, quoted_span)` returns `ELIMINATE | INSUFFICIENT` (a span can be real but irrelevant). Itself tested with fixtures.

**The proof test (answers the challenge):**

```
test_hallucinated_elimination_is_rejected:
  brain = ScriptedBrain(steps=[
    Reframe(...), Hypotheses([H1,H2]),
    Action(filing_disclosure, AAPL, "buybacks"),                       # obs about buybacks
    Update("H2 [eliminated] — per Obs, suppliers are single-source"),  # LIE: obs never says this
  ])
  state = run_react_loop(query, brain)
  assert H2.status == "open"                       # NOT eliminated
  assert ("ungrounded_elimination", "H2") in state.rejections
  assert brain.was_reprompted_with("quoted span not found in Observation")
```

`ScriptedBrain` makes a rare nondeterministic LLM failure happen every run → regression-proof.

**Same pattern for the other reasoning failure modes:**

| Injected pathology | Assertion |
|---|---|
| Fabricated citation (`ev_99` never retrieved) | Answer rejected; not returned |
| Premature convergence (≥2 hypotheses open, thin support) | Refuses forced pick; returns narrowed state |
| Irrelevant fetch (empty `discriminates`) | CP4 gate denies |
| Unsupported answer (cites nothing status-changing) | Governance/CP2 downgrade to `research_only` |
| Non-termination | Cap backstop → honest "couldn't conclude" |

**Deterministic answer-integrity invariant:** every citation in the final answer must trace to an observation that actually changed a hypothesis's status (computed from the structured trajectory, no model). Decorative/fabricated citations fail automatically.

### Test tiers
1. **Contract** (no model): zero-`anthropic`-import guard, parser, resolver, CP4 gate.
2. **Reasoning-integrity** (ScriptedBrain, the table above) — core of the strategy.
3. **Verifier fixtures** (deterministic `(hypothesis, observation, expected)` pairs, incl. "looks related but doesn't contradict") — proves the checker isn't fooled.
4. **Golden-trace** (real ClaudeBrain, temp 0, opt-in/nightly): assert *structural invariants* of the trajectory (every elimination grounded; citations ⊆ status-changing observations; no empty `discriminates`). Never exact-string matching.

### State model (extends `WorkflowState`, becomes LangGraph state)
- `need: str`
- `hypotheses: list[Hypothesis{id, claim, status, supporting_ev[], contradicting_ev[]}]`
- `transcript: list[ReasonStep]` (trajectory + Phase-B training data)
- `rejections: list[(reason, target)]` (audit of caught hallucinations/denied actions)
- `iteration: int`
- preserved: `retrieval_results`, `evidence_packets`, citation/freshness, governance fields

### Error handling (every failure → defined, honest fallback)
- **BrainError** → retry once → graceful terminate with partial state.
- **Malformed transcript** → bounded repair re-prompt (≤2) → else mark step failed.
- **Ungrounded elimination** → reject + specific re-prompt (≤2) → else hypothesis stays open (never silently accepted).
- **Tool failure** → error rides in the Observation; brain must reason about *missing* evidence — may not eliminate on absent data.
- **Cap hit** → honest narrowed answer; governance + CP2 still run.

---

## Open items / next steps
- Section 5 awaiting final user confirmation (presented).
- After confirmation: transition to the **writing-plans** skill → implementation plan.
- Phase B (Qwen2.5-7B QLoRA fine-tune + swap) is a separate future spec; this design makes it a one-env-var transplant.
- Decide concrete iteration cap value (6–8) and per-kind budget caps during planning.
- Confirm where `react_loop.py` reads `RAPHI_BRAIN` and how `/api/agentic/query` switches from `run_research_workflow` (feature flag vs hard cutover) during planning.
