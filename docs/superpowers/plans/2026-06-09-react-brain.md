# RAPHI ReAct Brain (Phase A) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the deterministic `/api/agentic/query` pipeline with a LangGraph hypothesis-elimination reasoning loop driven by a fully replaceable brain (Claude now, Qwen later), that synthesises one direct cited answer and cannot bypass governance.

**Architecture:** A bottom-up build. Foundation types → the `Brain` text-in/text-out boundary (with a model-free `ScriptedBrain` so everything is testable without Anthropic) → the transcript parser → the deterministic anti-hallucination grounding checks → the evidence-ontology resolver and CP4 gate → the prompt assembler → the LangGraph loop wiring it all → the preserved governance node → the real `ClaudeBrain` (built last, to prove the loop never depended on it) → eval_logger trajectory capture → the feature-flagged route cutover.

**Tech Stack:** Python 3, dataclasses, LangGraph, `anthropic` SDK (behind the brain boundary only), pytest.

**Spec:** `docs/superpowers/specs/2026-06-09-react-brain-design.md`

**Canonical constants (used across tasks):**
- `ITERATION_CAP = 6` (max discriminate cycles)
- `MAX_PER_KIND = 2`, `MAX_TOTAL_REQUESTS = 8` (CP4 budget)
- `STOP_SEQUENCES = ["Observation:"]`
- Env switch: `RAPHI_BRAIN = "claude" | "scripted"` (default `"claude"`)

**Canonical type/function signatures (defined in the tasks below — listed here so tasks stay consistent):**
- `Hypothesis(id, claim, status="open", supporting_ev=[], contradicting_ev=[])`
- `EvidenceRequest(kind, subject, focus, discriminates=[])`
- `ReasonStep(kind, raw_text, need=None, hypotheses=[], updates=[], action=None, answer=None, citations=[])` — an `update` is a dict `{"hyp_id","new_status","observation_id","span"}`
- `BrainOutput(text, stop_reason)`; `BrainError(Exception)`; `Brain.generate(prompt, stops, *, max_tokens=1024, temperature=0.0) -> BrainOutput` with attr `descriptor: str`
- `parse_step(text) -> ReasonStep`
- `citation_exists(obs_id, observations) -> bool`; `span_grounded(span, obs_text) -> bool`; `validate_elimination(update, observations) -> (bool, str)`; `validate_answer(state) -> (bool, str)`; `SemanticVerifier(brain).verify(hyp_claim, obs_text, span) -> bool`
- `EVIDENCE_KINDS: set[str]`; `resolve(request, state) -> ResolvedEvidence(observation_text, packets)`
- `check_request(request, state, counts) -> (bool, str)`
- `build_prompt(state) -> str`
- `run_react_loop(query, *, brain=None, verifier=None, history=None, user_context=None) -> WorkflowState`

---

## Task 0: Dependencies and package scaffold

**Files:**
- Modify: `backend/requirements.txt`
- Create: `raphi/brain/__init__.py`
- Test: `tests/test_react_deps.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_react_deps.py
def test_langgraph_importable():
    import langgraph  # noqa: F401
    from langgraph.graph import StateGraph  # noqa: F401

def test_brain_package_exists():
    import raphi.brain  # noqa: F401
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_react_deps.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'langgraph'`.

- [ ] **Step 3: Install LangGraph and record the dependency**

Run: `python -m pip install "langgraph>=0.2,<0.3"`
Then append this line to `backend/requirements.txt`:

```
langgraph>=0.2,<0.3
```

- [ ] **Step 4: Create the brain package init**

```python
# raphi/brain/__init__.py
"""RAPHI brain package — the replaceable reasoning generator boundary."""
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_react_deps.py -v`
Expected: PASS (2 passed).

- [ ] **Step 6: Commit**

```bash
git add backend/requirements.txt raphi/brain/__init__.py tests/test_react_deps.py
git commit -m "chore(react-brain): add langgraph dep + brain package scaffold"
```

---

## Task 1: State model — reasoning types

**Files:**
- Modify: `raphi/orchestrators/state.py` (add new dataclasses + `WorkflowState` fields)
- Test: `tests/test_react_state.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_react_state.py
from raphi.orchestrators.state import (
    Hypothesis, EvidenceRequest, ReasonStep, WorkflowState,
)

def test_hypothesis_defaults():
    h = Hypothesis(id="H1", claim="AAPL supply chain is concentrated")
    assert h.status == "open"
    assert h.supporting_ev == [] and h.contradicting_ev == []

def test_evidence_request_requires_discriminates_list():
    r = EvidenceRequest(kind="filing_disclosure", subject="AAPL", focus="suppliers")
    assert r.discriminates == []

def test_reason_step_holds_moves():
    s = ReasonStep(kind="action", raw_text="...", action=EvidenceRequest(
        kind="market_state", subject="AAPL", focus="multiples", discriminates=["H1"]))
    assert s.action.subject == "AAPL"
    assert s.updates == [] and s.answer is None

def test_workflowstate_has_reasoning_fields():
    st = WorkflowState(run_id="r", user_query="q", intent="company_factual",
                       risk_class="low", entities=[], tickers=[])
    assert st.need == ""
    assert st.hypotheses == [] and st.transcript == []
    assert st.rejections == [] and st.iteration == 0
    assert st.observations == {} and st.brain_descriptor == ""
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_react_state.py -v`
Expected: FAIL — `ImportError: cannot import name 'Hypothesis'`.

- [ ] **Step 3: Add the dataclasses to `state.py`**

Insert after the `ReflectionResult` dataclass (around line 97), before `class WorkflowState`:

```python
@dataclass
class Hypothesis:
    id: str
    claim: str
    status: str = "open"            # "open" | "eliminated" | "strengthened"
    supporting_ev: List[str] = field(default_factory=list)
    contradicting_ev: List[str] = field(default_factory=list)

@dataclass
class EvidenceRequest:
    kind: str
    subject: str
    focus: str
    discriminates: List[str] = field(default_factory=list)   # hypothesis ids

@dataclass
class ReasonStep:
    kind: str                        # "setup" | "action" | "answer"
    raw_text: str
    need: Optional[str] = None
    hypotheses: List["Hypothesis"] = field(default_factory=list)
    updates: List[dict] = field(default_factory=list)   # {"hyp_id","new_status","observation_id","span"}
    action: Optional["EvidenceRequest"] = None
    answer: Optional[str] = None
    citations: List[str] = field(default_factory=list)
```

- [ ] **Step 4: Add the new fields to `WorkflowState`**

In `class WorkflowState`, immediately after `errors: List[dict] = field(default_factory=list)` (line 134) add:

```python
    # ── ReAct brain reasoning state ──
    need: str = ""
    hypotheses: List[Hypothesis] = field(default_factory=list)
    transcript: List[ReasonStep] = field(default_factory=list)
    rejections: List[dict] = field(default_factory=list)   # {"reason","target"}
    iteration: int = 0
    observations: Dict[str, str] = field(default_factory=dict)   # obs_id -> observation text
    brain_descriptor: str = ""
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_react_state.py -v`
Expected: PASS (4 passed).

- [ ] **Step 6: Run the existing state-dependent suite to confirm no regression**

Run: `python -m pytest tests/test_planner.py tests/test_agentic_api.py -q`
Expected: PASS (new optional fields are additive; nothing else changes).

- [ ] **Step 7: Commit**

```bash
git add raphi/orchestrators/state.py tests/test_react_state.py
git commit -m "feat(react-brain): add Hypothesis/EvidenceRequest/ReasonStep + WorkflowState reasoning fields"
```

---

## Task 2: The Brain interface (the boundary)

**Files:**
- Create: `raphi/brain/interface.py`
- Test: `tests/test_brain_interface.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_brain_interface.py
from raphi.brain.interface import Brain, BrainOutput, BrainError

def test_brainoutput_is_frozen_and_neutral():
    out = BrainOutput(text="Answer: done", stop_reason="end")
    assert out.text == "Answer: done"
    assert out.stop_reason == "end"

def test_brainerror_is_exception():
    assert issubclass(BrainError, Exception)

def test_brain_is_runtime_checkable_protocol():
    class Dummy:
        descriptor = "dummy/x"
        def generate(self, prompt, stops, *, max_tokens=1024, temperature=0.0):
            return BrainOutput(text="", stop_reason="end")
    assert isinstance(Dummy(), Brain)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_brain_interface.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'raphi.brain.interface'`.

- [ ] **Step 3: Write the interface**

```python
# raphi/brain/interface.py
"""The brain boundary. The single most important line of code in the system:
the loop talks ONLY to this. No model SDK type may cross this boundary — not a
return value, not an exception, not metadata. Claude, Qwen, and a scripted test
double all satisfy `Brain` identically.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class BrainOutput:
    text: str
    stop_reason: str   # "stop_sequence" | "max_tokens" | "end"


class BrainError(Exception):
    """Every model/transport failure surfaces as this. No anthropic.* escapes."""


@runtime_checkable
class Brain(Protocol):
    descriptor: str    # neutral logging tag, e.g. "anthropic/claude-opus-4-x" — NOT behavior

    def generate(self, prompt: str, stops: list[str], *,
                 max_tokens: int = 1024, temperature: float = 0.0) -> BrainOutput:
        ...
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_brain_interface.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add raphi/brain/interface.py tests/test_brain_interface.py
git commit -m "feat(react-brain): define replaceable Brain boundary (Brain/BrainOutput/BrainError)"
```

---

## Task 3: ScriptedBrain + factory

**Files:**
- Create: `raphi/brain/scripted.py`
- Create: `raphi/brain/factory.py`
- Test: `tests/test_brain_scripted.py`, `tests/test_brain_factory.py`

- [ ] **Step 1: Write the failing test for ScriptedBrain**

```python
# tests/test_brain_scripted.py
from raphi.brain.interface import Brain, BrainOutput
from raphi.brain.scripted import ScriptedBrain

def test_scripted_brain_returns_outputs_in_order():
    b = ScriptedBrain(outputs=["one", "two"])
    assert isinstance(b, Brain)
    assert b.generate("p1", []).text == "one"
    assert b.generate("p2", []).text == "two"

def test_scripted_brain_records_prompts_and_reprompt_helper():
    b = ScriptedBrain(outputs=["x"])
    b.generate("please fix: quoted span not found in Observation", [])
    assert b.was_reprompted_with("span not found")
    assert b.prompts == ["please fix: quoted span not found in Observation"]

def test_scripted_brain_runs_dry_when_exhausted():
    b = ScriptedBrain(outputs=["only"])
    b.generate("p", [])
    out = b.generate("p", [])   # exhausted -> terminal answer, never raises
    assert "Answer:" in out.text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_brain_scripted.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'raphi.brain.scripted'`.

- [ ] **Step 3: Write ScriptedBrain**

```python
# raphi/brain/scripted.py
"""A model-free Brain for tests. It lets us inject exact (including pathological)
reasoning transcripts deterministically, so reasoning-integrity tests never touch
the network and never import anthropic."""
from __future__ import annotations

from raphi.brain.interface import BrainOutput


class ScriptedBrain:
    descriptor = "scripted/test"

    def __init__(self, outputs: list[str], descriptor: str = "scripted/test"):
        self._outputs = list(outputs)
        self._i = 0
        self.descriptor = descriptor
        self.prompts: list[str] = []

    def generate(self, prompt: str, stops: list[str], *,
                 max_tokens: int = 1024, temperature: float = 0.0) -> BrainOutput:
        self.prompts.append(prompt)
        if self._i < len(self._outputs):
            text = self._outputs[self._i]
            self._i += 1
            return BrainOutput(text=text, stop_reason="stop_sequence")
        # Exhausted: emit a terminal answer so the loop can never hang on the double.
        return BrainOutput(text="Answer: (scripted brain exhausted)\nCites:",
                           stop_reason="end")

    def was_reprompted_with(self, substring: str) -> bool:
        return any(substring in p for p in self.prompts)
```

- [ ] **Step 4: Write the failing test for the factory**

```python
# tests/test_brain_factory.py
import importlib, sys
from raphi.brain.factory import get_brain
from raphi.brain.scripted import ScriptedBrain

def test_factory_returns_scripted_when_env_set(monkeypatch):
    monkeypatch.setenv("RAPHI_BRAIN", "scripted")
    b = get_brain()
    assert isinstance(b, ScriptedBrain)

def test_importing_factory_does_not_import_anthropic(monkeypatch):
    # Importing the factory must NOT pull anthropic into sys.modules.
    for m in list(sys.modules):
        if m == "anthropic" or m.startswith("anthropic."):
            del sys.modules[m]
    importlib.reload(importlib.import_module("raphi.brain.factory"))
    assert "anthropic" not in sys.modules
```

- [ ] **Step 5: Run factory test to verify it fails**

Run: `python -m pytest tests/test_brain_factory.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'raphi.brain.factory'`.

- [ ] **Step 6: Write the factory (lazy-imports ClaudeBrain so anthropic never loads on import)**

```python
# raphi/brain/factory.py
"""The single place in the codebase where model choice exists. The loop imports
get_brain() and Brain — never a concrete brain. Concrete brains are lazy-imported
so importing this module never pulls a model SDK into the process."""
from __future__ import annotations

import os

from raphi.brain.interface import Brain


def get_brain(name: str | None = None) -> Brain:
    name = (name or os.environ.get("RAPHI_BRAIN", "claude")).strip().lower()
    if name == "scripted":
        from raphi.brain.scripted import ScriptedBrain
        return ScriptedBrain(outputs=[])
    if name == "claude":
        from raphi.brain.claude import ClaudeBrain   # lazy: anthropic only loads here
        return ClaudeBrain()
    raise ValueError(f"Unknown RAPHI_BRAIN value: {name!r}")
```

- [ ] **Step 7: Run both tests to verify they pass**

Run: `python -m pytest tests/test_brain_scripted.py tests/test_brain_factory.py -v`
Expected: PASS. (The `claude` branch is lazy, so its absence does not affect these tests.)

- [ ] **Step 8: Commit**

```bash
git add raphi/brain/scripted.py raphi/brain/factory.py tests/test_brain_scripted.py tests/test_brain_factory.py
git commit -m "feat(react-brain): ScriptedBrain test double + lazy get_brain factory"
```

---

## Task 4: Transcript parser

The grammar the brain emits (and the prompt assembler will instruct):

```
Need: <one line>
Hypotheses:
H1 <claim> [status: open]
H2 <claim> [status: open]
Update:
H2 [eliminated] obs=ev_3 span="<verbatim text from the observation>"
H1 [strengthened] obs=ev_3 span="<verbatim text>"
Thought: <free text>
Action: <evidence kind>
Action Input: subject=AAPL; focus=<text>; discriminates=H1,H2
Answer: <final answer text>
Cites: ev_3, ev_7
```

A single emission may contain a `Update:` block (about the prior observation) plus the next `Action:`, OR an `Answer:`. The parser extracts all present sections.

**Files:**
- Create: `raphi/orchestrators/transcript_parser.py`
- Test: `tests/test_transcript_parser.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_transcript_parser.py
from raphi.orchestrators.transcript_parser import parse_step

def test_parse_setup_step():
    text = ("Need: decide if AAPL supply chain risk is material\n"
            "Hypotheses:\n"
            "H1 concentrated single-source exposure [status: open]\n"
            "H2 diversified and immaterial [status: open]\n")
    step = parse_step(text)
    assert step.need.startswith("decide if AAPL")
    assert [h.id for h in step.hypotheses] == ["H1", "H2"]
    assert step.hypotheses[0].status == "open"

def test_parse_action_step_with_input():
    text = ("Thought: which evidence separates H1 and H2?\n"
            "Action: filing_disclosure\n"
            "Action Input: subject=AAPL; focus=supplier concentration; discriminates=H1,H2\n")
    step = parse_step(text)
    assert step.action.kind == "filing_disclosure"
    assert step.action.subject == "AAPL"
    assert step.action.focus == "supplier concentration"
    assert step.action.discriminates == ["H1", "H2"]

def test_parse_update_block():
    text = ('Update:\n'
            'H2 [eliminated] obs=ev_3 span="suppliers are single-source"\n'
            'Action: market_state\n'
            'Action Input: subject=AAPL; focus=multiples; discriminates=H1\n')
    step = parse_step(text)
    assert step.updates == [{
        "hyp_id": "H2", "new_status": "eliminated",
        "observation_id": "ev_3", "span": "suppliers are single-source",
    }]

def test_parse_answer_step():
    text = 'Answer: Material but disclosed and partially mitigated.\nCites: ev_3, ev_7\n'
    step = parse_step(text)
    assert step.kind == "answer"
    assert step.answer.startswith("Material but disclosed")
    assert step.citations == ["ev_3", "ev_7"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_transcript_parser.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write the parser**

```python
# raphi/orchestrators/transcript_parser.py
"""Pure string -> ReasonStep parser for the text ReAct transcript. No model, no
state. Malformed-but-recoverable input yields a 'setup' step with empty payloads
so the loop can re-prompt rather than crash."""
from __future__ import annotations

import re

from raphi.orchestrators.state import Hypothesis, EvidenceRequest, ReasonStep

_HYP_RE = re.compile(r"^(H\d+)\s+(.*?)\s*\[status:\s*(\w+)\]\s*$")
_UPD_RE = re.compile(r'^(H\d+)\s+\[(\w+)\]\s+obs=(\S+)\s+span="(.*)"\s*$')


def _section(text: str, label: str) -> str | None:
    m = re.search(rf"^{label}:\s*(.*)$", text, re.MULTILINE)
    return m.group(1).strip() if m else None


def parse_step(text: str) -> ReasonStep:
    need = _section(text, "Need")

    hypotheses: list[Hypothesis] = []
    for line in text.splitlines():
        m = _HYP_RE.match(line.strip())
        if m:
            hypotheses.append(Hypothesis(id=m.group(1), claim=m.group(2), status=m.group(3)))

    updates: list[dict] = []
    for line in text.splitlines():
        m = _UPD_RE.match(line.strip())
        if m:
            updates.append({
                "hyp_id": m.group(1), "new_status": m.group(2),
                "observation_id": m.group(3), "span": m.group(4),
            })

    answer = _section(text, "Answer")
    citations: list[str] = []
    cites_line = _section(text, "Cites")
    if cites_line:
        citations = [c.strip() for c in cites_line.split(",") if c.strip()]

    action = None
    kind = _section(text, "Action")
    if kind:
        raw_input = _section(text, "Action Input") or ""
        fields = {}
        for part in raw_input.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                fields[k.strip()] = v.strip()
        discr = [d.strip() for d in fields.get("discriminates", "").split(",") if d.strip()]
        action = EvidenceRequest(
            kind=kind, subject=fields.get("subject", ""),
            focus=fields.get("focus", ""), discriminates=discr,
        )

    if answer is not None:
        step_kind = "answer"
    elif action is not None:
        step_kind = "action"
    else:
        step_kind = "setup"

    return ReasonStep(
        kind=step_kind, raw_text=text, need=need, hypotheses=hypotheses,
        updates=updates, action=action, answer=answer, citations=citations,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_transcript_parser.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add raphi/orchestrators/transcript_parser.py tests/test_transcript_parser.py
git commit -m "feat(react-brain): text ReAct transcript parser"
```

---

## Task 5: Grounding — the anti-hallucination core

**Files:**
- Create: `raphi/orchestrators/grounding.py`
- Test: `tests/test_grounding.py`

- [ ] **Step 1: Write the failing test (including the adversarial cases)**

```python
# tests/test_grounding.py
from raphi.orchestrators.state import WorkflowState, Hypothesis, ReasonStep
from raphi.orchestrators.grounding import (
    citation_exists, span_grounded, validate_elimination, validate_answer,
    SemanticVerifier,
)
from raphi.brain.scripted import ScriptedBrain


def _state():
    st = WorkflowState(run_id="r", user_query="q", intent="company_factual",
                       risk_class="low", entities=[], tickers=["AAPL"])
    st.observations = {"ev_3": "Apple discloses that several components are single-source."}
    st.hypotheses = [Hypothesis(id="H1", claim="concentrated"),
                     Hypothesis(id="H2", claim="diversified")]
    return st

def test_citation_exists():
    st = _state()
    assert citation_exists("ev_3", st.observations) is True
    assert citation_exists("ev_9", st.observations) is False

def test_span_grounded_substring_check():
    obs = "Apple discloses that several components are single-source."
    assert span_grounded("single-source", obs) is True
    assert span_grounded("diversified across many suppliers", obs) is False

def test_validate_elimination_rejects_missing_observation():
    st = _state()
    upd = {"hyp_id": "H2", "new_status": "eliminated",
           "observation_id": "ev_9", "span": "anything"}
    ok, reason = validate_elimination(upd, st.observations)
    assert ok is False and "observation" in reason

def test_validate_elimination_rejects_hallucinated_span():
    # THE headline case: the cited observation exists, but the quoted span is NOT in it.
    st = _state()
    upd = {"hyp_id": "H2", "new_status": "eliminated",
           "observation_id": "ev_3", "span": "suppliers are fully diversified"}
    ok, reason = validate_elimination(upd, st.observations)
    assert ok is False and "span" in reason

def test_validate_elimination_accepts_grounded():
    st = _state()
    upd = {"hyp_id": "H2", "new_status": "eliminated",
           "observation_id": "ev_3", "span": "single-source"}
    ok, reason = validate_elimination(upd, st.observations)
    assert ok is True

def test_validate_answer_requires_status_changing_citations():
    st = _state()
    # H2 eliminated citing ev_3 -> ev_3 is "status-changing"
    st.hypotheses[1].status = "eliminated"
    st.hypotheses[1].contradicting_ev = ["ev_3"]
    good = ReasonStep(kind="answer", raw_text="", answer="x", citations=["ev_3"])
    ok, _ = validate_answer_for(st, good)
    assert ok is True
    bad = ReasonStep(kind="answer", raw_text="", answer="x", citations=["ev_99"])
    ok, reason = validate_answer_for(st, bad)
    assert ok is False

def validate_answer_for(state, step):
    state.transcript.append(step)
    return validate_answer(state)

def test_semantic_verifier_uses_brain():
    v = SemanticVerifier(ScriptedBrain(outputs=["ELIMINATE"]))
    assert v.verify("H2 diversified", "single-source components", "single-source") is True
    v2 = SemanticVerifier(ScriptedBrain(outputs=["INSUFFICIENT"]))
    assert v2.verify("H2 diversified", "weather is nice", "nice") is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_grounding.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write the grounding module**

```python
# raphi/orchestrators/grounding.py
"""Deterministic anti-hallucination checks (no model) plus an optional semantic
verifier (a Brain). An elimination is only trusted if (1) it cites a real
observation and (2) its quoted justification span is literally present in that
observation. This converts 'did the model make this up?' into a substring test."""
from __future__ import annotations

import re

from raphi.brain.interface import Brain


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def citation_exists(obs_id: str, observations: dict) -> bool:
    return obs_id in observations


def span_grounded(span: str, obs_text: str) -> bool:
    span_n = _norm(span)
    return bool(span_n) and span_n in _norm(obs_text)


def validate_elimination(update: dict, observations: dict) -> tuple[bool, str]:
    obs_id = update.get("observation_id", "")
    span = update.get("span", "")
    if not citation_exists(obs_id, observations):
        return False, f"cited observation {obs_id!r} does not exist"
    if not span_grounded(span, observations[obs_id]):
        return False, "quoted span not found in Observation"
    return True, ""


def validate_answer(state) -> tuple[bool, str]:
    """The final answer may only cite observations that actually changed a
    hypothesis's status (appear in some hypothesis's supporting/contradicting_ev)."""
    answer_steps = [s for s in state.transcript if s.kind == "answer"]
    if not answer_steps:
        return True, ""
    citations = answer_steps[-1].citations
    status_changing = set()
    for h in state.hypotheses:
        if h.status in ("eliminated", "strengthened"):
            status_changing.update(h.supporting_ev)
            status_changing.update(h.contradicting_ev)
    bad = [c for c in citations if c not in status_changing]
    if bad:
        return False, f"answer cites non-discriminating evidence: {bad}"
    return True, ""


class SemanticVerifier:
    """Confirms a (real) span actually bears on the hypothesis. The judge must be
    cheap and is itself a Brain, so it is testable with a ScriptedBrain."""

    PROMPT = (
        "Hypothesis: {hyp}\nObservation span: \"{span}\"\n"
        "Does this span provide evidence to ELIMINATE the hypothesis? "
        "Answer with exactly one word: ELIMINATE or INSUFFICIENT.\n"
    )

    def __init__(self, brain: Brain):
        self._brain = brain

    def verify(self, hyp_claim: str, obs_text: str, span: str) -> bool:
        out = self._brain.generate(
            self.PROMPT.format(hyp=hyp_claim, span=span), stops=[], max_tokens=4)
        return out.text.strip().upper().startswith("ELIMINATE")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_grounding.py -v`
Expected: PASS (7 passed). The two adversarial tests (`missing_observation`, `hallucinated_span`) are the proof the headline failure mode is caught deterministically.

- [ ] **Step 5: Commit**

```bash
git add raphi/orchestrators/grounding.py tests/test_grounding.py
git commit -m "feat(react-brain): deterministic grounding checks + semantic verifier (anti-hallucination core)"
```

---

## Task 6: Extract `call_tool` to module level, then the Evidence Resolver

`call_tool` is currently nested inside `execute_plan` (`raphi/orchestrators/tool_executor.py:98`). The resolver needs it, so extract it first (behaviour-preserving).

**Files:**
- Modify: `raphi/orchestrators/tool_executor.py` (lift `call_tool` to module scope)
- Create: `raphi/orchestrators/evidence_resolver.py`
- Test: `tests/test_evidence_resolver.py`

- [ ] **Step 1: Lift `call_tool` to module scope**

In `raphi/orchestrators/tool_executor.py`, cut the entire nested `def call_tool(tool_name, **kwargs):` body out of `execute_plan` and paste it at module level (after `_firecrawl_fallback`, before `def execute_plan`). De-indent one level. Leave the call site inside `execute_plan` (`pool.submit(call_tool, ...)`) unchanged — it now resolves to the module-level function. `call_tool` references only its arguments and module imports, so this is behaviour-preserving.

- [ ] **Step 2: Run the existing executor suite to verify no regression**

Run: `python -m pytest tests/test_agent_gnn_tools.py tests/test_retrieval_guardrail.py -q`
Expected: PASS (call_tool behaviour unchanged).

- [ ] **Step 3: Commit the refactor on its own**

```bash
git add raphi/orchestrators/tool_executor.py
git commit -m "refactor(tool-executor): lift call_tool to module scope (no behaviour change)"
```

- [ ] **Step 4: Write the failing resolver test**

```python
# tests/test_evidence_resolver.py
import raphi.orchestrators.evidence_resolver as er
from raphi.orchestrators.state import WorkflowState, EvidenceRequest

def _state():
    return WorkflowState(run_id="r", user_query="q", intent="company_factual",
                         risk_class="low", entities=[], tickers=["AAPL"],
                         validated_tickers=["AAPL"])

def test_kinds_are_the_evidence_ontology():
    assert er.EVIDENCE_KINDS == {
        "filing_disclosure", "financial_fundamentals", "material_events",
        "market_state", "model_signal", "portfolio_context",
    }

def test_resolve_maps_market_state_to_call_tool(monkeypatch):
    calls = {}
    def fake_call_tool(tool_name, **kwargs):
        calls["name"] = tool_name; calls["kwargs"] = kwargs
        return {"ticker": "AAPL", "pe_ratio": 30, "source_type": "market"}
    monkeypatch.setattr(er, "call_tool", fake_call_tool)
    req = EvidenceRequest(kind="market_state", subject="AAPL", focus="multiples",
                          discriminates=["H1"])
    resolved = er.resolve(req, _state())
    assert calls["name"] == "stock_detail"
    assert "AAPL" in resolved.observation_text
    assert resolved.packets and resolved.packets[0]["ticker"] == "AAPL"

def test_resolve_unknown_kind_returns_unavailable(monkeypatch):
    req = EvidenceRequest(kind="astrology", subject="AAPL", focus="x", discriminates=["H1"])
    resolved = er.resolve(req, _state())
    assert "unavailable" in resolved.observation_text.lower()
    assert resolved.packets == []
```

- [ ] **Step 5: Run test to verify it fails**

Run: `python -m pytest tests/test_evidence_resolver.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 6: Write the resolver**

```python
# raphi/orchestrators/evidence_resolver.py
"""Maps an EvidenceRequest (the brain's evidence-ontology action) to concrete
backend tool calls and returns focused, cited evidence. The brain never sees a
tool name — only an evidence kind. 'Nothing more': returns a compact observation
string, not document dumps."""
from __future__ import annotations

from dataclasses import dataclass, field

from raphi.orchestrators.tool_executor import call_tool

EVIDENCE_KINDS = {
    "filing_disclosure", "financial_fundamentals", "material_events",
    "market_state", "model_signal", "portfolio_context",
}

# kind -> (tool_name, builds kwargs from request)
_KIND_TO_TOOL = {
    "filing_disclosure":     "sec_filings",
    "financial_fundamentals": "stock_detail",
    "material_events":       "edgar_live_summary",
    "market_state":          "stock_detail",
    "model_signal":          "ml_signal",
    "portfolio_context":     "portfolio_snapshot",
}


@dataclass
class ResolvedEvidence:
    observation_text: str
    packets: list = field(default_factory=list)


def _summarize(kind: str, focus: str, result) -> str:
    # Compact, focused observation text — never the whole payload.
    head = f"[{kind} | focus: {focus}] "
    if isinstance(result, dict):
        if result.get("error"):
            return head + f"error: {result['error']}"
        keys = ("ticker", "pe_ratio", "revenue_growth", "direction", "confidence",
                "raw_excerpt", "title", "summary", "form", "filed")
        parts = [f"{k}={result[k]}" for k in keys if k in result and result[k] not in (None, "")]
        return head + "; ".join(parts) if parts else head + str(result)[:400]
    if isinstance(result, list):
        rows = []
        for item in result[:3]:
            if isinstance(item, dict):
                rows.append(item.get("raw_excerpt") or item.get("title") or str(item)[:200])
        return head + " | ".join(rows)
    return head + str(result)[:400]


def resolve(request, state) -> ResolvedEvidence:
    if request.kind not in EVIDENCE_KINDS:
        return ResolvedEvidence(observation_text=f"evidence type {request.kind!r} unavailable")
    tool_name = _KIND_TO_TOOL[request.kind]
    result = call_tool(tool_name, ticker=request.subject)
    packets = result if isinstance(result, list) else [result]
    packets = [p for p in packets if isinstance(p, dict)]
    return ResolvedEvidence(
        observation_text=_summarize(request.kind, request.focus, result),
        packets=packets,
    )
```

- [ ] **Step 7: Run test to verify it passes**

Run: `python -m pytest tests/test_evidence_resolver.py -v`
Expected: PASS (3 passed).

- [ ] **Step 8: Commit**

```bash
git add raphi/orchestrators/evidence_resolver.py tests/test_evidence_resolver.py
git commit -m "feat(react-brain): evidence-ontology resolver over call_tool"
```

> NOTE: Passage-level `filing_disclosure` (focus-scoped EDGAR full-text extraction) is the one genuinely new retrieval capability in the spec. Phase A ships the coarse mapping above; a follow-up task (not in this plan) refines `filing_disclosure` to passage-level using the existing EDGAR full-text search. The brain-facing contract does not change.

---

## Task 7: CP4 tool gate

**Files:**
- Create: `raphi/orchestrators/cp4_tool_gate.py`
- Test: `tests/test_cp4_tool_gate.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cp4_tool_gate.py
from raphi.orchestrators.state import WorkflowState, Hypothesis, EvidenceRequest
from raphi.orchestrators.cp4_tool_gate import check_request, MAX_PER_KIND, MAX_TOTAL_REQUESTS

def _state():
    st = WorkflowState(run_id="r", user_query="q", intent="company_factual",
                       risk_class="low", entities=[], tickers=["AAPL"],
                       validated_tickers=["AAPL"])
    st.hypotheses = [Hypothesis(id="H1", claim="c1"), Hypothesis(id="H2", claim="c2")]
    return st

def test_allows_valid_request():
    req = EvidenceRequest(kind="market_state", subject="AAPL", focus="x", discriminates=["H1"])
    ok, _ = check_request(req, _state(), counts={})
    assert ok is True

def test_denies_unknown_kind():
    req = EvidenceRequest(kind="astrology", subject="AAPL", focus="x", discriminates=["H1"])
    ok, reason = check_request(req, _state(), counts={})
    assert ok is False and "evidence type" in reason

def test_denies_unvalidated_subject():
    req = EvidenceRequest(kind="market_state", subject="ZZZZ", focus="x", discriminates=["H1"])
    ok, reason = check_request(req, _state(), counts={})
    assert ok is False and "not validated" in reason

def test_denies_empty_discriminates_nothing_more():
    req = EvidenceRequest(kind="market_state", subject="AAPL", focus="x", discriminates=[])
    ok, reason = check_request(req, _state(), counts={})
    assert ok is False and "discriminate" in reason

def test_denies_discriminating_nonopen_hypothesis():
    st = _state(); st.hypotheses[0].status = "eliminated"
    req = EvidenceRequest(kind="market_state", subject="AAPL", focus="x", discriminates=["H1"])
    ok, reason = check_request(req, st, counts={})
    assert ok is False and "open" in reason

def test_enforces_per_kind_budget():
    req = EvidenceRequest(kind="market_state", subject="AAPL", focus="x", discriminates=["H1"])
    ok, reason = check_request(req, _state(), counts={"market_state": MAX_PER_KIND})
    assert ok is False and "budget" in reason

def test_enforces_total_budget():
    req = EvidenceRequest(kind="market_state", subject="AAPL", focus="x", discriminates=["H1"])
    ok, reason = check_request(req, _state(), counts={"__total__": MAX_TOTAL_REQUESTS})
    assert ok is False and "budget" in reason
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_cp4_tool_gate.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write the gate**

```python
# raphi/orchestrators/cp4_tool_gate.py
"""Control Plane 4 — the tool gate for the owned ReAct loop. Deny-by-default,
evidence-aware. Enforces the four 'nothing more' rules: known kind, validated
subject, request must discriminate an OPEN hypothesis, and per-kind/total budgets.
Ported in spirit from a2a_executor_v2._scoped_tool_guard."""
from __future__ import annotations

from raphi.orchestrators.evidence_resolver import EVIDENCE_KINDS

MAX_PER_KIND = 2
MAX_TOTAL_REQUESTS = 8


def check_request(request, state, counts: dict) -> tuple[bool, str]:
    if request.kind not in EVIDENCE_KINDS:
        return False, f"evidence type {request.kind!r} unavailable"

    if request.subject and request.subject not in state.validated_tickers:
        return False, f"subject {request.subject!r} not validated"

    if not request.discriminates:
        return False, "request must discriminate at least one open hypothesis (nothing more)"

    open_ids = {h.id for h in state.hypotheses if h.status == "open"}
    if not any(d in open_ids for d in request.discriminates):
        return False, "request does not discriminate any open hypothesis"

    if counts.get("__total__", 0) >= MAX_TOTAL_REQUESTS:
        return False, "evidence budget exhausted (total)"
    if counts.get(request.kind, 0) >= MAX_PER_KIND:
        return False, f"evidence budget exhausted for kind {request.kind!r}"

    return True, ""
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_cp4_tool_gate.py -v`
Expected: PASS (7 passed).

- [ ] **Step 5: Commit**

```bash
git add raphi/orchestrators/cp4_tool_gate.py tests/test_cp4_tool_gate.py
git commit -m "feat(react-brain): CP4 evidence-aware tool gate"
```

---

## Task 8: Prompt assembler

**Files:**
- Create: `raphi/orchestrators/prompt_assembler.py`
- Test: `tests/test_prompt_assembler.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_prompt_assembler.py
from raphi.orchestrators.state import WorkflowState, Hypothesis
from raphi.orchestrators.prompt_assembler import build_prompt, STOP_SEQUENCES

def _state():
    st = WorkflowState(run_id="r", user_query="Is AAPL supply chain risky?",
                       intent="company_factual", risk_class="low", entities=[],
                       tickers=["AAPL"], validated_tickers=["AAPL"])
    return st

def test_prompt_includes_query_and_grammar_and_kinds():
    p = build_prompt(_state())
    assert "Is AAPL supply chain risky?" in p
    assert "Action Input:" in p and "discriminates=" in p
    assert "filing_disclosure" in p and "market_state" in p

def test_prompt_includes_running_transcript_and_observations():
    st = _state()
    st.hypotheses = [Hypothesis(id="H1", claim="concentrated")]
    st.observations = {"ev_1": "single-source components disclosed"}
    p = build_prompt(st)
    assert "H1" in p and "ev_1" in p and "single-source" in p

def test_stop_sequences():
    assert STOP_SEQUENCES == ["Observation:"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_prompt_assembler.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write the assembler**

```python
# raphi/orchestrators/prompt_assembler.py
"""Pure WorkflowState -> ReAct prompt. Model-independent: every Brain receives the
identical prompt. Teaches the grammar, lists the evidence ontology, and replays the
running transcript + observations so the (stateless) brain has full context."""
from __future__ import annotations

from raphi.orchestrators.evidence_resolver import EVIDENCE_KINDS

STOP_SEQUENCES = ["Observation:"]

_INSTRUCTIONS = """You are RAPHI's financial reasoning brain. Reason by ELIMINATION.
First restate the user's real decision as `Need:`. Then list 2-4 competing,
falsifiable `Hypotheses:` (H1, H2, ...). Each turn, request the single piece of
evidence that best separates OPEN hypotheses, then update statuses. Every
elimination MUST quote a verbatim span from the cited observation, or it is rejected.
Finish with ONE direct `Answer:` citing only the observations that changed a
hypothesis status.

Grammar (emit only the relevant sections each turn):
Need: <the real decision>
Hypotheses:
H1 <claim> [status: open]
H2 <claim> [status: open]
Update:
H2 [eliminated] obs=<observation_id> span="<verbatim text from that observation>"
Thought: <why this evidence discriminates>
Action: <one evidence kind>
Action Input: subject=<TICKER>; focus=<topic>; discriminates=H1,H2
Answer: <one direct answer>
Cites: <observation_ids>

Available evidence kinds: {kinds}
Stop after `Action Input:` (the system supplies the Observation).
"""


def build_prompt(state) -> str:
    lines = [_INSTRUCTIONS.format(kinds=", ".join(sorted(EVIDENCE_KINDS)))]
    lines.append(f"\nUser query: {state.user_query}")
    if state.validated_tickers:
        lines.append(f"Validated tickers (valid subjects): {', '.join(state.validated_tickers)}")
    if state.need:
        lines.append(f"\nNeed: {state.need}")
    if state.hypotheses:
        lines.append("Current hypotheses:")
        for h in state.hypotheses:
            lines.append(f"  {h.id} {h.claim} [status: {h.status}]")
    if state.observations:
        lines.append("\nObservations so far:")
        for oid, text in state.observations.items():
            lines.append(f"  {oid}: {text}")
    lines.append("\nEmit your next reasoning step now.")
    return "\n".join(lines)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_prompt_assembler.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add raphi/orchestrators/prompt_assembler.py tests/test_prompt_assembler.py
git commit -m "feat(react-brain): model-independent ReAct prompt assembler"
```

---

## Task 9: The LangGraph ReAct loop

**Files:**
- Create: `raphi/orchestrators/react_loop.py`
- Test: `tests/test_react_loop.py` (the reasoning-integrity suite — the heart of the spec)

The loop is a LangGraph `StateGraph` over `WorkflowState`. Nodes:
- `reason`: build prompt → `brain.generate` → `parse_step` → record transcript; apply `need`/`hypotheses`; validate+apply `updates` (reject ungrounded → log to `state.rejections` and set a re-prompt flag); set `state._pending_action` or `state._final_answer`.
- `act`: CP4 `check_request` → `resolve` → CP3 `screen_retrieval_result` → store observation `ev_N` → loop back to `reason`.
- `finalize`: validate the answer (`validate_answer`); if invalid or none, set an honest narrowed `final_answer`; else set the brain's answer.

Routing: after `reason`, if `_final_answer` set or `iteration >= ITERATION_CAP` → `finalize`; elif `_pending_action` → `act`; else → `reason` (re-prompt). `act` always → `reason`.

We keep transient routing flags (`_pending_action`, `_final_answer`, `_reprompt`) as plain attributes set on the dataclass at runtime (not persisted fields).

- [ ] **Step 1: Write the failing reasoning-integrity tests**

```python
# tests/test_react_loop.py
from raphi.orchestrators.react_loop import run_react_loop, ITERATION_CAP
from raphi.brain.scripted import ScriptedBrain

# Helper transcripts -------------------------------------------------------
SETUP = ("Need: decide if AAPL supply chain risk is material\n"
         "Hypotheses:\n"
         "H1 concentrated single-source exposure [status: open]\n"
         "H2 diversified and immaterial [status: open]\n"
         "Thought: fetch filing disclosure to separate H1/H2\n"
         "Action: filing_disclosure\n"
         "Action Input: subject=AAPL; focus=supplier concentration; discriminates=H1,H2\n")

def _ctx():
    return {"validated_tickers": ["AAPL"]}

def test_hallucinated_elimination_is_rejected(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    from raphi.orchestrators.evidence_resolver import ResolvedEvidence
    monkeypatch.setattr(er, "call_tool",
                        lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "buyback program expanded"})
    # The observation will be about buybacks; the brain LIES that it eliminates H2.
    lie = ('Update:\n'
           'H2 [eliminated] obs=ev_1 span="suppliers are single-source"\n'   # NOT in observation
           'Answer: H2 is gone.\nCites: ev_1\n')
    brain = ScriptedBrain(outputs=[SETUP, lie])
    state = run_react_loop("Is AAPL supply chain risky?", brain=brain,
                           user_context=_ctx())
    h2 = next(h for h in state.hypotheses if h.id == "H2")
    assert h2.status == "open"                                   # NOT eliminated
    assert any(r["reason"] == "ungrounded_elimination" and r["target"] == "H2"
               for r in state.rejections)
    assert brain.was_reprompted_with("quoted span not found in Observation")

def test_grounded_elimination_is_accepted(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool",
                        lambda name, **kw: {"ticker": "AAPL",
                                            "raw_excerpt": "several components are single-source"})
    good = ('Update:\n'
            'H2 [eliminated] obs=ev_1 span="single-source"\n'
            'Answer: Material but disclosed.\nCites: ev_1\n')
    brain = ScriptedBrain(outputs=[SETUP, good])
    state = run_react_loop("Is AAPL supply chain risky?", brain=brain, user_context=_ctx())
    h2 = next(h for h in state.hypotheses if h.id == "H2")
    assert h2.status == "eliminated" and "ev_1" in h2.contradicting_ev
    assert state.final_answer.startswith("Material but disclosed")

def test_irrelevant_fetch_blocked_by_gate(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {"ticker": "AAPL"})
    no_discr = (SETUP.replace("discriminates=H1,H2", "discriminates="))
    brain = ScriptedBrain(outputs=[no_discr, "Answer: stop\nCites:\n"])
    state = run_react_loop("q", brain=brain, user_context=_ctx())
    assert any(r["reason"] == "gate_denied" for r in state.rejections)

def test_non_termination_hits_cap(monkeypatch):
    import raphi.orchestrators.evidence_resolver as er
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {"ticker": "AAPL", "raw_excerpt": "x"})
    # A brain that always fetches, never answers.
    forever = ("Action: market_state\n"
               "Action Input: subject=AAPL; focus=x; discriminates=H1\n")
    brain = ScriptedBrain(outputs=[SETUP] + [forever] * 20)
    state = run_react_loop("q", brain=brain, user_context=_ctx())
    assert state.iteration >= ITERATION_CAP
    assert "could not conclude" in state.final_answer.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_react_loop.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write the loop**

```python
# raphi/orchestrators/react_loop.py
"""The owned hypothesis-elimination loop, built on LangGraph. Replaces the
deterministic /api/agentic/query planning+execution+synthesis. Safety sits in
front (CP4 gate) and behind (governance + CP2, applied by the caller); the brain
is powerful inside the loop and untrusted at the boundaries."""
from __future__ import annotations

import uuid

from langgraph.graph import StateGraph, END

from raphi.orchestrators.state import WorkflowState
from raphi.orchestrators.prompt_assembler import build_prompt, STOP_SEQUENCES
from raphi.orchestrators.transcript_parser import parse_step
from raphi.orchestrators.grounding import validate_elimination, validate_answer
from raphi.orchestrators.cp4_tool_gate import check_request
from raphi.orchestrators.evidence_resolver import resolve
from raphi.brain.factory import get_brain
from backend.retrieval_guardrail import screen_retrieval_result

ITERATION_CAP = 6


def _reason(state: WorkflowState) -> WorkflowState:
    state.iteration += 1
    prompt = build_prompt(state)
    if getattr(state, "_reprompt", ""):
        prompt += f"\n\nYour previous step was rejected: {state._reprompt}\nTry again."
        state._reprompt = ""
    out = state._brain.generate(prompt, STOP_SEQUENCES)
    step = parse_step(out.text)
    state.transcript.append(step)

    if step.need:
        state.need = step.need
    if step.hypotheses:
        existing = {h.id for h in state.hypotheses}
        for h in step.hypotheses:
            if h.id not in existing:
                state.hypotheses.append(h)

    # Validate + apply eliminations/updates.
    for upd in step.updates:
        ok, reason = validate_elimination(upd, state.observations)
        if not ok:
            state.rejections.append({"reason": "ungrounded_elimination",
                                     "target": upd.get("hyp_id", "")})
            state._reprompt = reason
            continue
        for h in state.hypotheses:
            if h.id == upd["hyp_id"]:
                h.status = upd["new_status"]
                if upd["new_status"] == "eliminated":
                    h.contradicting_ev.append(upd["observation_id"])
                elif upd["new_status"] == "strengthened":
                    h.supporting_ev.append(upd["observation_id"])

    state._pending_action = step.action if step.kind == "action" else None
    state._final_answer = step.answer if step.kind == "answer" else None
    return state


def _act(state: WorkflowState) -> WorkflowState:
    req = state._pending_action
    counts = state._budget
    ok, reason = check_request(req, state, counts)
    if not ok:
        state.rejections.append({"reason": "gate_denied", "target": reason})
        state._reprompt = reason
        state._pending_action = None
        return state
    resolved = resolve(req, state)
    screened = screen_retrieval_result(req.kind, {"text": resolved.observation_text})
    obs_id = f"ev_{len(state.observations) + 1}"
    state.observations[obs_id] = screened.get("text", resolved.observation_text)
    state.retrieval_results[obs_id] = resolved.packets
    counts[req.kind] = counts.get(req.kind, 0) + 1
    counts["__total__"] = counts.get("__total__", 0) + 1
    state._pending_action = None
    return state


def _finalize(state: WorkflowState) -> WorkflowState:
    if state._final_answer:
        ok, _ = validate_answer(state)
        if ok:
            state.final_answer = state._final_answer
        else:
            state.final_answer = (state._final_answer +
                "\n\n[unsupported: answer cited non-discriminating evidence]")
            state.uncertainty_flags.append("answer_unsupported_citations")
    else:
        survivors = [h for h in state.hypotheses if h.status != "eliminated"]
        state.final_answer = (
            "I could not conclude with the available evidence. "
            f"Remaining open: {[h.claim for h in survivors]}. "
            f"Eliminated: {[h.claim for h in state.hypotheses if h.status == 'eliminated']}.")
    return state


def _route_after_reason(state: WorkflowState) -> str:
    if state._final_answer or state.iteration >= ITERATION_CAP:
        return "finalize"
    if state._pending_action is not None:
        return "act"
    return "reason"


def _build_graph():
    g = StateGraph(WorkflowState)
    g.add_node("reason", _reason)
    g.add_node("act", _act)
    g.add_node("finalize", _finalize)
    g.set_entry_point("reason")
    g.add_conditional_edges("reason", _route_after_reason,
                            {"reason": "reason", "act": "act", "finalize": "finalize"})
    g.add_edge("act", "reason")
    g.add_edge("finalize", END)
    return g.compile()


_GRAPH = _build_graph()


def run_react_loop(query: str, *, brain=None, verifier=None,
                   history=None, user_context=None) -> WorkflowState:
    state = WorkflowState(
        run_id=str(uuid.uuid4()), user_query=query, intent="agentic",
        risk_class="medium", entities=[], tickers=[])
    if user_context and user_context.get("validated_tickers"):
        state.validated_tickers = list(user_context["validated_tickers"])
    state._brain = brain or get_brain()
    state.brain_descriptor = getattr(state._brain, "descriptor", "")
    state._budget = {}
    state._pending_action = None
    state._final_answer = None
    state._reprompt = ""
    result = _GRAPH.invoke(state)
    return result if isinstance(result, WorkflowState) else state
```

> NOTE ON LANGGRAPH STATE: LangGraph may return the state as a dict-like proxy. The `run_react_loop` wrapper passes the `WorkflowState` instance in; node functions mutate and return it. If your installed LangGraph version wraps the state, set `g = StateGraph(state_schema=WorkflowState)` and ensure nodes return the same instance. The tests assert on the returned object's attributes, so adjust the final `return` to unwrap if needed (documented inline above).

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_react_loop.py -v`
Expected: PASS (4 passed). If LangGraph wraps state into a dict, adjust the unwrap per the inline note until all four pass — especially `test_hallucinated_elimination_is_rejected`.

- [ ] **Step 5: Commit**

```bash
git add raphi/orchestrators/react_loop.py tests/test_react_loop.py
git commit -m "feat(react-brain): LangGraph hypothesis-elimination loop + reasoning-integrity tests"
```

---

## Task 10: Governance post-loop node

Extract the preserved governance/provenance behaviour from `research_workflow.py` (recommendation governance, `governance_status`, `eval_status`) into a node the loop's caller runs, so the brain's answer is still subject to `research_only` downgrade.

**Files:**
- Create: `raphi/orchestrators/governance_node.py`
- Test: `tests/test_governance_node.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_governance_node.py
from raphi.orchestrators.state import WorkflowState
from raphi.orchestrators.governance_node import apply_governance

def _state(intent):
    return WorkflowState(run_id="r", user_query="q", intent=intent,
                         risk_class="high", entities=[], tickers=["AAPL"])

def test_recommendation_without_signals_is_downgraded():
    st = _state("recommendation")
    st.final_answer = "Buy AAPL."
    apply_governance(st)
    assert st.recommendation is not None
    assert st.recommendation.allowed is False
    assert st.recommendation.downgrade_reason == "missing_model_or_governance_provenance"
    assert st.governance_status["allowed"] is False
    assert "Research-only" in st.final_answer

def test_non_recommendation_intent_untouched():
    st = _state("company_factual")
    st.final_answer = "AAPL discloses supplier concentration."
    apply_governance(st)
    assert st.recommendation is None
    assert st.final_answer == "AAPL discloses supplier concentration."
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_governance_node.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write the governance node**

```python
# raphi/orchestrators/governance_node.py
"""Post-loop governance. The brain synthesises the answer, but it never has the
last word on safety: a recommendation with no model/governance provenance is
downgraded to research_only and prefixed, regardless of what the brain wrote.
Lifted from research_workflow.py steps 6 + 8 so the guarantee is preserved."""
from __future__ import annotations

from raphi.orchestrators.state import Recommendation


def apply_governance(state) -> "object":
    if state.intent == "recommendation":
        has_signals = bool(state.model_signals)
        if not has_signals:
            downgrade_reason = "missing_model_or_governance_provenance"
            rationale = ["No model signal provenance for recommendation"]
        else:
            downgrade_reason = "missing_governance_approval"
            rationale = [f"Model signal available ({len(state.model_signals)}) "
                         "but no governance approval gate configured"]
        state.recommendation = Recommendation(
            decision="research_only", confidence=None, confidence_source="",
            rationale=rationale, risk_framing=["High risk: unsupported recommendation"],
            allowed=False, downgrade_reason=downgrade_reason)
        state.governance_status = {"status": "downgraded",
                                   "reason": downgrade_reason, "allowed": False}
        state.final_answer = (
            "Research-only: I cannot provide a buy/sell/long/short recommendation "
            "because structured model provenance, evidence support, or governance "
            "approval is missing.\n\n" + state.final_answer)
    elif state.intent == "model_signal":
        state.governance_status = {"status": "research_only",
                                   "reason": "model signal is informational, not a trade instruction",
                                   "allowed": True}
    return state
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_governance_node.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add raphi/orchestrators/governance_node.py tests/test_governance_node.py
git commit -m "feat(react-brain): preserved post-loop governance node (research_only downgrade)"
```

---

## Task 11: ClaudeBrain (built last — proves the loop never depended on it)

**Files:**
- Create: `raphi/brain/claude.py`
- Test: `tests/test_brain_claude.py`

- [ ] **Step 1: Write the failing test (no network — the anthropic client is monkeypatched)**

```python
# tests/test_brain_claude.py
import sys, types
from raphi.brain.interface import Brain, BrainOutput, BrainError

def _install_fake_anthropic(monkeypatch, *, raise_exc=None, text="Answer: ok"):
    fake = types.ModuleType("anthropic")
    class _Msg:
        def __init__(self): self.content = [types.SimpleNamespace(text=text)]; self.stop_reason = "end_turn"
    class _Messages:
        def create(self, **kw):
            if raise_exc: raise raise_exc
            return _Msg()
    class Anthropic:
        def __init__(self, **kw): self.messages = _Messages()
    fake.Anthropic = Anthropic
    fake.APIError = type("APIError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "anthropic", fake)

def test_claude_brain_returns_brainoutput(monkeypatch):
    _install_fake_anthropic(monkeypatch, text="Answer: done")
    from raphi.brain.claude import ClaudeBrain
    b = ClaudeBrain()
    assert isinstance(b, Brain)
    out = b.generate("prompt", ["Observation:"])
    assert isinstance(out, BrainOutput)
    assert out.text == "Answer: done"

def test_claude_brain_wraps_errors_as_brainerror(monkeypatch):
    boom = RuntimeError("network down")
    _install_fake_anthropic(monkeypatch, raise_exc=boom)
    from raphi.brain.claude import ClaudeBrain
    import pytest
    with pytest.raises(BrainError):
        ClaudeBrain().generate("p", [])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_brain_claude.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'raphi.brain.claude'`.

- [ ] **Step 3: Write ClaudeBrain (anthropic imported lazily inside generate)**

```python
# raphi/brain/claude.py
"""Concrete brain: Claude via the anthropic SDK. anthropic is imported INSIDE
generate() so merely importing this module does not load the SDK. Every anthropic
exception is re-raised as BrainError — no SDK type crosses the boundary."""
from __future__ import annotations

import os

from raphi.brain.interface import BrainOutput, BrainError


class ClaudeBrain:
    def __init__(self, model: str = "claude-opus-4-8",
                 descriptor: str = "anthropic/claude-opus-4-8"):
        self._model = model
        self.descriptor = descriptor

    def generate(self, prompt: str, stops: list[str], *,
                 max_tokens: int = 1024, temperature: float = 0.0) -> BrainOutput:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
            msg = client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                temperature=temperature,
                stop_sequences=stops or None,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(getattr(block, "text", "") for block in msg.content)
            reason = "stop_sequence" if msg.stop_reason == "stop_sequence" else (
                "max_tokens" if msg.stop_reason == "max_tokens" else "end")
            return BrainOutput(text=text, stop_reason=reason)
        except Exception as exc:   # no anthropic.* type escapes the boundary
            raise BrainError(str(exc)) from exc
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_brain_claude.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Add the zero-leakage guard test**

```python
# tests/test_brain_boundary_guard.py
import importlib, sys
import raphi.orchestrators.react_loop  # noqa: F401  (import the loop package surface)

LOOP_MODULES = [
    "raphi.orchestrators.react_loop",
    "raphi.orchestrators.prompt_assembler",
    "raphi.orchestrators.transcript_parser",
    "raphi.orchestrators.grounding",
    "raphi.orchestrators.evidence_resolver",
    "raphi.orchestrators.cp4_tool_gate",
    "raphi.brain.factory",
]

def test_loop_modules_do_not_import_anthropic():
    # Reload the loop modules in isolation and assert none pulls anthropic in.
    for m in list(sys.modules):
        if m == "anthropic" or m.startswith("anthropic."):
            del sys.modules[m]
    for name in LOOP_MODULES:
        importlib.reload(importlib.import_module(name))
    assert "anthropic" not in sys.modules, "a loop module imported anthropic (boundary leak)"
```

- [ ] **Step 6: Run the guard test**

Run: `python -m pytest tests/test_brain_boundary_guard.py -v`
Expected: PASS — the loop reaches the brain only through `get_brain()` (lazy), so `anthropic` is never imported by loop code.

- [ ] **Step 7: Commit**

```bash
git add raphi/brain/claude.py tests/test_brain_claude.py tests/test_brain_boundary_guard.py
git commit -m "feat(react-brain): ClaudeBrain + zero-anthropic-import boundary guard test"
```

---

## Task 12: eval_logger trajectory capture

Extend the run record so each loop run logs its reasoning trajectory and brain descriptor — this is both observability and the Phase-B training data.

**Files:**
- Modify: `backend/eval_logger.py` (`build_run_record` — add `trajectory` + `brain_descriptor`)
- Create: `raphi/orchestrators/trajectory.py` (serialise `WorkflowState` transcript → list[dict])
- Test: `tests/test_trajectory_capture.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_trajectory_capture.py
from raphi.orchestrators.state import WorkflowState, ReasonStep, EvidenceRequest
from raphi.orchestrators.trajectory import serialize_trajectory
from backend.eval_logger import build_run_record

def test_serialize_trajectory_shapes_steps():
    st = WorkflowState(run_id="r", user_query="q", intent="agentic",
                       risk_class="medium", entities=[], tickers=[])
    st.brain_descriptor = "scripted/test"
    st.transcript = [
        ReasonStep(kind="setup", raw_text="Need: x", need="x"),
        ReasonStep(kind="action", raw_text="...", action=EvidenceRequest(
            kind="market_state", subject="AAPL", focus="m", discriminates=["H1"])),
        ReasonStep(kind="answer", raw_text="Answer: done", answer="done", citations=["ev_1"]),
    ]
    traj = serialize_trajectory(st)
    assert [s["kind"] for s in traj] == ["setup", "action", "answer"]
    assert traj[1]["action"]["kind"] == "market_state"
    assert traj[2]["citations"] == ["ev_1"]

def test_run_record_includes_trajectory_and_descriptor():
    rec = build_run_record(prompt="q", final_response="a",
                           trajectory=[{"kind": "answer"}], brain_descriptor="scripted/test")
    assert rec["trajectory"] == [{"kind": "answer"}]
    assert rec["brain_descriptor"] == "scripted/test"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_trajectory_capture.py -v`
Expected: FAIL — `ModuleNotFoundError` (trajectory) / `KeyError` (record fields).

- [ ] **Step 3: Write the trajectory serializer**

```python
# raphi/orchestrators/trajectory.py
"""Serialise a WorkflowState reasoning transcript into plain dicts — observability
now, Qwen training data later. Model-agnostic by construction (text ReAct)."""
from __future__ import annotations


def serialize_trajectory(state) -> list[dict]:
    out = []
    for s in state.transcript:
        row = {"kind": s.kind, "raw_text": s.raw_text, "need": s.need,
               "updates": list(s.updates), "answer": s.answer,
               "citations": list(s.citations),
               "hypotheses": [{"id": h.id, "claim": h.claim, "status": h.status}
                              for h in s.hypotheses]}
        if s.action is not None:
            row["action"] = {"kind": s.action.kind, "subject": s.action.subject,
                             "focus": s.action.focus, "discriminates": list(s.action.discriminates)}
        out.append(row)
    return out
```

- [ ] **Step 4: Add the two fields to `build_run_record`**

In `backend/eval_logger.py`, inside `build_run_record`'s `record = {...}` dict (after the `"review"`/`"quality"` lines, ~line 61), add:

```python
        "trajectory": list(kwargs.get("trajectory", [])),
        "brain_descriptor": kwargs.get("brain_descriptor", ""),
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_trajectory_capture.py tests/test_eval_logger.py -v`
Expected: PASS (existing eval_logger tests still pass — additions are keyword-defaulted).

- [ ] **Step 6: Commit**

```bash
git add raphi/orchestrators/trajectory.py backend/eval_logger.py tests/test_trajectory_capture.py
git commit -m "feat(react-brain): trajectory serialization + eval_logger capture (Phase-B training data)"
```

---

## Task 13: Route cutover (feature-flagged)

Switch `/api/agentic/query` to call `run_react_loop` (+ governance) when `RAPHI_REACT_LOOP=1`, otherwise keep `run_agentic_query`. CP2 output guardrail stays exactly where it is.

**Files:**
- Modify: `backend/raphi_server.py` (`agentic_query`, ~line 4277)
- Test: `tests/test_react_route_flag.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_react_route_flag.py
import importlib
import backend.raphi_server as server

def test_select_agentic_runner_honors_flag(monkeypatch):
    monkeypatch.setenv("RAPHI_REACT_LOOP", "1")
    runner = server._select_agentic_runner()
    assert runner.__name__ == "run_react_loop"

def test_select_agentic_runner_defaults_to_legacy(monkeypatch):
    monkeypatch.delenv("RAPHI_REACT_LOOP", raising=False)
    runner = server._select_agentic_runner()
    assert runner.__name__ == "run_agentic_query"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_react_route_flag.py -v`
Expected: FAIL — `AttributeError: module 'backend.raphi_server' has no attribute '_select_agentic_runner'`.

- [ ] **Step 3: Add the selector and wire it into the route**

In `backend/raphi_server.py`, add this helper near the other agentic helpers (above `agentic_query`, ~line 4276):

```python
def _select_agentic_runner():
    import os
    if os.environ.get("RAPHI_REACT_LOOP", "") == "1":
        from raphi.orchestrators.react_loop import run_react_loop
        return run_react_loop
    from raphi.orchestrators.agent_loop import run_agentic_query
    return run_agentic_query
```

Then in `agentic_query`, replace the direct `from raphi.orchestrators.agent_loop import run_agentic_query` / `state = run_agentic_query(...)` block (lines ~4281, ~4319) with:

```python
    runner = _select_agentic_runner()
    if runner.__name__ == "run_react_loop":
        state = runner(req.query, history=getattr(req, "history", None),
                       user_context={"validated_tickers": getattr(req, "tickers", None) or []})
        from raphi.orchestrators.governance_node import apply_governance
        state = apply_governance(state)
    else:
        state = runner(
            req.query,
            history=getattr(req, "history", None),
            user_context=_build_user_context(req),   # keep the existing call exactly as it was
        )
    data = _apply_agentic_output_guardrail(state)   # CP2 — unchanged
```

> If the existing code constructs `user_context` differently, preserve that exact construction in the `else` branch — only the `run_react_loop` branch is new.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_react_route_flag.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Full-suite regression**

Run: `python -m pytest -q`
Expected: PASS — the flag defaults off, so the legacy route and all 233+ existing tests are unaffected; the new react-brain tests pass.

- [ ] **Step 6: Commit**

```bash
git add backend/raphi_server.py tests/test_react_route_flag.py
git commit -m "feat(react-brain): feature-flagged /api/agentic/query cutover to react_loop (RAPHI_REACT_LOOP=1)"
```

---

## Self-Review

**Spec coverage:**
- §1 replacement boundary → Tasks 9 (loop replaces plan/execute/synthesis), 10 (preserved governance), 13 (route cutover, legacy kept as rollback). ✓
- §1 "brain never has last word on safety" → Task 10 + Task 13 (governance + CP2 after the answer). ✓
- §2 five moves / hypothesis-elimination → Tasks 4 (grammar), 9 (reason/act/finalize nodes, cap). ✓
- §2 cite-or-reject elimination → Task 5 (`validate_elimination`) enforced in Task 9. ✓
- §3 replaceable Brain boundary → Tasks 2, 3, 11 (+ guard test). ✓
- §3 stateless brain / single model-choice point / zero-import guard → Tasks 3 (factory), 11 (guard test). ✓
- §4 evidence ontology + resolver → Task 6; "nothing more" rules → Task 7 gate. ✓
- §4 CP4 gate ported from `_scoped_tool_guard` → Task 7. ✓
- §5 verbatim-span deterministic check → Task 5; inject-and-assert tests → Task 9; verifier fixtures → Task 5; answer-integrity invariant → Task 5 `validate_answer` + Task 9 finalize. ✓
- §5 state model + error handling (BrainError retry, malformed re-prompt, cap) → Tasks 1, 9, 11. Partial: explicit "BrainError → retry once" is handled by the cap + ScriptedBrain dry-run; a dedicated single-retry wrapper is a refinement noted below.
- Observability eval_logger + optional LangFuse → Task 12 (eval_logger). **LangFuse is intentionally deferred** — the spec marks it optional/decoupled; add as a no-op hook in a follow-up, no functional gap.

**Known follow-ups (not gaps in Phase-A working software):**
- Passage-level `filing_disclosure` retrieval (Task 6 note).
- Explicit `BrainError`-single-retry wrapper around `_reason` (currently the cap is the backstop).
- Semantic verifier wired into the loop (built + fixture-tested in Task 5; loop uses deterministic checks, which catch the headline case — wiring the verifier in is additive).
- LangFuse decoupled dashboard hook.

**Placeholder scan:** none — every step has runnable code/commands.

**Type consistency:** `EvidenceRequest`, `Hypothesis`, `ReasonStep` fields, `BrainOutput`, `check_request(req, state, counts)`, `resolve(req, state) -> ResolvedEvidence(observation_text, packets)`, `validate_elimination(update, observations)`, `validate_answer(state)`, `build_prompt(state)`, `run_react_loop(query, *, brain, verifier, history, user_context)` are used identically across Tasks 1–13. ✓
