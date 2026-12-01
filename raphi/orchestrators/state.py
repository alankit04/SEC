from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any, Union, ClassVar
import uuid
import datetime

@dataclass
class ToolPlanStep:
    id: str
    tool_name: str
    purpose: str
    required: bool
    args: dict
    expected_output: str

@dataclass
class ToolTrace:
    tool_name: str
    args: dict
    started_at: str
    ended_at: str
    latency_ms: int
    ok: bool
    error: Optional[str]
    output_summary: str
    status: str = ""

@dataclass
class EvidencePacket:
    evidence_id: str
    claim_id: str
    claim: str
    ticker: str
    source_type: str
    source_name: str
    provider: str
    url: str
    canonical_url: str
    accession: Optional[str]
    form: Optional[str]
    timestamp: str
    retrieved_at: str
    published_at: Optional[str]
    filed_at: Optional[str]
    source_date: Optional[str]
    value: Optional[Union[str, float, int]]
    confidence: str
    supports_claim: bool
    raw_excerpt: str
    query_used: str
    snapshot_hash: Optional[str]
    freshness_required: bool
    freshness_window_hours: Optional[int]
    freshness_status: str
    refresh_attempted: bool
    refresh_successful: bool
    stale_reason: Optional[str]
    refresh_recommended: bool = False

@dataclass
class ClaimCitationMapEntry:
    claim_id: str
    claim: str
    evidence_ids: List[str]
    citation_urls: List[str]
    support_status: str
    freshness_status: str
    citation_age_hours: Optional[float]
    stale_reason: Optional[str]
    notes: str

@dataclass
class ModelSignal:
    ticker: str
    model_name: str
    model_version: str
    signal: str
    confidence: Optional[float]
    source: str
    features: dict
    timestamp: str
    limitations: List[str]

@dataclass
class Recommendation:
    decision: str
    confidence: Optional[float]
    confidence_source: str
    rationale: List[str]
    risk_framing: List[str]
    allowed: bool
    downgrade_reason: Optional[str]

@dataclass
class ReflectionResult:
    passed: bool
    issues: List[dict]
    retryable: bool
    suggested_plan_changes: List[dict]

@dataclass
class Hypothesis:
    id: str
    claim: str
    status: str = "open"            # "open" | "eliminated" | "strengthened"
    supporting_ev: List[str] = field(default_factory=list)
    contradicting_ev: List[str] = field(default_factory=list)
    needs: List[str] = field(default_factory=list)   # fact families a quote must be about to eliminate it

    # Display order for prompts and reprompts; VALID_STATUSES is derived from it.
    STATUS_ORDER: ClassVar[tuple[str, ...]] = ("open", "eliminated", "strengthened")
    VALID_STATUSES: ClassVar[frozenset[str]] = frozenset(STATUS_ORDER)
    TRANSITIONS: ClassVar[dict[str, frozenset[str]]] = {
        "open": frozenset({"eliminated", "strengthened"}),
        "strengthened": frozenset({"eliminated"}),
        "eliminated": frozenset({"strengthened"}),
    }

    def __post_init__(self) -> None:
        if self.status not in self.VALID_STATUSES:
            raise ValueError(f"invalid hypothesis status: {self.status!r}")

    def can_transition_to(self, new_status: str) -> bool:
        return new_status in self.TRANSITIONS.get(self.status, ())

    def transition_to(self, new_status: str, observation_id: str) -> None:
        if new_status not in self.VALID_STATUSES:
            raise ValueError(f"invalid hypothesis status: {new_status!r}")
        if not self.can_transition_to(new_status):
            raise ValueError(
                f"invalid hypothesis transition: {self.status!r} -> {new_status!r}"
            )
        self.status = new_status
        evidence = self.contradicting_ev if new_status == "eliminated" else self.supporting_ev
        if observation_id not in evidence:
            evidence.append(observation_id)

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
    actions: List["EvidenceRequest"] = field(default_factory=list)   # every request, in order
    answer: Optional[str] = None
    citations: List[str] = field(default_factory=list)
    # {"code": "invalid_status" | "malformed_update", "hyp_id", "status", "line"}
    parse_errors: List[dict] = field(default_factory=list)

@dataclass
class WorkflowState:
    run_id: str
    user_query: str
    intent: str
    risk_class: str
    entities: List[str]
    tickers: List[str]
    unknown_tickers: List[str] = field(default_factory=list)
    validated_tickers: List[str] = field(default_factory=list)
    invalid_tickers: List[str] = field(default_factory=list)
    newly_registered_tickers: List[str] = field(default_factory=list)
    ticker_registration_status: Dict[str, Any] = field(default_factory=dict)
    gnn_registration_status: Dict[str, Any] = field(default_factory=dict)
    memory_updates: List[dict] = field(default_factory=list)
    universe: List[str] = field(default_factory=list)
    time_window: str = ""
    workflow_name: str = ""
    discovery_candidates: List[dict] = field(default_factory=list)
    discovery_queries_used: List[str] = field(default_factory=list)
    perception: dict = field(default_factory=dict)
    tool_plan: List[ToolPlanStep] = field(default_factory=list)
    tool_trace: List[ToolTrace] = field(default_factory=list)
    retrieval_results: dict = field(default_factory=dict)
    ranking_table: List[dict] = field(default_factory=list)
    evidence_packets: List[EvidencePacket] = field(default_factory=list)
    claim_citation_map: List[ClaimCitationMapEntry] = field(default_factory=list)
    model_signals: List[ModelSignal] = field(default_factory=list)
    uncertainty_flags: List[str] = field(default_factory=list)
    recommendation: Optional[Recommendation] = None
    reflection: Optional[ReflectionResult] = None
    governance_status: dict = field(default_factory=dict)
    eval_status: dict = field(default_factory=dict)
    citation_freshness_status: dict = field(default_factory=dict)
    final_answer: str = ""
    outcome: dict = field(default_factory=dict)
    # Per-turn brain time and tokens, per-call tool time, and totals (milliseconds).
    timings: dict = field(default_factory=dict)
    errors: List[dict] = field(default_factory=list)
    # ── ReAct brain reasoning state ──
    need: str = ""
    hypotheses: List[Hypothesis] = field(default_factory=list)
    transcript: List[ReasonStep] = field(default_factory=list)
    rejections: List[dict] = field(default_factory=list)   # {"reason","target"}
    iteration: int = 0
    observations: Dict[str, str] = field(default_factory=dict)   # obs_id -> observation text
    # obs_id -> {"status","kind","subject",...}; status is "ok", "unavailable" or
    # "metadata_only" (filing records only, no filing text: never grounds a status change)
    evidence_status: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)   # observation id -> raphi.evidence.contract.Evidence
    # What the brain was shown, in order: [(observation id, text)]. An id repeats when more
    # text from a source it already had was merged under it.
    observation_log: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)   # figures that disagree (see raphi.evidence.screen)
    strict: bool = False   # an EvidencePolicy governs this run (live questions)
    contradictions: list = field(default_factory=list)   # evidence for and against one hypothesis
    verifier_log: list = field(default_factory=list)     # every entailment decision
    evidence_sources: dict = field(default_factory=dict)   # observation id -> [{label, url}]
    # hypothesis id -> status -> {observation id: the verbatim quote accepted for it}
    grounding_spans: dict = field(default_factory=dict)
    brain_descriptor: str = ""
    # Point-in-time bound (YYYY-MM-DD) set by the run, never by the brain: when
    # present, evidence is limited to what existed on or before this date.
    as_of: Optional[str] = None
    # Run-supplied answer hypotheses (e.g. MATERIAL / NOT_MATERIAL for a yes/no
    # question): when set, the brain may not add its own, and a concluded run's
    # verdict is the surviving hypothesis's label.
    fixed_hypotheses: bool = False
    hypothesis_labels: Dict[str, str] = field(default_factory=dict)

    def to_dict(self):
        for trace in self.tool_trace:
            if isinstance(trace, dict):
                trace.setdefault("status", "success" if trace.get("ok") else "failed")
            elif not getattr(trace, "status", ""):
                trace.status = "success" if trace.ok else "failed"
        data = asdict(self)
        # Always expose detected_tickers in the API contract
        detected = self.perception.get("detected_tickers") if self.perception else None
        data["detected_tickers"] = detected if detected is not None else self.tickers
        # Always include ticker status fields, even if empty
        for k in [
            "invalid_tickers",
            "validated_tickers",
            "newly_registered_tickers",
            "ticker_registration_status",
            "uncertainty_flags",
            "errors",
        ]:
            if k not in data:
                if k.endswith("_tickers") or k == "uncertainty_flags" or k == "errors":
                    data[k] = []
                else:
                    data[k] = {}
        return data

    def add_trace(self, trace: ToolTrace):
        if isinstance(trace, dict):
            trace.setdefault("status", "success" if trace.get("ok") else "failed")
        elif not getattr(trace, "status", ""):
            trace.status = "success" if trace.ok else "failed"
        self.tool_trace.append(trace)

    def add_error(self, error: dict):
        self.errors.append(error)

    def add_uncertainty_flag(self, flag: str):
        self.uncertainty_flags.append(flag)

    def has_model_provenance(self):
        return bool(self.model_signals)

    def has_evidence_for_claims(self):
        return bool(self.evidence_packets)

    def requires_governance(self):
        return self.intent in ["recommendation", "investment_memo"]

    def has_fresh_citations_for_current_claims(self):
        for entry in self.claim_citation_map:
            if entry.freshness_status not in ("fresh", "not_time_sensitive"):
                return False
        return True
