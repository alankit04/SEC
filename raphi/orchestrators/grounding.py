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
