"""Deterministic anti-hallucination checks (no model) plus an optional semantic
verifier (a Brain). An elimination is only trusted if (1) it cites a real
observation and (2) its quoted justification span is literally present in that
observation. This converts 'did the model make this up?' into a substring test."""
from __future__ import annotations

import html
import re

from raphi.brain.interface import Brain


_HTML_CHARACTER_REFERENCE = re.compile(
    r"&(?:#[0-9]+|#[xX][0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]+);"
)
_QUOTE_TRANSLATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def _decoded_characters(s: str) -> list[tuple[str, int, int]]:
    """Decode HTML references while retaining their original source range."""
    characters = []
    cursor = 0
    for match in _HTML_CHARACTER_REFERENCE.finditer(s):
        for index in range(cursor, match.start()):
            characters.append((s[index], index, index + 1))

        reference = match.group()
        decoded = html.unescape(reference)
        if decoded == reference:
            for index in range(match.start(), match.end()):
                characters.append((s[index], index, index + 1))
        else:
            characters.extend((char, match.start(), match.end()) for char in decoded)
        cursor = match.end()

    for index in range(cursor, len(s)):
        characters.append((s[index], index, index + 1))
    return characters


def _normalized_with_offsets(s: str) -> tuple[str, list[tuple[int, int]]]:
    """Normalize text and map every normalized character to its source range."""
    normalized = []
    offsets = []
    whitespace_start = None
    whitespace_end = None

    for char, start, end in _decoded_characters(s or ""):
        char = char.translate(_QUOTE_TRANSLATION)
        if char.isspace():
            if whitespace_start is None:
                whitespace_start = start
            whitespace_end = end
            continue

        if whitespace_start is not None:
            if normalized:
                normalized.append(" ")
                offsets.append((whitespace_start, whitespace_end))
            whitespace_start = None
            whitespace_end = None

        for lowered in char.lower():
            normalized.append(lowered)
            offsets.append((start, end))

    return "".join(normalized), offsets


def _norm(s: str) -> str:
    return _normalized_with_offsets(s)[0]


def locate_span(span: str, obs_text: str) -> tuple[int, int] | None:
    """Locate a normalized quote as an offset range in the original text."""
    normalized_span = _norm(span)
    if not normalized_span:
        return None

    normalized_obs, offsets = _normalized_with_offsets(obs_text)
    start = normalized_obs.find(normalized_span)
    if start == -1:
        return None
    end = start + len(normalized_span)
    return offsets[start][0], offsets[end - 1][1]


def citation_exists(obs_id: str, observations: dict) -> bool:
    return obs_id in observations


def span_grounded(span: str, obs_text: str) -> bool:
    return locate_span(span, obs_text) is not None


def validate_elimination(update: dict, observations: dict) -> tuple[bool, str]:
    obs_id = update.get("observation_id", "")
    span = update.get("span", "")
    if not citation_exists(obs_id, observations):
        return False, f"cited observation {obs_id!r} does not exist"
    if not span_grounded(span, observations[obs_id]):
        return False, "quoted span not found in Observation"
    return True, ""


def grounding_set(state) -> set[str]:
    """Observations that ground the current hypothesis statuses: the evidence
    that eliminated each eliminated hypothesis plus the evidence that strengthened
    each strengthened one."""
    grounded: set[str] = set()
    for h in state.hypotheses:
        if h.status == "eliminated":
            grounded.update(h.contradicting_ev)
        elif h.status == "strengthened":
            grounded.update(h.supporting_ev)
    return grounded


def validate_answer(state) -> tuple[bool, str]:
    """The final answer may only cite observations in the grounding set: those
    that eliminated an eliminated hypothesis or strengthened a strengthened one."""
    answer_steps = [s for s in state.transcript if s.kind == "answer"]
    if not answer_steps:
        return True, ""
    citations = answer_steps[-1].citations
    grounded = grounding_set(state)
    bad = [c for c in citations if c not in grounded]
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
