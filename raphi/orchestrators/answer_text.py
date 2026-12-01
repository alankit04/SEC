"""Plain-language answer text. Nothing here decides an outcome: the loop decides, this
words it. No Python lists, hypothesis ids or internal reason codes reach the reader."""
from __future__ import annotations

import re

_QUOTE_LIMIT = 240
_FIELD = re.compile(r"^([a-z0-9_]+)=(-?[\d.]+)$")
_PERCENT_FIELDS = {"revenue_growth"}
_SCALES = ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"))


def _number(value: float) -> str:
    for size, word in _SCALES:
        if abs(value) >= size:
            return f"{value / size:.3g} {word}"
    return f"{value:g}"


def show_quote(span: str) -> str:
    """A data field reads as words and a number; filing text stays a verbatim quote.
    Currency is not shown because the source does not state it."""
    text = " ".join((span or "").split())
    m = _FIELD.match(text)
    if m:
        try:
            shown = _number(float(m.group(2)))
        except ValueError:
            shown = m.group(2)
        return f"{m.group(1).replace('_', ' ')} {shown}" + ("%" if m.group(1) in _PERCENT_FIELDS else "")
    if len(text) > _QUOTE_LIMIT:
        text = text[:_QUOTE_LIMIT].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
    return f"“{text}”"


def _source(state, obs_id: str) -> str:
    sources = state.evidence_sources.get(obs_id) or []
    return f"{sources[0]['label']}, {obs_id}" if sources else obs_id


def _sentence(text: str) -> str:
    text = " ".join((text or "").split()).rstrip(".")
    return text[:1].upper() + text[1:] + "."


def _because(state, hypothesis) -> str:
    spans = state.grounding_spans.get(hypothesis.id, {}).get(hypothesis.status, {})
    return "; ".join(f"{show_quote(span)} ({_source(state, obs)})" for obs, span in spans.items())


def _points(state, hypotheses) -> str:
    lines = []
    for h in hypotheses:
        why = _because(state, h)
        lines.append(f"- {_sentence(h.claim)}" + (f" Evidence: {why}" if why else ""))
    return "\n".join(lines)


def weighed_answer(state, *, size_unknown: bool) -> str:
    """The answer when several explanations still stand and at least one is supported."""
    supported = [h for h in state.hypotheses if h.status == "strengthened"]
    still_open = [h for h in state.hypotheses if h.status == "open"]
    ruled_out = [h for h in state.hypotheses if h.status == "eliminated"]
    if len(supported) == 1:
        parts = ["The evidence points to one explanation, without ruling the others out:"]
    else:
        parts = ["The evidence supports more than one point and does not settle between them:"]
    parts.append(_points(state, supported))
    if size_unknown:
        parts.append("No figure was found that shows how large this is for the company.")
    if still_open:
        parts.append("Not tested conclusively:\n\n" + _points(state, still_open))
    if ruled_out:
        parts.append("Ruled out:\n\n" + _points(state, ruled_out))
    return "\n\n".join(parts)
