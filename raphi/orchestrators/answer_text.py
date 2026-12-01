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


def _show_field(m) -> str:
    try:
        shown = _number(float(m.group(2)))
    except ValueError:
        shown = m.group(2)
    return f"{m.group(1).replace('_', ' ')} {shown}" + ("%" if m.group(1) in _PERCENT_FIELDS else "")


def show_quote(span: str) -> str:
    """A data field reads as words and a number; filing text stays a verbatim quote.
    Currency is not shown because the source does not state it."""
    text = " ".join((span or "").split())
    fields = [_FIELD.match(part.strip()) for part in text.rstrip("; ").split(";")]
    if all(fields):
        return ", ".join(_show_field(m) for m in fields)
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


_KIND_WORDS = {"filing_disclosure": "a company filing", "financial_fundamentals": "company financials",
               "market_state": "market data", "material_events": "recent filing records",
               "portfolio_context": "your portfolio", "web_research": "trusted web sources",
               "filing_search": "company filings", "debt_and_leverage": "debt figures in SEC data", "news": "recent news"}

_MISSING = {
    "no_quantitative_anchor": "found no figure that shows how large the risk is",
    "no_survivors": "every explanation I considered was contradicted",
    "no_grounded_elimination": "nothing in it confirms the one explanation I considered or rules it out",
    "answer_cites_non_discriminating_evidence": "it does not support the conclusion I drafted",
}
_DEFAULT_MISSING = "nothing in it clearly supports or rules out an answer"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _clause(claim: str) -> str:
    """A claim used inside a sentence: one line, no sentence-ending marks of its own."""
    text = re.sub(r"(?<=\w)[.!?]+(?=\s|$)", ";", " ".join((claim or "").split()))
    return text.rstrip(" ;.!?")


def uncertain_answer(state, reason: str) -> str:
    """One plain sentence: what was read, and what is missing."""
    subject = _join(list(state.validated_tickers)) if state.validated_tickers else "this question"
    read, failed = [], []
    for obs_id, status in state.evidence_status.items():
        if status.get("status") in ("ok", "stale"):
            sources = state.evidence_sources.get(obs_id) or []
            label = sources[0]["label"] if sources else _KIND_WORDS.get(status.get("kind"), "evidence")
            if label not in read:
                read.append(label)
        elif status.get("status") == "unavailable":
            word = _KIND_WORDS.get(status.get("kind"), "evidence")
            if word not in failed:
                failed.append(word)
    if not read:
        what = f"could not retrieve {_join(failed)}" if failed else "gathered no usable evidence"
        return f"I {what} for {subject}, so I can't answer this yet."
    sentence = f"I read {_join(read[:3])}, but {_MISSING.get(reason, _DEFAULT_MISSING)}"
    ruled_out = [h for h in state.hypotheses if h.status == "eliminated"]
    if ruled_out and reason != "no_survivors":
        sentence += f" (ruled out so far: “{_clause(ruled_out[0].claim)}”)"
    return sentence + "."


def without_hypothesis_ids(text: str, hypotheses) -> str:
    """The brain may write "H1"; the reader sees the claim it stands for."""
    claims = {h.id.upper(): _clause(h.claim) for h in hypotheses}
    return re.sub(r"(?<!\w)H\d+(?!\w)",
                  lambda m: f"“{claims[m.group(0).upper()]}”" if m.group(0).upper() in claims else m.group(0),
                  text or "", flags=re.IGNORECASE)


def lone_survivor_answer(state) -> str:
    survivor = next(h for h in state.hypotheses if h.status != "eliminated")
    eliminated = [h for h in state.hypotheses if h.status == "eliminated"]
    cites = sorted({e for h in eliminated for e in h.contradicting_ev})
    ruled_out = "; ".join(f"“{_clause(h.claim)}” (contradicted by {', '.join(h.contradicting_ev)})"
                          for h in eliminated)
    return (f"Conclusion: {survivor.claim}" + (f" [cites: {', '.join(cites)}]" if cites else "")
            + f"\nThe competing explanations were ruled out on cited evidence: {ruled_out}.")


def fixed_weighed_answer(chosen, rivals) -> str:
    return (f"Weighed conclusion (no answer was ruled out): {chosen.claim} "
            f"[supported by: {', '.join(chosen.supporting_ev)}]. "
            + " ".join(f"“{_clause(r.claim)}” has no grounded support." for r in rivals))


# ── live decisions (raphi.orchestrators.decision) ─────────────────────────────

def _label(state, obs_id: str) -> str:
    sources = state.evidence_sources.get(obs_id) or []
    if sources:
        return sources[0]["label"]
    return _KIND_WORDS.get((state.evidence_status.get(obs_id) or {}).get("kind"), "evidence")


def without_evidence_ids(text: str, state) -> str:
    """The reader sees which source it was, never an internal id."""
    text = re.sub(r"\[?\bcites?:\s*((?:ev_\d+[,\s]*)+)\]?", r"(\1)", text or "", flags=re.IGNORECASE)
    text = re.sub(r"\bev_\d+\b", lambda m: _label(state, m.group(0)), text)
    return re.sub(r"\bobs=", "", text)


def _quoted(state, hypothesis, status: str) -> list[tuple[int, str]]:
    spans = state.grounding_spans.get(hypothesis.id, {}).get(status, {})
    out = []
    for obs, span in spans.items():
        item = state.evidence.get(obs)
        dated = ", not the latest period" if item is not None and item.status == "stale" else ""
        out.append((item.source.tier if item is not None else 9, f"{show_quote(span)} ({_label(state, obs)}{dated})"))
    return sorted(out)


def _disagreements(state, hypotheses) -> list[str]:
    lines = []
    for c in state.conflicts:
        a, b = c["evidence"]
        values = [f"{_number(v)} ({_label(state, o)}, {p})" for v, o, p in zip(c["values"], c["evidence"], c["periods"])]
        settled = (f"I used {_label(state, c['winner'])}, the {'stronger source' if c['resolved_by'] == 'higher_tier' else 'later figure'}."
                   if c["winner"] else "This is not resolved.")
        lines.append(f"- Sources disagree on {c['fact'].replace('_', ' ')}: {values[0]} against {values[1]}. {settled}")
    for c in state.contradictions:
        h = next((x for x in hypotheses if x.id == c["hypothesis"]), None)
        if h is not None:
            lines.append(f"- Sources point both ways on whether “{_clause(h.claim)}”"
                         f"{'; the stronger source was followed' if c['resolved'] else '; this is not resolved'}.")
    return list(dict.fromkeys(lines))


def concluded_text(state, winner, brain_answer: str | None) -> str:
    ruled_out = [h for h in state.hypotheses if h.status == "eliminated"]
    parts = [brain_answer] if brain_answer else [_sentence(winner.claim) + " It is the one explanation the evidence leaves standing."]
    parts.append("Ruled out:\n\n" + "\n".join(
        f"- {_sentence(h.claim)} Evidence: " + "; ".join(q for _, q in _quoted(state, h, "eliminated")) for h in ruled_out))
    for_it = [q for _, q in _quoted(state, winner, "strengthened")]
    if for_it and not brain_answer:
        parts.append("Evidence for it: " + "; ".join(for_it) + ".")
    return _finish(parts, state)


def weighed_text(state, winner) -> str:
    rivals = [h for h in state.hypotheses if h is not winner and h.status != "eliminated"]
    parts = ["The evidence points to this, without ruling the alternatives out: " + _sentence(winner.claim),
             "Evidence: " + "; ".join(q for _, q in _quoted(state, winner, "strengthened")) + "."]
    against = [(*q, h) for h in rivals for q in _quoted(state, h, "strengthened")[:1]]
    if against:
        _, quote, rival = min(against, key=lambda a: a[0])
        parts.append(f"Strongest evidence the other way, that {_lower_first(_clause(rival.claim))}: {quote}.")
    else:
        parts.append("I found no evidence for the alternatives: "
                     + "; ".join(_lower_first(_clause(h.claim)) for h in rivals) + ".")
    ruled_out = [h for h in state.hypotheses if h.status == "eliminated"]
    if ruled_out:
        parts.append("Ruled out:\n\n" + "\n".join(
            f"- {_sentence(h.claim)} Evidence: " + "; ".join(q for _, q in _quoted(state, h, "eliminated")) for h in ruled_out))
    return _finish(parts, state)


_WHY_SHORT = {
    "no_survivors": "The evidence contradicted every explanation I considered.",
    "no_hypotheses": "I could not set out explanations to test.",
    "nothing_eliminated": "I had only one explanation and nothing that rules an alternative out.",
    "several_well_supported": "More than one explanation is well supported, and nothing settles between them.",
    "not_enough_support": "No explanation has two independent company or regulator sources behind it, including a figure.",
    "unresolved_contradiction": "Sources of equal standing contradict each other.",
}


def insufficient_text(state, reason: str) -> str:
    subject = _join(list(state.validated_tickers)) if state.validated_tickers else "this question"
    parts = [f"There isn't enough evidence to answer this for {subject}. {_WHY_SHORT.get(reason, '')}".strip()]
    known = []
    for h in state.hypotheses:
        if h.status == "strengthened":
            known.append(f"- Some support: {_sentence(h.claim)} Evidence: " + "; ".join(q for _, q in _quoted(state, h, "strengthened")))
        elif h.status == "eliminated":
            known.append(f"- Ruled out: {_sentence(h.claim)} Evidence: " + "; ".join(q for _, q in _quoted(state, h, "eliminated")))
    parts.append("What is known:\n\n" + ("\n".join(known) if known else "- Nothing I found supports or rules out an explanation."))
    missing = []
    for h in state.hypotheses:
        if h.status != "eliminated":
            about = _join([n.replace("_", " ") for n in h.needs[:4]]) if h.needs else "it"
            missing.append(f"- Evidence that settles whether {_lower_first(_clause(h.claim))} (on {about}).")
    failed = list(dict.fromkeys(_KIND_WORDS.get(v.get("kind"), "evidence") for v in state.evidence_status.values()
                                if v.get("status") == "unavailable"))
    if failed:
        missing.append(f"- I found nothing usable in: {_join(failed)}.")
    parts.append("What is missing:\n\n" + ("\n".join(missing) if missing else "- A clearer question to test."))
    return _finish(parts, state)


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:] if len(text) > 1 and text[1:2].islower() and text.split()[0].lower() in (
        "the", "a", "an", "its", "disclosed", "there", "no", "some", "any") else text


def _finish(parts: list[str], state) -> str:
    disagree = _disagreements(state, state.hypotheses)
    if disagree:
        parts = [*parts, "\n".join(disagree)]
    return without_evidence_ids(without_hypothesis_ids("\n\n".join(parts), state.hypotheses), state)


# ── progress, in words ───────────────────────────────────────────────────────

_ASKING = {"filing_disclosure": "Reading {s}'s filings for: {f}",
           "financial_fundamentals": "Checking {s}'s financials for: {f}",
           "market_state": "Checking {s}'s market data for: {f}",
           "material_events": "Looking for recent {s} events: {f}",
           "web_research": "Searching trusted sources on {s} for: {f}",
           "filing_search": "Searching {s}'s SEC filings for: {f}",
           "debt_and_leverage": "Reading {s}'s debt figures from SEC data: {f}",
           "news": "Checking recent news on {s} for: {f}",
           "portfolio_context": "Checking your portfolio for: {f}"}


def say_requests(requests) -> list[str]:
    return [_ASKING.get(r.kind, "Looking for evidence on {s}: {f}").format(s=r.subject, f=_clause(r.focus))
            for r in requests]


def say_evidence(state, obs_id: str) -> str:
    status = state.evidence_status.get(obs_id, {})
    if status.get("status") == "unavailable":
        return f"Nothing usable found: {_KIND_WORDS.get(status.get('kind'), 'evidence')}"
    sources = state.evidence_sources.get(obs_id) or []
    label = sources[0]["label"] if sources else _KIND_WORDS.get(status.get("kind"), "evidence")
    if status.get("status") == "metadata_only":
        return f"Found filing records only, no text (latest: {label})"
    return f"Found: {label}"


def say_changes(staged_hypotheses, staged_updates) -> list[str]:
    said = [f"Considering: {_clause(h.claim)}" for h in staged_hypotheses]
    for hypothesis, new_status, _obs, _span in staged_updates:
        said.append(("Supported: " if new_status == "strengthened" else "Set aside: ") + _clause(hypothesis.claim))
    return said
