"""Pure string -> ReasonStep parser for the text ReAct transcript. No model, no
state. Malformed-but-recoverable input yields a 'setup' step with empty payloads
so the loop can re-prompt rather than crash."""
from __future__ import annotations

import re

from raphi.orchestrators.state import Hypothesis, EvidenceRequest, ReasonStep

_HYP_RE = re.compile(r"^(H\d+)\s+(.*?)\s*\[status:\s*(\w+)\]\s*$")
_UPD_RE = re.compile(r'^(H\d+)\s+\[(\w+)\]\s+obs=(\S+)\s+span="(.*)"\s*$')
# A hypothesis declaration whose status may be any text (multi-word, dashes), so
# an invalid status is reported instead of the line silently dropping.
_HYP_ANY_RE = re.compile(r"^(H\d+)\s+(.*?)\s*\[status:\s*([^\]]*?)\s*\]\s*$")
# Anything that looks like a status update: "H2 [..." or "H2 -> ..." / "H2 → ...".
_UPD_SHAPED_RE = re.compile(r"^(H\d+)\s*(\[|->|→)")
_ARROW_STATUS_RE = re.compile(r"^H\d+\s*(?:->|→)\s*(\S+)")
_NEEDS_RE = re.compile(r"\s*\[needs:\s*([^\]]*)\]", re.IGNORECASE)
_LINE_LIMIT = 200


def _section(text: str, label: str) -> str | None:
    m = re.search(rf"^{label}:\s*(.*)$", text, re.MULTILINE)
    return m.group(1).strip() if m else None


def _parse_error(code: str, hyp_id: str, status: str | None, line: str) -> dict:
    return {"code": code, "hyp_id": hyp_id, "status": status, "line": line[:_LINE_LIMIT]}


def _bracketed_status(line: str) -> str | None:
    """Text between the first '[' and its matching ']', or None if unclosed."""
    start = line.find("[")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(line)):
        if line[i] == "[":
            depth += 1
        elif line[i] == "]":
            depth -= 1
            if depth == 0:
                return line[start + 1:i].strip()
    return None


def _update_shaped_error(line: str, hyp_id: str, opener: str) -> dict:
    """Classify an update-shaped line that is not a well-formed update."""
    if opener == "[":
        raw_status = _bracketed_status(line)
    else:
        m = _ARROW_STATUS_RE.match(line)
        raw_status = m.group(1).strip() if m else None
    if raw_status is None:
        return _parse_error("malformed_update", hyp_id, None, line)
    if raw_status.lower().strip() not in Hypothesis.VALID_STATUSES:
        return _parse_error("invalid_status", hyp_id, raw_status, line)
    return _parse_error("malformed_update", hyp_id, raw_status, line)


def _fill_request(request: EvidenceRequest, raw_input: str) -> None:
    fields = {}
    for part in raw_input.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            fields[k.strip()] = v.strip()
    request.subject = fields.get("subject", "")
    request.focus = fields.get("focus", "")
    request.discriminates = [d.strip() for d in fields.get("discriminates", "").split(",") if d.strip()]


def parse_step(text: str) -> ReasonStep:
    need = _section(text, "Need")

    hypotheses: list[Hypothesis] = []
    updates: list[dict] = []
    parse_errors: list[dict] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()

        m = _HYP_ANY_RE.match(line)
        if m:
            hyp_id, claim, status = m.group(1), m.group(2), m.group(3)
            needs = _NEEDS_RE.search(claim)
            claim = _NEEDS_RE.sub("", claim).strip()
            families = [n.strip().lower() for n in needs.group(1).split(",") if n.strip()] if needs else []
            try:
                hypotheses.append(Hypothesis(id=hyp_id, claim=claim, status=status, needs=families))
            except ValueError:
                parse_errors.append(_parse_error("invalid_status", hyp_id, status, line))
            continue

        m = _UPD_RE.match(line)
        if m:
            if m.group(2) not in Hypothesis.VALID_STATUSES:
                parse_errors.append(
                    _parse_error("invalid_status", m.group(1), m.group(2), line))
                continue
            updates.append({
                "hyp_id": m.group(1), "new_status": m.group(2),
                "observation_id": m.group(3), "span": m.group(4),
            })
            continue

        m = _UPD_SHAPED_RE.match(line)
        if m:
            parse_errors.append(_update_shaped_error(line, m.group(1), m.group(2)))

    answer = _section(text, "Answer")
    citations: list[str] = []
    cites_line = _section(text, "Cites")
    if cites_line:
        citations = [c.strip() for c in cites_line.split(",") if c.strip()]

    actions: list[EvidenceRequest] = []
    for raw_line in text.splitlines():
        m = re.match(r"^(Action|Action Input):\s*(.*)$", raw_line)
        if not m:
            continue
        if m.group(1) == "Action":
            if m.group(2).strip():
                actions.append(EvidenceRequest(kind=m.group(2).strip(), subject="", focus="", discriminates=[]))
        elif actions:
            _fill_request(actions[-1], m.group(2))
    action = actions[0] if actions else None

    if answer is not None:
        step_kind = "answer"
    elif action is not None:
        step_kind = "action"
    else:
        step_kind = "setup"

    return ReasonStep(
        kind=step_kind, raw_text=text, need=need, hypotheses=hypotheses,
        updates=updates, action=action, actions=actions, answer=answer, citations=citations,
        parse_errors=parse_errors,
    )
