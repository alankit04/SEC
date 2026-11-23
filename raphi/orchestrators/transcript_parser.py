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
    parse_errors: list[str] = []
    for line in text.splitlines():
        m = _HYP_RE.match(line.strip())
        if m:
            try:
                hypotheses.append(Hypothesis(id=m.group(1), claim=m.group(2), status=m.group(3)))
            except ValueError:
                parse_errors.append(f"invalid hypothesis status for {m.group(1)}: {m.group(3)}")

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
        parse_errors=parse_errors,
    )
