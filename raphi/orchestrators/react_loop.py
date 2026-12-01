"""The owned hypothesis-elimination loop, built on LangGraph. Replaces the
deterministic /api/agentic/query planning+execution+synthesis.

LangGraph drives the control flow (nodes + conditional edges + termination); the
rich WorkflowState and the per-run routing context live in a closure, because
LangGraph reconstructs its channel state between nodes and would not preserve a
live brain object or transient routing flags. Safety sits in front (CP4 gate) and
behind (governance + CP2, applied by the caller); the brain is powerful inside the
loop and untrusted at the boundaries."""
from __future__ import annotations

import re
import time
import uuid
from typing import TypedDict

from langgraph.graph import StateGraph, END

from raphi.orchestrators.state import Hypothesis, WorkflowState
from raphi.orchestrators.prompt_assembler import build_prompt, STOP_SEQUENCES
from raphi.orchestrators.answer_text import weighed_answer
from raphi.orchestrators.transcript_parser import parse_step
from raphi.orchestrators.grounding import (
    validate_elimination, validate_answer, grounding_set,
)
from raphi.orchestrators.cp4_tool_gate import check_request
from raphi.orchestrators.evidence_resolver import evidence_sources, resolve
from raphi.brain.factory import get_brain
from backend.retrieval_guardrail import screen_retrieval_result

ITERATION_CAP = 8
MAX_NOOP_REFUNDS = 3

_MATERIALITY_QUESTION = re.compile(r"\bmaterial(?:ity|ly)?\b", re.IGNORECASE)
# Evidence kinds that size a risk (revenue, margins, scale): a materiality
# conclusion must rest on at least one of them, not on filing language alone.
QUANTITATIVE_ANCHOR_KINDS = frozenset({"financial_fundamentals", "market_state"})


def _normalize_focus(focus: str) -> str:
    """Lower-case, punctuation to spaces, whitespace collapsed — the focus part
    of an exhaustion key, shared by the recording and the checking side."""
    return " ".join(re.sub(r"[^\w\s]", " ", (focus or "").lower()).split())


def _invalid_status_message(hyp_id: str, status) -> str:
    valid = " | ".join(Hypothesis.STATUS_ORDER)
    return (f"hypothesis {hyp_id} used status {status!r}, which is not allowed. "
            f"Valid statuses: {valid}. Use \"eliminated\" only with a verbatim span "
            "that rules the hypothesis out; otherwise leave it open.")


def _malformed_update_message(hyp_id: str) -> str:
    valid = "|".join(Hypothesis.STATUS_ORDER)
    return (f"the update for {hyp_id} is malformed. Use exactly: {hyp_id} [<{valid}>] "
            f"obs=<observation_id> span=\"<verbatim text>\" with nothing after the "
            "closing quote.")


def _parse_error_message(parse_error: dict) -> str:
    if parse_error["code"] == "invalid_status":
        return _invalid_status_message(parse_error["hyp_id"], parse_error["status"])
    return _malformed_update_message(parse_error["hyp_id"])


_TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")


def _ms(since: float) -> int:
    return round((time.perf_counter() - since) * 1000)


def _total_timings(timings: dict, started: float) -> None:
    turns = timings["turns"]
    timings["total_ms"] = _ms(started)
    timings["brain_ms"] = sum(t["brain_ms"] for t in turns)
    timings["tool_ms"] = sum(c["ms"] for t in turns for c in t["tools"])
    for key in _TOKEN_KEYS:
        timings[key] = sum(t[key] or 0 for t in turns)


class _Tick(TypedDict, total=False):
    tick: int


def run_react_loop(query: str, *, brain=None, verifier=None,
                   history=None, user_context=None) -> WorkflowState:
    state = WorkflowState(
        run_id=str(uuid.uuid4()), user_query=query, intent="agentic",
        risk_class="medium", entities=[], tickers=[])
    if user_context and user_context.get("validated_tickers"):
        state.validated_tickers = list(user_context["validated_tickers"])
    if user_context and user_context.get("as_of"):
        state.as_of = str(user_context["as_of"])
    if user_context and user_context.get("fixed_hypotheses"):
        for spec in user_context["fixed_hypotheses"]:
            state.hypotheses.append(Hypothesis(id=str(spec["id"]), claim=str(spec["claim"])))
            if spec.get("label"):
                state.hypothesis_labels[str(spec["id"])] = str(spec["label"])
        state.fixed_hypotheses = True

    the_brain = brain or get_brain()
    state.brain_descriptor = getattr(the_brain, "descriptor", "")
    ctx = {"brain": the_brain, "verifier": verifier, "budget": {},
           "pending_action": None, "final_answer": None, "reprompt": "",
           "noop_refunds": 0, "exhausted": set()}

    def reason(_: _Tick) -> _Tick:
        state.iteration += 1
        prompt = build_prompt(state)
        if ctx["reprompt"]:
            prompt += f"\n\nYour previous step was rejected: {ctx['reprompt']}\nTry again."
            ctx["reprompt"] = ""
        asked = time.perf_counter()
        out = ctx["brain"].generate(prompt, STOP_SEQUENCES)
        usage = out.usage or {}
        state.timings["turns"].append({
            "turn": len(state.timings["turns"]) + 1, "brain_ms": _ms(asked),
            **{key: usage.get(key) for key in _TOKEN_KEYS}, "tools": []})
        step = parse_step(out.text)
        state.transcript.append(step)

        rejected = False
        staged_hypotheses = {}
        available_hypotheses = {h.id: h for h in state.hypotheses}
        parse_messages = []
        for parse_error in step.parse_errors:
            state.rejections.append({"reason": parse_error["code"],
                                     "target": parse_error["hyp_id"],
                                     "status": parse_error["status"]})
            parse_messages.append(_parse_error_message(parse_error))
            rejected = True

        for hypothesis in step.hypotheses:
            if hypothesis.id in staged_hypotheses:
                reason = f"hypothesis id {hypothesis.id} was declared more than once"
                state.rejections.append({"reason": "duplicate_hypothesis", "target": hypothesis.id})
                ctx["reprompt"] = reason
                rejected = True
                continue
            existing = available_hypotheses.get(hypothesis.id)
            if existing:
                continue
            if state.fixed_hypotheses:
                fixed_ids = ", ".join(h.id for h in state.hypotheses)
                state.rejections.append({"reason": "hypotheses_fixed", "target": hypothesis.id})
                ctx["reprompt"] = (f"the hypotheses are fixed by the question ({fixed_ids}) and are "
                                   f"its possible answers; {hypothesis.id} was not added. Weigh "
                                   "specific mechanisms in Thought and update only "
                                   f"{fixed_ids}.")
                rejected = True
                continue
            if hypothesis.status != "open":
                reason = f"new hypothesis {hypothesis.id} must start open"
                state.rejections.append({"reason": "new_hypothesis_not_open", "target": hypothesis.id})
                ctx["reprompt"] = reason
                rejected = True
                continue
            staged_hypotheses[hypothesis.id] = hypothesis
            available_hypotheses[hypothesis.id] = hypothesis

        staged_updates = []
        staged_update_lines = []   # valid updates, as written, for the discarded-step note
        seen_update_ids = set()
        saw_noop_update = False
        for upd in step.updates:
            hyp_id = upd.get("hyp_id", "")
            hypothesis = available_hypotheses.get(hyp_id)

            # The prompt restates every hypothesis status. Treat an echoed status
            # as a harmless no-op rather than an invalid transition or a second
            # attempt to ground the same elimination.
            if (hypothesis is not None
                    and upd.get("new_status", "") in hypothesis.VALID_STATUSES
                    and upd.get("new_status", "") == hypothesis.status):
                saw_noop_update = True
                continue

            if hyp_id in seen_update_ids:
                reason = f"hypothesis {hyp_id} may only be updated once per reasoning step"
                state.rejections.append({"reason": "duplicate_hypothesis_update", "target": hyp_id})
                ctx["reprompt"] = reason
                rejected = True
                continue
            seen_update_ids.add(hyp_id)

            if hypothesis is None:
                reason = f"hypothesis {hyp_id!r} does not exist"
                state.rejections.append({"reason": "unknown_hypothesis", "target": hyp_id})
                ctx["reprompt"] = reason
                rejected = True
                continue

            new_status = upd.get("new_status", "")
            if new_status not in hypothesis.VALID_STATUSES:
                reason = _invalid_status_message(hyp_id, new_status)
                state.rejections.append({"reason": "invalid_status", "target": hyp_id,
                                         "status": new_status})
                ctx["reprompt"] = reason
                rejected = True
                continue

            if not hypothesis.can_transition_to(new_status):
                reason = f"invalid hypothesis transition: {hypothesis.status!r} -> {new_status!r}"
                state.rejections.append({"reason": "invalid_hypothesis_transition", "target": hyp_id})
                ctx["reprompt"] = reason
                rejected = True
                continue

            cited_status = state.evidence_status.get(upd.get("observation_id", ""), {})
            if cited_status.get("status") == "unavailable":
                reason = (f"observation {upd.get('observation_id')} is EVIDENCE UNAVAILABLE "
                          f"({cited_status.get('reason')}): it holds no evidence and cannot "
                          "ground a status change")
                state.rejections.append({"reason": "cites_unavailable_evidence",
                                         "target": hyp_id})
                ctx["reprompt"] = reason
                rejected = True
                continue
            if cited_status.get("status") == "metadata_only":
                reason = (f"observation {upd.get('observation_id')} lists filing records "
                          "(filing metadata only) and holds no filing text, so it cannot "
                          "ground a status change; request filing_disclosure to retrieve "
                          "filing text")
                state.rejections.append({"reason": "cites_metadata_only",
                                         "target": hyp_id})
                ctx["reprompt"] = reason
                rejected = True
                continue

            ok, why = validate_elimination(upd, state.observations)
            if ok and new_status == "eliminated" and cited_status.get("can_eliminate") is False:
                state.rejections.append({"reason": "past_prices_cannot_eliminate",
                                         "target": hyp_id})
                ctx["reprompt"] = (f"observation {upd.get('observation_id')} holds past price "
                                   "ratios (returns, drawdown, volatility): they describe what "
                                   "already happened and cannot eliminate a hypothesis about "
                                   "the future. They may strengthen one; eliminate only with "
                                   "evidence that refutes the claim")
                rejected = True
                continue
            if (ok and new_status == "eliminated" and ctx["verifier"] is not None
                    and not ctx["verifier"].verify(hypothesis.claim,
                                                   state.observations[upd["observation_id"]],
                                                   upd.get("span", ""))):
                state.rejections.append({"reason": "unverified_elimination", "target": hyp_id})
                rivals = [h.id for h in state.hypotheses
                          if h.id != hyp_id and h.status != "eliminated"]
                ctx["reprompt"] = (f"the quoted span does not refute {hyp_id} "
                                   f"({hypothesis.claim!r}); it stays {hypothesis.status}. "
                                   "Eliminate only with a span that rules the claim out")
                if rivals:
                    ctx["reprompt"] += (f". If this span supports {' or '.join(rivals)}, record "
                                        f"it as strengthening {' or '.join(rivals)} instead")
                rejected = True
                continue
            if not ok:
                if hypothesis.status == "eliminated" and new_status == "strengthened":
                    rejection_reason = "ungrounded_resurrection"
                elif hypothesis.status == "open" and new_status == "strengthened":
                    rejection_reason = "ungrounded_strengthening"
                else:
                    rejection_reason = "ungrounded_elimination"
                state.rejections.append({"reason": rejection_reason,
                                         "target": hyp_id})
                ctx["reprompt"] = why
                rejected = True
                continue
            staged_updates.append((hypothesis, new_status, upd["observation_id"], upd.get("span", "")))
            staged_update_lines.append(
                f'{hyp_id} [{new_status}] obs={upd["observation_id"]} span="{upd.get("span", "")}"')

        # Parse-error guidance (valid statuses, update grammar) must survive any
        # later rejection in the same step: parse messages first, then the other.
        if parse_messages:
            messages = list(dict.fromkeys(parse_messages))
            if ctx["reprompt"] and ctx["reprompt"] not in messages:
                messages.append(ctx["reprompt"])
            ctx["reprompt"] = "\n".join(messages)

        # A rejected step is discarded whole; say which valid parts were lost so
        # the brain resends them instead of silently dropping good evidence.
        if rejected and (staged_update_lines or staged_hypotheses):
            lost = staged_update_lines + [f"new hypothesis {hid}" for hid in staged_hypotheses]
            ctx["reprompt"] += ("\nThis whole step was discarded, so its valid parts were not "
                                "applied either: " + "; ".join(lost)
                                + ". Resend the valid parts in your next step.")

        # Commit hypotheses and evidence updates together. A malformed or rejected
        # update must not leave half of a reasoning step applied to the workflow.
        if not rejected:
            if step.need:
                state.need = step.need
            state.hypotheses.extend(staged_hypotheses.values())
            for hypothesis, new_status, observation_id, span in staged_updates:
                hypothesis.transition_to(new_status, observation_id)
                state.grounding_spans.setdefault(hypothesis.id, {}).setdefault(
                    new_status, {})[observation_id] = span

        # A rejected state change invalidates the rest of the step: do not honor an
        # action or answer emitted in the same breath — force a re-prompt instead.
        if rejected:
            ctx["pending_action"] = None
            ctx["final_answer"] = None
        else:
            ctx["pending_action"] = step.action if step.kind == "action" else None
            ctx["final_answer"] = step.answer if step.kind == "answer" else None

        noop_only = (
            saw_noop_update
            and not rejected
            and not staged_hypotheses
            and not staged_updates
            and step.action is None
            and step.answer is None
        )
        if noop_only and ctx["noop_refunds"] < MAX_NOOP_REFUNDS:
            state.iteration -= 1
            ctx["noop_refunds"] += 1
        return {"tick": state.iteration}

    def act(_: _Tick) -> _Tick:
        req = ctx["pending_action"]
        focus_key = (req.kind, req.subject, _normalize_focus(req.focus))
        if (req.kind, req.subject) in ctx["exhausted"] or focus_key in ctx["exhausted"]:
            state.rejections.append({"reason": "evidence_kind_exhausted",
                                     "target": f"{req.kind}:{req.subject}"})
            if (req.kind, req.subject) in ctx["exhausted"]:
                ctx["reprompt"] = (
                    f"evidence kind {req.kind!r} already returned EVIDENCE UNAVAILABLE for "
                    f"{req.subject!r}; request a different evidence kind or give a final "
                    "Answer with what is already grounded")
            else:
                ctx["reprompt"] = (
                    f"evidence kind {req.kind!r} already returned no matching passage for "
                    f"{req.subject!r} with focus {req.focus!r}; try a different focus or "
                    "a different evidence kind, or give a final Answer with what is "
                    "already grounded")
            ctx["pending_action"] = None
            return {"tick": state.iteration}
        ok, why = check_request(req, state, ctx["budget"])
        if not ok:
            state.rejections.append({"reason": "gate_denied", "target": why})
            ctx["reprompt"] = why
            ctx["pending_action"] = None
            return {"tick": state.iteration}
        fetched = time.perf_counter()
        resolved = resolve(req, state)
        state.timings["turns"][-1]["tools"].append({
            "kind": req.kind, "subject": req.subject, "focus": req.focus, "ms": _ms(fetched),
            "status": (resolved.unavailable.reason if resolved.unavailable is not None
                       else "metadata_only" if resolved.metadata_only else "ok")})
        obs_id = f"ev_{len(state.observations) + 1}"
        if resolved.unavailable is not None:
            # Retrieval failed loudly: show the brain the explicit unavailable
            # notice, record why, and never treat it as retrieved evidence.
            state.observations[obs_id] = resolved.observation_text
            state.evidence_status[obs_id] = {
                "status": "unavailable", "reason": resolved.unavailable.reason,
                "kind": req.kind, "subject": req.subject,
            }
            if resolved.unavailable.reason == "no_matching_passage":
                # The source was retrieved; only this focus matched nothing, so a
                # different focus on the same subject may still resolve.
                ctx["exhausted"].add(focus_key)
            else:
                ctx["exhausted"].add((req.kind, req.subject))
        else:
            screened = screen_retrieval_result(req.kind, {"text": resolved.observation_text})
            state.observations[obs_id] = screened.get("text", resolved.observation_text)
            state.retrieval_results[obs_id] = resolved.packets
            state.evidence_sources[obs_id] = evidence_sources(resolved.packets)
            # Metadata-only records are shown to the brain (they guide the next
            # request) but never ground a status change; they do not exhaust the kind.
            state.evidence_status[obs_id] = {
                "status": "metadata_only" if resolved.metadata_only else "ok",
                "kind": req.kind, "subject": req.subject,
            }
            if state.as_of and req.kind == "market_state":
                # Past price ratios: may strengthen, never eliminate.
                state.evidence_status[obs_id]["can_eliminate"] = False
        ctx["budget"][req.kind] = ctx["budget"].get(req.kind, 0) + 1
        ctx["budget"]["__total__"] = ctx["budget"].get("__total__", 0) + 1
        ctx["pending_action"] = None
        return {"tick": state.iteration}

    def finalize(_: _Tick) -> _Tick:
        survivors = [h for h in state.hypotheses if h.status != "eliminated"]
        eliminated = [h for h in state.hypotheses if h.status == "eliminated"]

        def record_outcome(status: str, reason: str, withheld_answer: str | None,
                           *, concluded=None, basis: str | None = None) -> None:
            # basis: "eliminated" = every rival answer was ruled out on cited evidence;
            # "weighed" = only one answer has grounded support (nothing ruled out).
            state.outcome = {
                "status": status,
                "reason": reason,
                "survivors": [h.id for h in survivors],
                "eliminated": [h.id for h in eliminated],
                "withheld_answer": withheld_answer,
                "verdict": state.hypothesis_labels.get(concluded.id) if concluded else None,
                "basis": basis,
            }

        def conclude(answer: str, withheld_answer: str | None = None) -> None:
            state.final_answer = answer
            record_outcome("CONCLUDED", "single_survivor", withheld_answer,
                           concluded=survivors[0], basis="eliminated")

        def conclude_weighed(h, rivals) -> None:
            # Fixed answer hypotheses only: a forward-looking question cannot be
            # settled by ruling an answer out, so the one answer with grounded
            # support wins, labelled as weighed rather than proven.
            support = ", ".join(h.supporting_ev)
            state.final_answer = (
                f"Weighed conclusion (no answer was ruled out): {h.claim} "
                f"[supported by: {support}]. "
                + " ".join(f"{r.claim!r} has no grounded support." for r in rivals))
            state.add_uncertainty_flag("weighed_verdict")
            record_outcome("CONCLUDED", "weighed", ctx["final_answer"],
                           concluded=h, basis="weighed")

        def conclude_mixed(supported) -> None:
            # Free-form questions: several explanations still stand, at least one with
            # grounded support. Say what is supported and what is not, rather than
            # nothing. No verdict: the evidence did not settle it.
            cited = {obs for h in supported for obs in h.supporting_ev}
            state.final_answer = weighed_answer(state, size_unknown=lacks_required_anchor(cited))
            state.add_uncertainty_flag("weighed_verdict")
            basis = "weighed" if len(supported) == 1 else "weighed_mixed"
            record_outcome("CONCLUDED", basis, ctx["final_answer"], basis=basis)

        def synthesized_lone_survivor_conclusion() -> str:
            # This helper is called only for the one-survivor, at-least-one-
            # elimination path below.
            h = survivors[0]
            cites = sorted({e for el in eliminated for e in el.contradicting_ev})
            ruled_out = "; ".join(
                f"{el.claim!r} (contradicted by {', '.join(el.contradicting_ev)})"
                for el in eliminated)
            return (
                f"Conclusion: {h.claim}"
                + (f" [cites: {', '.join(cites)}]" if cites else "")
                + f"\nThe competing explanations were eliminated on cited evidence: {ruled_out}."
            )

        def answer_references_survivor(answer: str) -> bool:
            h = survivors[0]
            if re.search(rf"(?<!\w){re.escape(h.id)}(?!\w)", answer, re.IGNORECASE):
                return True
            normalized_answer = " ".join(answer.split()).casefold()
            normalized_claim = " ".join(h.claim.split()).casefold()
            return normalized_claim in normalized_answer

        def mark_uncertain(reason: str, *, unsupported_answer: bool = False) -> None:
            state.final_answer = (
                f"UNCERTAIN ({reason}): I could not conclude with the available evidence. "
                f"Remaining open: {[h.claim for h in survivors]}. "
                f"Eliminated: {[h.claim for h in eliminated]}."
            )
            if unsupported_answer:
                state.final_answer += "\n\n[unsupported: answer cited non-discriminating evidence]"
            state.add_uncertainty_flag(f"uncertain:{reason}")
            record_outcome("UNCERTAIN", reason, ctx["final_answer"])

        def is_materiality_question() -> bool:
            return bool(_MATERIALITY_QUESTION.search(f"{state.user_query} {state.need}"))

        def has_quantitative_anchor(observation_ids) -> bool:
            for obs_id in observation_ids:
                status = state.evidence_status.get(obs_id, {})
                if (status.get("status") == "ok"
                        and status.get("kind") in QUANTITATIVE_ANCHOR_KINDS):
                    return True
            return False

        def lacks_required_anchor(observation_ids) -> bool:
            return is_materiality_question() and not has_quantitative_anchor(observation_ids)

        if len(survivors) == 1 and eliminated:
            if ctx["final_answer"]:
                ok, _why = validate_answer(state)
                answer_steps = [s for s in state.transcript if s.kind == "answer"]
                answer_citations = answer_steps[-1].citations if answer_steps else []
                if ok and lacks_required_anchor(answer_citations):
                    mark_uncertain("no_quantitative_anchor")
                elif ok:
                    if answer_references_survivor(ctx["final_answer"]):
                        conclude(ctx["final_answer"])
                    else:
                        state.add_uncertainty_flag("answer_rewritten_to_survivor")
                        conclude(synthesized_lone_survivor_conclusion(),
                                 ctx["final_answer"])
                else:
                    state.add_uncertainty_flag("answer_unsupported_citations")
                    mark_uncertain("answer_cites_non_discriminating_evidence",
                                   unsupported_answer=True)
            elif lacks_required_anchor(grounding_set(state)):
                mark_uncertain("no_quantitative_anchor")
            else:
                conclude(synthesized_lone_survivor_conclusion())
        elif not survivors:
            mark_uncertain("no_survivors")
        elif len(survivors) == 1:
            mark_uncertain("no_grounded_elimination")
        elif state.fixed_hypotheses and sum(h.status == "strengthened" for h in survivors) == 1:
            supported = next(h for h in survivors if h.status == "strengthened")
            rivals = [h for h in survivors if h is not supported]
            if lacks_required_anchor(supported.supporting_ev):
                mark_uncertain("no_quantitative_anchor")
            else:
                conclude_weighed(supported, rivals)
        elif not state.fixed_hypotheses and any(h.status == "strengthened" for h in survivors):
            conclude_mixed([h for h in survivors if h.status == "strengthened"])
        else:
            reason = "iteration_cap" if state.iteration >= ITERATION_CAP else "multiple_open"
            mark_uncertain(reason)
        return {"tick": state.iteration}

    def route_after_reason(_: _Tick) -> str:
        if ctx["final_answer"] or state.iteration >= ITERATION_CAP:
            return "finalize"
        if ctx["pending_action"] is not None:
            return "act"
        return "reason"

    g = StateGraph(_Tick)
    g.add_node("reason", reason)
    g.add_node("act", act)
    g.add_node("finalize", finalize)
    g.set_entry_point("reason")
    g.add_conditional_edges("reason", route_after_reason,
                            {"reason": "reason", "act": "act", "finalize": "finalize"})
    g.add_edge("act", "reason")
    g.add_edge("finalize", END)
    app = g.compile()

    started = time.perf_counter()
    state.timings = {"turns": []}
    try:
        app.invoke({"tick": 0}, {"recursion_limit": 50})
    finally:
        _total_timings(state.timings, started)
    return state
