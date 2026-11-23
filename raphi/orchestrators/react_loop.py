"""The owned hypothesis-elimination loop, built on LangGraph. Replaces the
deterministic /api/agentic/query planning+execution+synthesis.

LangGraph drives the control flow (nodes + conditional edges + termination); the
rich WorkflowState and the per-run routing context live in a closure, because
LangGraph reconstructs its channel state between nodes and would not preserve a
live brain object or transient routing flags. Safety sits in front (CP4 gate) and
behind (governance + CP2, applied by the caller); the brain is powerful inside the
loop and untrusted at the boundaries."""
from __future__ import annotations

import uuid
from typing import TypedDict

from langgraph.graph import StateGraph, END

from raphi.orchestrators.state import WorkflowState
from raphi.orchestrators.prompt_assembler import build_prompt, STOP_SEQUENCES
from raphi.orchestrators.transcript_parser import parse_step
from raphi.orchestrators.grounding import validate_elimination, validate_answer
from raphi.orchestrators.cp4_tool_gate import check_request
from raphi.orchestrators.evidence_resolver import resolve
from raphi.brain.factory import get_brain
from backend.retrieval_guardrail import screen_retrieval_result

ITERATION_CAP = 8


class _Tick(TypedDict, total=False):
    tick: int


def run_react_loop(query: str, *, brain=None, verifier=None,
                   history=None, user_context=None) -> WorkflowState:
    state = WorkflowState(
        run_id=str(uuid.uuid4()), user_query=query, intent="agentic",
        risk_class="medium", entities=[], tickers=[])
    if user_context and user_context.get("validated_tickers"):
        state.validated_tickers = list(user_context["validated_tickers"])

    the_brain = brain or get_brain()
    state.brain_descriptor = getattr(the_brain, "descriptor", "")
    ctx = {"brain": the_brain, "verifier": verifier, "budget": {},
           "pending_action": None, "final_answer": None, "reprompt": ""}

    def reason(_: _Tick) -> _Tick:
        state.iteration += 1
        prompt = build_prompt(state)
        if ctx["reprompt"]:
            prompt += f"\n\nYour previous step was rejected: {ctx['reprompt']}\nTry again."
            ctx["reprompt"] = ""
        out = ctx["brain"].generate(prompt, STOP_SEQUENCES)
        step = parse_step(out.text)
        state.transcript.append(step)

        rejected = False
        staged_hypotheses = {}
        available_hypotheses = {h.id: h for h in state.hypotheses}
        for parse_error in step.parse_errors:
            state.rejections.append({"reason": "invalid_hypothesis_status", "target": parse_error})
            ctx["reprompt"] = parse_error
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
                if existing.claim != hypothesis.claim or existing.status != hypothesis.status:
                    reason = f"hypothesis {hypothesis.id} must retain its current claim and status"
                    state.rejections.append({"reason": "hypothesis_restatement_mismatch", "target": hypothesis.id})
                    ctx["reprompt"] = reason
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
        seen_update_ids = set()
        for upd in step.updates:
            hyp_id = upd.get("hyp_id", "")
            if hyp_id in seen_update_ids:
                reason = f"hypothesis {hyp_id} may only be updated once per reasoning step"
                state.rejections.append({"reason": "duplicate_hypothesis_update", "target": hyp_id})
                ctx["reprompt"] = reason
                rejected = True
                continue
            seen_update_ids.add(hyp_id)

            hypothesis = available_hypotheses.get(hyp_id)
            if hypothesis is None:
                reason = f"hypothesis {hyp_id!r} does not exist"
                state.rejections.append({"reason": "unknown_hypothesis", "target": hyp_id})
                ctx["reprompt"] = reason
                rejected = True
                continue

            new_status = upd.get("new_status", "")
            if new_status not in hypothesis.VALID_STATUSES:
                reason = f"invalid hypothesis status {new_status!r}"
                state.rejections.append({"reason": "invalid_hypothesis_status", "target": hyp_id})
                ctx["reprompt"] = reason
                rejected = True
                continue
            if not hypothesis.can_transition_to(new_status):
                reason = f"invalid hypothesis transition: {hypothesis.status!r} -> {new_status!r}"
                state.rejections.append({"reason": "invalid_hypothesis_transition", "target": hyp_id})
                ctx["reprompt"] = reason
                rejected = True
                continue

            ok, why = validate_elimination(upd, state.observations)
            if not ok:
                state.rejections.append({"reason": "ungrounded_elimination",
                                         "target": hyp_id})
                ctx["reprompt"] = why
                rejected = True
                continue
            staged_updates.append((hypothesis, new_status, upd["observation_id"]))

        # Commit hypotheses and evidence updates together. A malformed or rejected
        # update must not leave half of a reasoning step applied to the workflow.
        if not rejected:
            if step.need:
                state.need = step.need
            state.hypotheses.extend(staged_hypotheses.values())
            for hypothesis, new_status, observation_id in staged_updates:
                hypothesis.transition_to(new_status, observation_id)

        # A rejected state change invalidates the rest of the step: do not honor an
        # action or answer emitted in the same breath — force a re-prompt instead.
        if rejected:
            ctx["pending_action"] = None
            ctx["final_answer"] = None
        else:
            ctx["pending_action"] = step.action if step.kind == "action" else None
            ctx["final_answer"] = step.answer if step.kind == "answer" else None
        return {"tick": state.iteration}

    def act(_: _Tick) -> _Tick:
        req = ctx["pending_action"]
        ok, why = check_request(req, state, ctx["budget"])
        if not ok:
            state.rejections.append({"reason": "gate_denied", "target": why})
            ctx["reprompt"] = why
            ctx["pending_action"] = None
            return {"tick": state.iteration}
        resolved = resolve(req, state)
        screened = screen_retrieval_result(req.kind, {"text": resolved.observation_text})
        obs_id = f"ev_{len(state.observations) + 1}"
        state.observations[obs_id] = screened.get("text", resolved.observation_text)
        state.retrieval_results[obs_id] = resolved.packets
        ctx["budget"][req.kind] = ctx["budget"].get(req.kind, 0) + 1
        ctx["budget"]["__total__"] = ctx["budget"].get("__total__", 0) + 1
        ctx["pending_action"] = None
        return {"tick": state.iteration}

    def finalize(_: _Tick) -> _Tick:
        if ctx["final_answer"]:
            ok, _why = validate_answer(state)
            if ok:
                state.final_answer = ctx["final_answer"]
            else:
                state.final_answer = (ctx["final_answer"] +
                    "\n\n[unsupported: answer cited non-discriminating evidence]")
                state.uncertainty_flags.append("answer_unsupported_citations")
        else:
            survivors = [h for h in state.hypotheses if h.status != "eliminated"]
            eliminated = [h for h in state.hypotheses if h.status == "eliminated"]
            if len(survivors) == 1 and eliminated:
                # Lone survivor: the eliminations did the work. Synthesize the
                # conclusion from the surviving hypothesis and the cited evidence
                # that killed its competitors — a grounded answer, not a punt.
                h = survivors[0]
                cites = sorted({e for el in eliminated for e in el.contradicting_ev})
                ruled_out = "; ".join(
                    f"{el.claim!r} (contradicted by {', '.join(el.contradicting_ev)})"
                    for el in eliminated)
                state.final_answer = (
                    f"Conclusion: {h.claim}"
                    + (f" [cites: {', '.join(cites)}]" if cites else "")
                    + f"\nThe competing explanations were eliminated on cited evidence: {ruled_out}.")
            else:
                state.final_answer = (
                    "I could not conclude with the available evidence. "
                    f"Remaining open: {[h.claim for h in survivors]}. "
                    f"Eliminated: {[h.claim for h in eliminated]}.")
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

    app.invoke({"tick": 0}, {"recursion_limit": 50})
    return state
