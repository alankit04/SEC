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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import TypedDict

from langgraph.graph import StateGraph, END

from raphi.orchestrators.state import Hypothesis, WorkflowState
from raphi.orchestrators.prompt_assembler import build_prompt, STOP_SEQUENCES
from raphi.orchestrators.answer_text import (
    concluded_text, fixed_weighed_answer, insufficient_text, lone_survivor_answer, say_changes,
    say_evidence, say_requests, uncertain_answer, weighed_answer, weighed_text, without_hypothesis_ids,
)
from raphi.orchestrators.transcript_parser import parse_step
from raphi.orchestrators.grounding import (
    validate_elimination, validate_answer, grounding_set,
)
from raphi.orchestrators.decision import CONCLUDED, WEIGHED, decide
from raphi.orchestrators.cp4_tool_gate import check_request
from raphi.orchestrators.evidence_resolver import evidence_sources, resolve
from raphi.orchestrators.validity import (
    FAMILIES, EntailmentVerifier, EvidencePolicy, required_families, rule_on_elimination, rule_on_support,
)
from raphi.brain.factory import get_brain, get_verifier_brain
from raphi.evidence import screen
from raphi.evidence.normalizer import described

ITERATION_CAP = 8
EARLY_ANSWER_REPROMPTS = 2   # answers sent back for skipping hypotheses, per run
MAX_NOOP_REFUNDS = 3
MAX_REQUESTS_PER_TURN = 3

_MATERIALITY_QUESTION = re.compile(r"\bmaterial(?:ity|ly)?\b", re.IGNORECASE)
# Evidence kinds that size a risk (revenue, margins, scale): a materiality
# conclusion must rest on at least one of them, not on filing language alone.
QUANTITATIVE_ANCHOR_KINDS = frozenset({"financial_fundamentals", "market_state", "debt_and_leverage"})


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
    timings["tool_wall_ms"] = sum(t["tool_wall_ms"] for t in turns)   # as waited: parallel calls overlap
    for key in _TOKEN_KEYS:
        timings[key] = sum(t[key] or 0 for t in turns)


class _Tick(TypedDict, total=False):
    tick: int


class RunCancelled(Exception):
    """Raised by an on_event callback to stop a run nobody is waiting for."""


def live_policy() -> EvidencePolicy:
    """The rules every user-facing question runs under."""
    return EvidencePolicy(verifier=EntailmentVerifier(get_verifier_brain()))


def run_react_loop(query: str, *, brain=None, verifier=None, policy: EvidencePolicy | None = None,
                   history=None, user_context=None, on_event=None) -> WorkflowState:
    """`on_event({"text": ...})` receives plain-language progress as it happens.
    `policy` governs live questions (see raphi.orchestrators.validity). Fixed-answer
    training and exam runs pass `verifier` instead and keep the rules they were built with."""
    def tell(text: str) -> None:
        if on_event is not None:
            on_event({"text": text})

    # Prepend up to the last 3 exchanges so the brain sees conversation context.
    effective_query = query
    if history:
        turns = []
        for turn in history[-6:]:
            role = str(turn.get("role", "")).capitalize()[:20]
            content = str(turn.get("content", "")).strip()[:400]
            if role and content:
                turns.append(f"{role}: {content}")
        if turns:
            effective_query = ("Prior conversation:\n" + "\n".join(turns) +
                               "\n\nCurrent question: " + query)

    state = WorkflowState(
        run_id=str(uuid.uuid4()), user_query=effective_query, intent="agentic",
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
    if state.fixed_hypotheses:
        policy = None
    state.strict = policy is not None

    the_brain = brain or get_brain()
    state.brain_descriptor = getattr(the_brain, "descriptor", "")
    ctx = {"brain": the_brain, "verifier": verifier, "budget": {},
           "pending_actions": [], "final_answer": None, "reprompt": "", "note": "",
           "noop_refunds": 0, "exhausted": set()}

    def adds_support(hypothesis, upd) -> bool:
        """A further source for a hypothesis already supported (live questions: the
        decision rule counts independent supports)."""
        return (policy is not None and hypothesis.status == "strengthened"
                and upd.get("observation_id") in state.evidence
                and upd.get("observation_id") not in hypothesis.supporting_ev)

    def reason(_: _Tick) -> _Tick:
        state.iteration += 1
        prompt = build_prompt(state)
        if ctx["reprompt"]:
            note = f"\n\nYour previous step was rejected: {ctx['reprompt']}\nTry again."
            prompt = prompt.with_suffix(note) if hasattr(prompt, "with_suffix") else prompt + note
            ctx["reprompt"] = ""
        if ctx["note"]:
            note = f"\n\n{ctx['note']}"
            prompt = prompt.with_suffix(note) if hasattr(prompt, "with_suffix") else prompt + note
            ctx["note"] = ""
        if not state.timings["turns"]:
            tell("Working out what to check for " + (", ".join(state.validated_tickers) or "this question"))
        elif not state.observations:
            tell("Still working out what to check")
        else:
            tell("Weighing the evidence")
        asked = time.perf_counter()
        out = ctx["brain"].generate(prompt, STOP_SEQUENCES)
        usage = out.usage or {}
        state.timings["turns"].append({
            "turn": len(state.timings["turns"]) + 1, "brain_ms": _ms(asked),
            **{key: usage.get(key) for key in _TOKEN_KEYS}, "tools": [], "tool_wall_ms": 0})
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
            if policy is not None:
                hypothesis.needs = required_families(hypothesis.claim, hypothesis.needs)
                if not hypothesis.needs:
                    state.rejections.append({"reason": "no_fact_families", "target": hypothesis.id})
                    ctx["reprompt"] = (f"{hypothesis.id} does not say what would rule it out. Declare it as: "
                                       f"{hypothesis.id} <claim> [needs: <families>] [status: open], choosing "
                                       f"from: {', '.join(FAMILIES)}")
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
                if not adds_support(hypothesis, upd):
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

            if not hypothesis.can_transition_to(new_status) and new_status != hypothesis.status:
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
            if ok and new_status == "eliminated" and cited_status.get("status") == "stale":
                state.rejections.append({"reason": "stale_cannot_eliminate", "target": hyp_id})
                ctx["reprompt"] = (f"observation {upd.get('observation_id')} is STALE (not the latest "
                                   "period, or too old): it may strengthen a hypothesis but cannot "
                                   f"eliminate one. Request current evidence to eliminate {hyp_id}")
                rejected = True
                continue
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
            if ok and policy is not None:
                ruling = (rule_on_elimination(state, hypothesis, upd["observation_id"], upd.get("span", ""), policy)
                          if new_status == "eliminated"
                          else rule_on_support(state, hypothesis, upd["observation_id"], upd.get("span", "")))
                if ruling.log:
                    state.verifier_log.append(ruling.log)
                if ruling.contradiction:
                    state.contradictions.append(ruling.contradiction)
                if not ruling.ok:
                    state.rejections.append({"reason": ruling.reason, "target": hyp_id})
                    ctx["reprompt"] = ruling.message
                    rejected = True
                    continue
            if (ok and new_status == "eliminated" and policy is None and ctx["verifier"] is not None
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
            for said in say_changes(staged_hypotheses.values(), staged_updates):
                tell(said)
            for hypothesis, new_status, observation_id, span in staged_updates:
                if new_status != hypothesis.status:
                    hypothesis.transition_to(new_status, observation_id)
                elif observation_id not in hypothesis.supporting_ev:
                    hypothesis.supporting_ev.append(observation_id)
                state.grounding_spans.setdefault(hypothesis.id, {}).setdefault(
                    new_status, {})[observation_id] = span

        # An answer before any hypothesis is set out skips the whole method (small local
        # models do this on turn one). Send it back with the format, a bounded number of
        # times; after that, finalize as usual and report insufficient evidence.
        if (not rejected and step.kind == "answer" and not state.hypotheses
                and not staged_hypotheses and ctx.get("early_answer_reprompts", 0) < EARLY_ANSWER_REPROMPTS):
            ctx["early_answer_reprompts"] = ctx.get("early_answer_reprompts", 0) + 1
            state.rejections.append({"reason": "answer_before_hypotheses", "target": None})
            ctx["reprompt"] = ("you answered before setting out any hypotheses. First write 'Need:', then "
                               "'Hypotheses:' with at least two competing explanations, one per line, as "
                               "'H1 <claim> [status: open]', then 'Thought:', 'Action:' and 'Action Input:' "
                               "to fetch evidence that separates them. Do not answer yet.")
            rejected = True

        # A rejected state change invalidates the rest of the step: do not honor an
        # action or answer emitted in the same breath — force a re-prompt instead.
        if rejected:
            ctx["pending_actions"] = []
            ctx["final_answer"] = None
        else:
            # Fixed-answer runs (training, exams) take one request per turn, as recorded.
            limit = 1 if state.fixed_hypotheses else MAX_REQUESTS_PER_TURN
            ctx["pending_actions"] = step.actions[:limit] if step.kind == "action" else []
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

    def refuse(req) -> str | None:
        """Why this request may not run, or None. Records the refusal."""
        focus_key = (req.kind, req.subject, _normalize_focus(req.focus))
        if (req.kind, req.subject) in ctx["exhausted"]:
            state.rejections.append({"reason": "evidence_kind_exhausted",
                                     "target": f"{req.kind}:{req.subject}"})
            return (f"evidence kind {req.kind!r} already returned EVIDENCE UNAVAILABLE for "
                    f"{req.subject!r}; request a different evidence kind or give a final "
                    "Answer with what is already grounded")
        if focus_key in ctx["exhausted"]:
            state.rejections.append({"reason": "evidence_kind_exhausted",
                                     "target": f"{req.kind}:{req.subject}"})
            return (f"evidence kind {req.kind!r} already returned no matching passage for "
                    f"{req.subject!r} with focus {req.focus!r}; try a different focus or "
                    "a different evidence kind, or give a final Answer with what is "
                    "already grounded")
        ok, why = check_request(req, state, ctx["budget"])
        if not ok:
            state.rejections.append({"reason": "gate_denied", "target": why})
            return why
        return None

    def fetch(req):
        begun = time.perf_counter()
        return resolve(req, state), _ms(begun)

    def add_observation(obs_id: str, text: str) -> None:
        state.observations[obs_id] = text
        state.observation_log.append((obs_id, text))

    def record(req, resolved, ms: int) -> list[str]:
        """Store what came back; returns the observation ids it is held under."""
        timing = {"kind": req.kind, "subject": req.subject, "focus": req.focus, "ms": ms,
                  "status": (resolved.unavailable.reason if resolved.unavailable is not None
                             else "metadata_only" if resolved.metadata_only else "ok")}
        state.timings["turns"][-1]["tools"].append(timing)
        unused = {"not_used": resolved.not_used} if resolved.not_used else {}
        if resolved.unavailable is not None:
            # Retrieval failed loudly: show the brain the explicit unavailable
            # notice, record why, and never treat it as retrieved evidence.
            obs_id = f"ev_{len(state.observations) + 1}"
            add_observation(obs_id, resolved.observation_text)
            for item in resolved.items[:1]:
                state.evidence[obs_id] = replace(item, id=obs_id)
            state.evidence_status[obs_id] = {
                "status": "unavailable", "reason": resolved.unavailable.reason,
                "kind": req.kind, "subject": req.subject, **unused,
            }
            if resolved.unavailable.reason == "no_matching_passage" and policy is None:
                # The source was retrieved; only this focus matched nothing, so a
                # different focus on the same subject may still resolve.
                ctx["exhausted"].add((req.kind, req.subject, _normalize_focus(req.focus)))
            else:
                ctx["exhausted"].add((req.kind, req.subject))
            return [obs_id]

        # One id per source. A kind with several sources words and packs each on its own.
        several = len(resolved.items) > 1
        held = []
        for n, item in enumerate(resolved.items or [None]):
            text = screen.guard_text(req.kind, described(item, req.focus) if several else resolved.observation_text)
            packets = [resolved.packets[n]] if several else resolved.packets
            item = replace(item, passage=screen.guard_text(req.kind, item.passage)) if item is not None else None
            same = None
            if item is not None and not state.fixed_hypotheses:
                same = screen.find_duplicate(state.evidence, item)
            if same is not None:
                state.evidence[same], new = screen.merge(state.evidence[same], item)
                if new:
                    state.observations[same] += f"\n{new}"
                    state.observation_log.append((same, f"(more from the same source)\n{text}"))
                else:
                    state.observation_log.append((same, "(this source again, nothing new)"))
                timing["status"] = "merged" if not several else timing["status"]
                held.append(same)
                continue
            obs_id = f"ev_{len(state.observations) + 1}"
            add_observation(obs_id, text)
            if item is not None:
                state.evidence[obs_id] = replace(item, id=obs_id)
            state.retrieval_results[obs_id] = packets
            state.evidence_sources[obs_id] = evidence_sources(packets)
            # Metadata-only records are shown to the brain (they guide the next
            # request) but never ground a status change; they do not exhaust the kind.
            stale = item is not None and item.status == "stale"
            state.evidence_status[obs_id] = {
                "status": "metadata_only" if resolved.metadata_only else "stale" if stale else "ok",
                "kind": req.kind, "subject": req.subject, **unused,
            }
            if stale or (state.as_of and req.kind == "market_state"):
                # Out of date, or past price ratios: may strengthen, never eliminate.
                state.evidence_status[obs_id]["can_eliminate"] = False
            held.append(obs_id)
        if not state.fixed_hypotheses:
            state.conflicts = screen.numeric_conflicts(state.evidence)
        return held

    def act(_: _Tick) -> _Tick:
        requests, ctx["pending_actions"] = ctx["pending_actions"], []
        approved, refusals, seen = [], [], set()
        for req in requests:
            key = (req.kind, req.subject, _normalize_focus(req.focus))
            if key in seen:
                continue
            seen.add(key)
            why = refuse(req)
            if why:
                refusals.append(why)
                continue
            approved.append(req)
            ctx["budget"][req.kind] = ctx["budget"].get(req.kind, 0) + 1
            ctx["budget"]["__total__"] = ctx["budget"].get("__total__", 0) + 1
        if not approved:
            ctx["reprompt"] = "\n".join(refusals)
            return {"tick": state.iteration}
        if refusals:
            ctx["note"] = "One of your requests was not run: " + "\n".join(refusals)
        for said in say_requests(approved):
            tell(said)
        begun = time.perf_counter()
        with ThreadPoolExecutor(max_workers=len(approved)) as pool:
            results = list(pool.map(fetch, approved))
        state.timings["turns"][-1]["tool_wall_ms"] = _ms(begun)
        for req, (resolved, ms) in zip(approved, results):
            for obs_id in record(req, resolved, ms):
                tell(say_evidence(state, obs_id))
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
            state.final_answer = without_hypothesis_ids(answer, state.hypotheses)
            record_outcome("CONCLUDED", "single_survivor", withheld_answer,
                           concluded=survivors[0], basis="eliminated")

        def conclude_weighed(h, rivals) -> None:
            # Fixed answer hypotheses only: a forward-looking question cannot be
            # settled by ruling an answer out, so the one answer with grounded
            # support wins, labelled as weighed rather than proven.
            state.final_answer = fixed_weighed_answer(h, rivals)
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

        def answer_references_survivor(answer: str) -> bool:
            h = survivors[0]
            if re.search(rf"(?<!\w){re.escape(h.id)}(?!\w)", answer, re.IGNORECASE):
                return True
            normalized_answer = " ".join(answer.split()).casefold()
            normalized_claim = " ".join(h.claim.split()).casefold()
            return normalized_claim in normalized_answer

        def mark_uncertain(reason: str) -> None:
            state.final_answer = uncertain_answer(state, reason)
            state.add_uncertainty_flag(f"uncertain:{reason}")
            record_outcome("UNCERTAIN", reason, ctx["final_answer"])

        def is_materiality_question() -> bool:
            return bool(_MATERIALITY_QUESTION.search(f"{state.user_query} {state.need}"))

        def has_quantitative_anchor(observation_ids) -> bool:
            for obs_id in observation_ids:
                status = state.evidence_status.get(obs_id, {})
                if (status.get("status") in ("ok", "stale")
                        and status.get("kind") in QUANTITATIVE_ANCHOR_KINDS):
                    return True
            return False

        def lacks_required_anchor(observation_ids) -> bool:
            return is_materiality_question() and not has_quantitative_anchor(observation_ids)

        if policy is not None:
            decision = decide(state)
            winner = decision.winner
            if decision.status == CONCLUDED:
                ok, _why = validate_answer(state)
                usable = bool(ctx["final_answer"]) and ok and answer_references_survivor(ctx["final_answer"])
                state.final_answer = concluded_text(state, winner, ctx["final_answer"] if usable else None)
            elif decision.status == WEIGHED:
                state.final_answer = weighed_text(state, winner)
                state.add_uncertainty_flag("weighed_verdict")
            else:
                state.final_answer = insufficient_text(state, decision.reason)
                state.add_uncertainty_flag(f"insufficient:{decision.reason}")
            record_outcome(decision.status, decision.reason, ctx["final_answer"], basis=decision.status.lower())
            state.outcome["winner"] = winner.id if winner is not None else None
            return {"tick": state.iteration}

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
                        conclude(lone_survivor_answer(state),
                                 ctx["final_answer"])
                else:
                    state.add_uncertainty_flag("answer_unsupported_citations")
                    mark_uncertain("answer_cites_non_discriminating_evidence")
            elif lacks_required_anchor(grounding_set(state)):
                mark_uncertain("no_quantitative_anchor")
            else:
                conclude(lone_survivor_answer(state))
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
        if ctx["pending_actions"]:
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
        state.timings["verifier_calls"] = len(state.verifier_log)
        state.timings["verifier_ms"] = sum(v.get("ms", 0) for v in state.verifier_log)
    return state
