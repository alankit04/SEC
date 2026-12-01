"""D1. Live prompts keep their unchanging part first so Claude can reuse it."""
from types import SimpleNamespace

import pytest

from raphi.brain.interface import CacheablePrompt
from raphi.orchestrators.prompt_assembler import build_prompt
from raphi.orchestrators.state import Hypothesis, WorkflowState


def _state(fixed=False, obs=0, status="open"):
    s = WorkflowState(run_id="r", user_query="Does DUK face risk?", intent="agentic",
                      risk_class="medium", entities=[], tickers=[])
    s.validated_tickers, s.fixed_hypotheses, s.need = ["DUK"], fixed, "decide"
    s.hypotheses = [Hypothesis(id="H1", claim="a", status=status), Hypothesis(id="H2", claim="b")]
    s.observations = {f"ev_{i}": f"[kind] text {i} " + "x" * 50 for i in range(1, obs + 1)}
    return s


def test_each_prompt_extends_the_previous_ones_cacheable_prefix():
    a, b = build_prompt(_state(obs=1)), build_prompt(_state(obs=2, status="strengthened"))
    assert isinstance(a, CacheablePrompt) and "".join(a.segments) + a.tail == a
    assert b.segments[:len(a.segments)] == a.segments and len(b.segments) == len(a.segments) + 1
    assert "[status: strengthened]" in b.tail and "[status:" not in "".join(b.segments[1:])


def test_the_prompt_still_holds_everything_the_brain_needs():
    p = build_prompt(_state(obs=2))
    for part in ("Reason by ELIMINATION", "Does DUK face risk?", "Need: decide", "H1 a [status: open]",
                 "ev_1: [kind] text 1", "ev_2: [kind] text 2", "Emit your next reasoning step now."):
        assert part in p


def test_a_rejection_note_goes_in_the_tail_and_keeps_the_prefix():
    p = build_prompt(_state(obs=1))
    q = p.with_suffix("\n\nYour previous step was rejected: x\nTry again.")
    assert q.segments == p.segments and q == str(p) + "\n\nYour previous step was rejected: x\nTry again."


def test_fixed_answer_prompts_used_for_training_and_exams_are_unchanged():
    p = build_prompt(_state(fixed=True, obs=1))
    assert not isinstance(p, CacheablePrompt)
    assert p.index("Current hypotheses:") < p.index("Observations so far:")


def _sent(monkeypatch, prompt):
    import anthropic
    from raphi.brain.claude import ClaudeBrain
    sent = {}
    msg = SimpleNamespace(content=[SimpleNamespace(text="x")], stop_reason="end_turn", usage=None)
    def create(**kw):
        sent.update(kw)
        return msg
    monkeypatch.setattr(anthropic, "Anthropic",
                        lambda **k: SimpleNamespace(messages=SimpleNamespace(create=create)))
    ClaudeBrain().generate(prompt, ["Observation:"])
    return sent["messages"][0]["content"]


def test_claude_marks_the_last_stable_block_and_never_the_tail(monkeypatch):
    prompt = build_prompt(_state(obs=2))
    blocks = _sent(monkeypatch, prompt)
    assert "".join(b["text"] for b in blocks) == prompt
    marked = [i for i, b in enumerate(blocks) if "cache_control" in b]
    assert marked == [0, len(blocks) - 2]                # static part, last observation
    assert blocks[marked[-1]]["cache_control"] == {"type": "ephemeral"}


def test_a_plain_prompt_is_sent_as_before(monkeypatch):
    assert _sent(monkeypatch, "plain") == "plain"


def test_caching_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("RAPHI_PROMPT_CACHE", "0")
    prompt = build_prompt(_state(obs=1))
    assert _sent(monkeypatch, prompt) == str(prompt)
