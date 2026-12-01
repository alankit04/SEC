"""Phase B step 5: the final exam (scoreboard).

Every arm (brain) answers the SAME held-out questions, from eval tickers only.
Each run is scored against the real outcome. The report keeps conclusions reached
by elimination apart from weighed ones, counts UNCERTAIN honestly (it is not a
correct answer), and shows a per-answer confusion table so a brain that always says
NOT_MATERIAL cannot look good.
"""
import json

import pytest

import raphi.orchestrators.evidence_resolver as er
from backend.finetune import scoreboard as sb
from backend.finetune.brain_dataset import BrainInstance, _query
from raphi.brain.scripted import ScriptedBrain

NUMBERS = "Net margin (fiscal year ended 2018-09-29): 22.4%"


@pytest.fixture(autouse=True)
def _numbers(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {
        "ticker": kw.get("ticker"), "as_of": kw.get("as_of"), "summary": NUMBERS})


def _always_not_material(ticker):
    return ScriptedBrain(outputs=[
        f"Need: d\nThought: t\nAction: financial_fundamentals\n"
        f"Action Input: subject={ticker}; focus=scale; discriminates=H1,H2\n",
        f'Update:\nH2 [strengthened] obs=ev_1 span="{NUMBERS}"\nAnswer: H2.\nCites: ev_1\n'])


def _never_concludes(ticker):
    return ScriptedBrain(outputs=["Answer: unsure\nCites:\n"])


def _inst(t):
    return BrainInstance(ticker=t, as_of_date="2019-06-30", query=_query(t, "2019-06-30"))


TRUTH = {("AAA", "2019-06-30"): "NOT_MATERIAL", ("BBB", "2019-06-30"): "MATERIAL",
         ("CCC", "2019-06-30"): "NOT_MATERIAL", ("DDD", "2019-06-30"): "MATERIAL"}
EXAM = [_inst(t) for t in ("AAA", "BBB", "CCC", "DDD")]


def test_every_arm_answers_the_same_questions_and_is_scored(tmp_path):
    report = sb.run_exam(EXAM, truth=TRUTH, out_dir=tmp_path, eval_tickers={"AAA", "BBB", "CCC", "DDD"},
                         arms={"always_not": _always_not_material, "silent": _never_concludes},
                         max_questions=10)
    a = report["arms"]["always_not"]
    assert a["questions"] == 4 and a["concluded"] == 4 and a["correct"] == 2
    assert a["accuracy_all"] == 0.5             # correct / all questions
    assert a["accuracy_concluded"] == 0.5       # correct / concluded
    assert a["by_basis"] == {"weighed": {"n": 4, "correct": 2}}
    s = report["arms"]["silent"]
    assert s["concluded"] == 0 and s["correct"] == 0 and s["accuracy_all"] == 0.0
    assert s["accuracy_concluded"] is None      # nothing concluded: no accuracy to claim


def test_the_confusion_table_exposes_a_one_sided_brain(tmp_path):
    report = sb.run_exam(EXAM, truth=TRUTH, out_dir=tmp_path, eval_tickers={"AAA", "BBB", "CCC", "DDD"},
                         arms={"always_not": _always_not_material}, max_questions=10)
    confusion = report["arms"]["always_not"]["confusion"]
    assert confusion == {"MATERIAL": {"MATERIAL": 0, "NOT_MATERIAL": 2, "UNCERTAIN": 0},
                         "NOT_MATERIAL": {"MATERIAL": 0, "NOT_MATERIAL": 2, "UNCERTAIN": 0}}
    assert report["arms"]["always_not"]["recall"] == {"MATERIAL": 0.0, "NOT_MATERIAL": 1.0}


def test_the_exam_refuses_training_tickers(tmp_path):
    with pytest.raises(ValueError, match="held-out"):
        sb.run_exam(EXAM, truth=TRUTH, out_dir=tmp_path, eval_tickers={"AAA"},
                    arms={"a": _never_concludes}, max_questions=10)


def test_the_exam_is_resumable_per_arm(tmp_path):
    kwargs = dict(truth=TRUTH, out_dir=tmp_path, eval_tickers={"AAA", "BBB", "CCC", "DDD"},
                  arms={"always_not": _always_not_material})
    sb.run_exam(EXAM[:2], max_questions=10, **kwargs)
    report = sb.run_exam(EXAM, max_questions=10, **kwargs)
    assert report["arms"]["always_not"]["questions"] == 4
    lines = (tmp_path / "always_not.jsonl").read_text().splitlines()
    assert len(lines) == 4


def test_the_markdown_report_states_coverage_and_both_accuracies(tmp_path):
    report = sb.run_exam(EXAM, truth=TRUTH, out_dir=tmp_path, eval_tickers={"AAA", "BBB", "CCC", "DDD"},
                         arms={"always_not": _always_not_material}, max_questions=10)
    md = sb.to_markdown(report)
    assert "| always_not | 4 | 4 | 2 | 50.0% | 50.0% | 0.0% | 100.0% |" in md


@pytest.mark.parametrize("spec, expected", [
    ("claude", ("claude", None, None)),
    ("qwen", ("qwen", None, None)),
    ("qwen:me/raphi-brain", ("qwen", "me/raphi-brain", None)),
    ("qwen:me/raphi-brain@https://x.endpoints.huggingface.cloud/v1",
     ("qwen", "me/raphi-brain", "https://x.endpoints.huggingface.cloud/v1")),
])
def test_arm_specs_name_a_brain_model_and_endpoint(spec, expected):
    assert sb.parse_arm(spec) == expected


# ── behaviour measures and a constant local judge ────────────────────────────

REJ = "\n\nYour previous step was rejected: "


def _rec(calls, evidence=1, rejections=()):
    return {"ticker": "X", "as_of": "2019-06-30", "truth": "MATERIAL", "verdict": None,
            "correct": None, "basis": None, "calls": calls, "rejections": list(rejections),
            "evidence_status": {f"ev_{i}": {} for i in range(evidence)}}


def test_behaviour_counts_the_three_failure_patterns():
    calls = [
        {"prompt": "P", "output": "a"},
        {"prompt": "P" + REJ + "cited observation 'E1' does not exist\nTry again.", "output": "b"},
        {"prompt": "P" + REJ + "the quoted span does not refute H2\nTry again.", "output": "c"},
        {"prompt": "P" + REJ + "the quoted span does not refute H2\nTry again.", "output": "d"},
        {"prompt": "P", "output": "e"},
    ]
    b = sb.score([_rec(calls, evidence=2,
                       rejections=["ungrounded_elimination", "unverified_elimination",
                                   "unverified_elimination"])])["behaviour"]
    assert b["nonexistent_evidence_citations"] == 1
    assert b["eliminations_judge_rejected"] == 2
    assert b["same_rejection_repeated"] == 1
    assert b["evidence_per_question"] == 2.0
    assert b["rejected_steps_per_question"] == 3.0
    assert b["steps_per_question"] == 5.0


def test_behaviour_is_empty_safe():
    assert sb.score([])["behaviour"]["evidence_per_question"] == 0.0


@pytest.mark.parametrize("spec, kind", [("claude", "claude"),
                                        ("qwen:m@http://127.0.0.1:8080/v1", "qwen")])
def test_the_judge_can_be_a_free_local_model(spec, kind, monkeypatch):
    monkeypatch.delenv("RAPHI_QWEN_API_KEY", raising=False)
    judge = sb.verifier_factory_for(spec)()
    inner = judge._brain
    assert type(inner).__name__ == {"claude": "ClaudeBrain", "qwen": "QwenBrain"}[kind]


def test_arms_can_be_named_so_base_and_trained_do_not_collide():
    assert sb.arm_name_and_spec("before=qwen:m@http://127.0.0.1:8080/v1") == (
        "before", "qwen:m@http://127.0.0.1:8080/v1")
    assert sb.arm_name_and_spec("claude") == ("claude", "claude")
