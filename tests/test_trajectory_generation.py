"""Phase B step 3: teaching examples from the reasoning loop.

A RecordingBrain keeps every exact (prompt, reply) pair. The generator runs the
loop on past questions with the fixed answer hypotheses, scores each run against
the real outcome, writes one resumable JSONL record per question and never runs
more than its cap. The SFT builder keeps only runs that concluded AND were correct,
drops replies the loop rejected, refuses held-out (eval) tickers, and reports the
MATERIAL / NOT_MATERIAL balance.
"""
import json

import pytest

import raphi.orchestrators.evidence_resolver as er
from backend.finetune import trajectories as tj
from backend.finetune.brain_dataset import BrainInstance, _query
from raphi.brain.recording import RecordingBrain
from raphi.brain.scripted import ScriptedBrain

NUMBERS = "Net margin (fiscal year ended 2018-09-29): 22.4%"
ASK = ("Need: decide materiality\nThought: size first\nAction: financial_fundamentals\n"
       "Action Input: subject={t}; focus=scale; discriminates=H1,H2\n")
SUPPORT_H2 = f'Update:\nH2 [strengthened] obs=ev_1 span="{NUMBERS}"\nAnswer: H2.\nCites: ev_1\n'
BAD_STATUS = 'Update:\nH2 [rejected] obs=ev_1 span="x"\n'


@pytest.fixture(autouse=True)
def _numbers(monkeypatch):
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: {
        "ticker": kw.get("ticker"), "as_of": kw.get("as_of"), "summary": NUMBERS})


def _inst(t, d="2019-06-30"):
    return BrainInstance(ticker=t, as_of_date=d, query=_query(t, d))


def _not_material_brain(ticker):
    return ScriptedBrain(outputs=[ASK.format(t=ticker), SUPPORT_H2])


# ── RecordingBrain ───────────────────────────────────────────────────────────

def test_recording_brain_keeps_exact_prompt_and_reply_pairs():
    inner = ScriptedBrain(outputs=["Answer: a\nCites:\n"], descriptor="scripted/x")
    rec = RecordingBrain(inner)
    out = rec.generate("the prompt", ["Observation:"])
    assert out.text == "Answer: a\nCites:\n"
    assert rec.descriptor == "scripted/x"
    assert rec.calls == [{"prompt": "the prompt", "stops": ["Observation:"],
                          "output": "Answer: a\nCites:\n", "stop_reason": "stop_sequence"}]


# ── generation ───────────────────────────────────────────────────────────────

def test_generate_writes_one_scored_record_per_question(tmp_path):
    out = tmp_path / "traj.jsonl"
    truth = {("AAPL", "2019-06-30"): "NOT_MATERIAL", ("BA", "2019-06-30"): "MATERIAL"}
    summary = tj.generate([_inst("AAPL"), _inst("BA")], truth=truth, out_path=out,
                          brain_factory=_not_material_brain, max_questions=10)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["ticker"], r["verdict"], r["correct"]) for r in rows] == [
        ("AAPL", "NOT_MATERIAL", True), ("BA", "NOT_MATERIAL", False)]
    assert rows[0]["basis"] == "weighed"
    assert rows[0]["calls"][0]["prompt"].startswith("You are RAPHI's financial reasoning brain")
    assert summary == {"ran": 2, "skipped_done": 0, "errors": 0, "concluded": 2, "correct": 1}


def test_generate_is_resumable_and_skips_finished_questions(tmp_path):
    out = tmp_path / "traj.jsonl"
    truth = {("AAPL", "2019-06-30"): "NOT_MATERIAL"}
    tj.generate([_inst("AAPL")], truth=truth, out_path=out,
                brain_factory=_not_material_brain, max_questions=10)
    again = tj.generate([_inst("AAPL")], truth=truth, out_path=out,
                        brain_factory=_not_material_brain, max_questions=10)
    assert again["ran"] == 0 and again["skipped_done"] == 1
    assert len(out.read_text().splitlines()) == 1


def test_generate_never_runs_more_than_its_cap(tmp_path):
    calls = []

    def counting(ticker):
        calls.append(ticker)
        return _not_material_brain(ticker)

    tj.generate([_inst("AAPL"), _inst("BA"), _inst("JPM")], truth={},
                out_path=tmp_path / "t.jsonl", brain_factory=counting, max_questions=2)
    assert calls == ["AAPL", "BA"]


def test_a_failed_question_is_recorded_and_retried_later(tmp_path):
    out = tmp_path / "t.jsonl"

    def broken(ticker):
        raise RuntimeError("brain unavailable")

    first = tj.generate([_inst("AAPL")], truth={}, out_path=out,
                        brain_factory=broken, max_questions=5)
    assert first["errors"] == 1
    second = tj.generate([_inst("AAPL")], truth={}, out_path=out,
                         brain_factory=_not_material_brain, max_questions=5)
    assert second["ran"] == 1


# ── instance selection ───────────────────────────────────────────────────────

def test_select_instances_balances_answers_and_uses_only_given_tickers(tmp_path):
    labels = tmp_path / "labels.jsonl"
    labels.write_text("\n".join(json.dumps(r) for r in [
        {"ticker": "AAA", "labels": {"2019-06-30": {"label": "MATERIAL"},
                                     "2019-12-31": {"label": "NOT_MATERIAL"},
                                     "2020-06-30": {"label": "NOT_MATERIAL"}}},
        {"ticker": "BBB", "labels": {"2019-06-30": {"label": "NOT_MATERIAL"},
                                     "2019-12-31": {"label": "MATERIAL"}}},
        {"ticker": "EVAL", "labels": {"2019-06-30": {"label": "MATERIAL"}}},
    ]) + "\n")
    instances, truth = tj.select_instances(labels, tickers=["AAA", "BBB"], per_class=2, seed=1)
    assert {i.ticker for i in instances} <= {"AAA", "BBB"}
    labels_picked = [truth[(i.ticker, i.as_of_date)] for i in instances]
    assert labels_picked.count("MATERIAL") == 2 and labels_picked.count("NOT_MATERIAL") == 2


# ── SFT builder ──────────────────────────────────────────────────────────────

def _record(ticker, *, correct, status="CONCLUDED", verdict="NOT_MATERIAL", calls=None):
    return {"ticker": ticker, "as_of": "2019-06-30", "truth": verdict if correct else "MATERIAL",
            "status": status, "verdict": verdict, "basis": "weighed", "correct": correct,
            "calls": calls or [{"prompt": "P1", "output": "O1"}, {"prompt": "P2", "output": "O2"}]}


def test_sft_keeps_only_concluded_correct_runs_as_prompt_completion_pairs(tmp_path):
    src = tmp_path / "traj.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in [
        _record("AAPL", correct=True),
        _record("BA", correct=False),
        _record("JPM", correct=None, status="UNCERTAIN", verdict=None),
    ]) + "\n")
    report = tj.build_sft(src, tmp_path / "sft.jsonl", eval_tickers=set())
    rows = [json.loads(line) for line in (tmp_path / "sft.jsonl").read_text().splitlines()]
    assert [r["prompt"][0]["content"] for r in rows] == ["P1", "P2"]
    assert rows[0] == {"prompt": [{"role": "user", "content": "P1"}],
                       "completion": [{"role": "assistant", "content": "O1"}],
                       "meta": {"ticker": "AAPL", "as_of": "2019-06-30", "verdict": "NOT_MATERIAL",
                                "basis": "weighed", "step": 0}}
    assert report["runs_kept"] == 1 and report["examples"] == 2


def test_sft_drops_replies_the_loop_rejected(tmp_path):
    calls = [{"prompt": "P1", "output": "bad"},
             {"prompt": "P1\n\nYour previous step was rejected: x\nTry again.", "output": "good"}]
    src = tmp_path / "traj.jsonl"
    src.write_text(json.dumps(_record("AAPL", correct=True, calls=calls)) + "\n")
    report = tj.build_sft(src, tmp_path / "sft.jsonl", eval_tickers=set())
    rows = [json.loads(line) for line in (tmp_path / "sft.jsonl").read_text().splitlines()]
    assert [r["completion"][0]["content"] for r in rows] == ["good"]
    assert report["rejected_replies_dropped"] == 1


def test_sft_refuses_held_out_tickers(tmp_path):
    src = tmp_path / "traj.jsonl"
    src.write_text(json.dumps(_record("EVAL", correct=True)) + "\n")
    with pytest.raises(ValueError, match="held-out"):
        tj.build_sft(src, tmp_path / "sft.jsonl", eval_tickers={"EVAL"})


def test_sft_reports_the_answer_balance(tmp_path):
    src = tmp_path / "traj.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in [
        _record("AAPL", correct=True), _record("JPM", correct=True),
        _record("BA", correct=True, verdict="MATERIAL"),
    ]) + "\n")
    report = tj.build_sft(src, tmp_path / "sft.jsonl", eval_tickers=set())
    assert report["runs_by_verdict"] == {"MATERIAL": 1, "NOT_MATERIAL": 2}
    assert report["imbalanced"] is False


def test_sft_flags_a_one_sided_dataset(tmp_path):
    src = tmp_path / "traj.jsonl"
    src.write_text("\n".join(json.dumps(_record(t, correct=True)) for t in ["A", "B", "C", "D", "E"]) + "\n")
    report = tj.build_sft(src, tmp_path / "sft.jsonl", eval_tickers=set())
    assert report["imbalanced"] is True


def test_unlabelled_dates_in_the_answer_key_are_skipped(tmp_path):
    # The real labels file stores null for dates that could not be labelled.
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({"ticker": "AAA", "labels": {
        "2019-06-30": None, "2019-12-31": {"label": "MATERIAL"}}}) + "\n")
    assert tj.load_truth(labels) == {("AAA", "2019-12-31"): "MATERIAL"}


# ── full labelled universe ───────────────────────────────────────────────────

def _labels_file(tmp_path, rows, name="labels.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _universe_rows(n):
    rows = [{"ticker": f"T{i:03d}", "labels": {"2019-06-30": {"label": "MATERIAL" if i % 4 == 0 else "NOT_MATERIAL"}}}
            for i in range(n)]
    rows.append({"ticker": "NOLABEL", "labels": {"2019-06-30": None}})
    return rows


def test_the_universe_is_every_ticker_with_a_label_split_by_company(tmp_path):
    train, held = tj.universe_split(_labels_file(tmp_path, _universe_rows(100)), eval_fraction=0.2, seed=7)
    assert len(held) == 20 and len(train) == 80
    assert not set(train) & set(held)
    assert "NOLABEL" not in set(train) | set(held)


def test_the_universe_split_is_reproducible_and_ignores_file_order(tmp_path):
    rows = _universe_rows(50)
    a = tj.universe_split(_labels_file(tmp_path, rows, "a.jsonl"), eval_fraction=0.2, seed=7)
    b = tj.universe_split(_labels_file(tmp_path, list(reversed(rows)), "b.jsonl"), eval_fraction=0.2, seed=7)
    assert a == b


def test_select_instances_can_exclude_specific_questions(tmp_path):
    labels = _labels_file(tmp_path, [
        {"ticker": "AAA", "labels": {"2019-06-30": {"label": "MATERIAL"},
                                     "2019-12-31": {"label": "MATERIAL"}}},
    ])
    instances, truth = tj.select_instances(labels, tickers=["AAA"], per_class=5, seed=1,
                                           exclude={("AAA", "2019-06-30")})
    assert [(i.ticker, i.as_of_date) for i in instances] == [("AAA", "2019-12-31")]
    assert ("AAA", "2019-06-30") not in truth


def test_the_questions_used_to_tune_the_loop_are_never_exam_questions():
    assert {("AAPL", "2019-06-30"), ("BA", "2019-06-30"), ("META", "2021-12-31"),
            ("TSM", "2021-12-31"), ("TSM", "2019-06-30"), ("JPM", "2021-12-31")} <= tj.TUNING_QUESTIONS


def test_each_record_keeps_the_evidence_text_the_brain_read(tmp_path):
    out = tmp_path / "traj.jsonl"
    tj.generate([_inst("AAPL")], truth={("AAPL", "2019-06-30"): "NOT_MATERIAL"}, out_path=out,
                brain_factory=_not_material_brain, max_questions=1)
    rec = json.loads(out.read_text().splitlines()[0])
    assert NUMBERS in rec["observations"]["ev_1"]
