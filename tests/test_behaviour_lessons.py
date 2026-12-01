"""Behaviour lessons: teach the local Qwen how to behave inside the loop.

A rule-based teacher drives the REAL loop, so every lesson prompt (instructions,
evidence, rejection messages) is exactly what the loop produces. The teacher
sometimes makes the three mistakes seen in the untrained Qwen on purpose — citing
evidence that does not exist, eliminating an answer with figures that actually
support it — so the loop rejects them; rejected replies are dropped and the
correct recovery that follows is kept. Its updates always quote the evidence
verbatim and its reasoning always points the same way as its update.
"""
import json

import pytest

import raphi.orchestrators.evidence_resolver as er
from backend.finetune import behaviour_lessons as bh
from backend.finetune.brain_dataset import BrainInstance, _query

HEALTHY = ("Revenue (fiscal year ended 2018-12-31): 1,000 USD [10-K filed 2019-02-20, accession a]\n"
           "Net margin (fiscal year ended 2018-12-31): 22.4%\n"
           "Liabilities to assets (as of 2019-03-31): 0.45")
STRAINED = ("Net margin (fiscal year ended 2018-12-31): -35.0%\n"
            "Liabilities to assets (as of 2019-03-31): 0.97")
FILING = ("Our suppliers are concentrated in one region. A disruption there could materially and "
          "adversely affect our revenue and results of operations. We also face intense competition.")


def _tools(monkeypatch, numbers=HEALTHY):
    def fake(name, **kw):
        if name == "xbrl_fundamentals":
            return {"ticker": kw["ticker"], "as_of": kw["as_of"], "summary": numbers}
        if name == "sec_filings":
            return []
        raise AssertionError(name)
    monkeypatch.setattr(er, "call_tool", fake)
    # filing text comes through the filing resolver; feed it directly
    monkeypatch.setattr(er, "_resolve_filing", lambda request, as_of=None: er.ResolvedEvidence(
        observation_text=f"[filing_disclosure | focus: {request.focus}] 10-K filed 2019-02-20\n{FILING}",
        packets=[{"ticker": request.subject}]))


def _lessons(tmp_path, monkeypatch, *, numbers=HEALTHY, mistakes=(True, True)):
    _tools(monkeypatch, numbers)
    out = tmp_path / "lessons.jsonl"
    report = bh.build_lessons([BrainInstance("AAA", "2019-06-30", _query("AAA", "2019-06-30"))],
                              out_path=out, eval_tickers=set(), mistakes=lambda i: mistakes)
    return report, [json.loads(line) for line in out.read_text().splitlines()]


def test_lessons_never_teach_the_mistakes(tmp_path, monkeypatch):
    _, rows = _lessons(tmp_path, monkeypatch)
    replies = [r["completion"][0]["content"] for r in rows]
    assert replies
    assert not any("obs=E1" in t or "[eliminated]" in t for t in replies)


def test_lessons_include_recovering_after_each_kind_of_rejection(tmp_path, monkeypatch):
    _, rows = _lessons(tmp_path, monkeypatch)
    prompts = [r["prompt"][0]["content"] for r in rows]
    assert any("Your previous step was rejected: cited observation 'E1' does not exist" in p for p in prompts)
    assert any("Your previous step was rejected: the quoted span does not refute H2" in p for p in prompts)


def test_every_quoted_span_is_verbatim_in_the_prompt(tmp_path, monkeypatch):
    import re
    _, rows = _lessons(tmp_path, monkeypatch)
    for r in rows:
        for span in re.findall(r'span="([^"]*)"', r["completion"][0]["content"]):
            assert span in r["prompt"][0]["content"]


def test_reasoning_points_the_same_way_as_the_update(tmp_path, monkeypatch):
    _, rows = _lessons(tmp_path, monkeypatch, numbers=HEALTHY)
    numbers_step = next(r["completion"][0]["content"] for r in rows
                        if "Net margin" in r["completion"][0]["content"])
    assert "H2 [strengthened]" in numbers_step and "supports H2" in numbers_step
    _, rows = _lessons(tmp_path, monkeypatch, numbers=STRAINED)
    numbers_step = next(r["completion"][0]["content"] for r in rows
                        if "Net margin" in r["completion"][0]["content"])
    assert "H1 [strengthened]" in numbers_step and "supports H1" in numbers_step


def test_clean_lessons_without_planted_mistakes_are_also_produced(tmp_path, monkeypatch):
    _, rows = _lessons(tmp_path, monkeypatch, mistakes=(False, False))
    assert rows and not any("Your previous step was rejected" in r["prompt"][0]["content"] for r in rows)


def test_lesson_rows_fit_the_training_format(tmp_path, monkeypatch):
    report, rows = _lessons(tmp_path, monkeypatch)
    assert rows[0]["meta"]["ticker"] == "AAA" and rows[0]["meta"]["basis"] == "lesson"
    assert report["questions"] == 1 and report["examples"] == len(rows)
    assert report["rejected_replies_dropped"] == 2


def test_held_out_exam_companies_are_refused(tmp_path, monkeypatch):
    _tools(monkeypatch)
    with pytest.raises(ValueError, match="held-out"):
        bh.build_lessons([BrainInstance("EXAM", "2019-06-30", _query("EXAM", "2019-06-30"))],
                         out_path=tmp_path / "l.jsonl", eval_tickers={"EXAM"})


@pytest.mark.parametrize("numbers, expected", [(HEALTHY, "H2"), (STRAINED, "H1"), ("Revenue only", None)])
def test_direction_from_the_numbers(numbers, expected):
    direction = bh.read_numbers(numbers)
    assert (direction[0] if direction else None) == expected
