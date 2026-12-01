"""Phase B step 4: the student-brain training script (LoRA SFT on Hugging Face Jobs).

These tests cover everything that does not need torch: the script is a standalone
uv script (it must run on Hugging Face Jobs without the RAPHI repo), it loads only
well-formed prompt/completion examples, refuses held-out tickers, and DROPS examples
longer than max_length instead of truncating them (truncation would cut off the
reply being taught). The training run itself is smoke-tested separately.
"""
import json

import pytest

from backend.finetune import train_brain as tb


def _example(ticker="AAPL", prompt="P", completion="C"):
    return {"prompt": [{"role": "user", "content": prompt}],
            "completion": [{"role": "assistant", "content": completion}],
            "meta": {"ticker": ticker, "as_of": "2019-06-30", "verdict": "NOT_MATERIAL",
                     "basis": "weighed", "step": 0}}


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_the_script_is_a_standalone_uv_script_for_hugging_face_jobs():
    source = open(tb.__file__).read()
    assert source.startswith("# /// script")
    header = source.split("# ///", 2)[1]
    for dep in ("trl", "peft", "transformers", "datasets", "bitsandbytes"):
        assert f'"{dep}' in header
    import re
    assert not re.search(r"^\s*(from|import)\s+(raphi|backend)\b", source, re.MULTILINE)


def test_loads_well_formed_examples(tmp_path):
    rows = tb.load_examples(_write(tmp_path / "sft.jsonl", [_example(), _example("BA")]))
    assert [r["meta"]["ticker"] for r in rows] == ["AAPL", "BA"]


def test_rejects_a_malformed_example(tmp_path):
    bad = {"prompt": "not a message list", "completion": []}
    with pytest.raises(ValueError, match="line 1"):
        tb.load_examples(_write(tmp_path / "sft.jsonl", [bad]))


def test_refuses_held_out_tickers(tmp_path):
    path = _write(tmp_path / "sft.jsonl", [_example("AAPL"), _example("EVAL")])
    with pytest.raises(ValueError, match="held-out"):
        tb.load_examples(path, eval_tickers={"EVAL"})


def test_drops_examples_longer_than_max_length_instead_of_truncating():
    rows = [_example(prompt="short"), _example(prompt="x" * 50)]
    kept, dropped = tb.drop_too_long(rows, max_length=20,
                                     length_of=lambda r: len(r["prompt"][0]["content"]
                                                             + r["completion"][0]["content"]))
    assert [r["prompt"][0]["content"] for r in kept] == ["short"]
    assert dropped == 1


def test_needs_a_minimum_number_of_examples(tmp_path):
    with pytest.raises(ValueError, match="at least"):
        tb.check_enough([_example()], minimum=10)
