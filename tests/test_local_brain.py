"""Free local path: Qwen on Apple Silicon via MLX.

The teaching examples from step 3 are converted to MLX's chat format
(train.jsonl / valid.jsonl, validation split BY COMPANY so a company's steps never
straddle both sides); held-out exam tickers are refused. Commands for serving and
LoRA training are built explicitly so nothing runs by surprise, and the local server
is reached through the existing QwenBrain (plain http only to localhost).
"""
import json

import pytest

from backend.finetune import local_brain as lb


def _ex(ticker, prompt="P", completion="C", step=0):
    return {"prompt": [{"role": "user", "content": prompt}],
            "completion": [{"role": "assistant", "content": completion}],
            "meta": {"ticker": ticker, "as_of": "2019-06-30", "verdict": "NOT_MATERIAL",
                     "basis": "weighed", "step": step}}


def _sft(tmp_path, rows):
    path = tmp_path / "sft.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_examples_become_mlx_chat_records_split_by_company(tmp_path):
    rows = [_ex(t, prompt=f"P-{t}-{s}", step=s) for t in "ABCDEFGHIJ" for s in range(2)]
    report = lb.prepare_mlx_data(_sft(tmp_path, rows), tmp_path / "mlx", val_fraction=0.2, seed=3)
    train = [json.loads(l) for l in (tmp_path / "mlx" / "train.jsonl").read_text().splitlines()]
    valid = [json.loads(l) for l in (tmp_path / "mlx" / "valid.jsonl").read_text().splitlines()]
    assert train[0] == {"messages": [{"role": "user", "content": train[0]["messages"][0]["content"]},
                                     {"role": "assistant", "content": "C"}]}
    companies = lambda recs: {r["messages"][0]["content"].split("-")[1] for r in recs}  # noqa: E731
    assert not companies(train) & companies(valid)
    assert report == {"train_examples": 16, "valid_examples": 4,
                      "train_companies": 8, "valid_companies": 2}


def test_held_out_exam_companies_are_refused(tmp_path):
    with pytest.raises(ValueError, match="held-out"):
        lb.prepare_mlx_data(_sft(tmp_path, [_ex("EXAM")]), tmp_path / "mlx",
                            eval_tickers={"EXAM"})


def test_mlx_needs_a_validation_set(tmp_path):
    with pytest.raises(ValueError, match="validation"):
        lb.prepare_mlx_data(_sft(tmp_path, [_ex("A")]), tmp_path / "mlx", val_fraction=0.2)


def test_the_serve_command_runs_the_local_model_on_localhost():
    cmd = lb.serve_command(port=8080)
    assert cmd[1:] == ["--model", lb.LOCAL_MODEL, "--host", "127.0.0.1", "--port", "8080"]
    assert cmd[0].endswith("mlx_lm.server")


def test_the_serve_command_can_load_a_trained_adapter():
    cmd = lb.serve_command(port=8081, adapter="data/finetune/mlx_adapter")
    assert cmd[-2:] == ["--adapter-path", "data/finetune/mlx_adapter"]


def test_the_train_command_learns_only_the_replies():
    cmd = lb.train_command(data_dir="d", adapter="a", iters=200)
    assert "--mask-prompt" in cmd and "--train" in cmd
    assert cmd[cmd.index("--fine-tune-type") + 1] == "lora"
    assert cmd[cmd.index("--iters") + 1] == "200"


def test_the_local_endpoint_settings_point_qwen_brain_at_localhost():
    env = lb.brain_env(port=8080)
    assert env == {"RAPHI_BRAIN": "qwen", "RAPHI_QWEN_ENDPOINT": "http://127.0.0.1:8080/v1",
                   "RAPHI_QWEN_MODEL": lb.SERVED_MODEL}


def test_qwen_brain_accepts_the_local_endpoint_without_an_api_key(monkeypatch):
    monkeypatch.delenv("RAPHI_QWEN_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    from raphi.brain.qwen import QwenBrain
    brain = QwenBrain(endpoint="http://127.0.0.1:8080/v1", model=lb.LOCAL_MODEL)
    assert brain.descriptor == f"hf/{lb.LOCAL_MODEL}"


def test_training_output_is_shown_and_saved_for_the_lab(tmp_path, capsys):
    import sys
    log = tmp_path / "adapter" / "train_log.txt"
    code = lb.run_and_log([sys.executable, "-c", "print('Iter 10: Train loss 2.500')"], log)
    assert code == 0
    assert "Iter 10: Train loss 2.500" in log.read_text()
    assert "Iter 10: Train loss 2.500" in capsys.readouterr().out


def test_the_training_log_is_written_line_by_line(tmp_path):
    import sys
    log = tmp_path / "train_log.txt"
    code = ("import sys, time, pathlib\n"
            f"print('first', flush=True)\n"
            f"time.sleep(0.5)\n"
            f"assert 'first' in pathlib.Path({str(log)!r}).read_text(), 'not flushed'\n"
            "print('second')\n")
    assert lb.run_and_log([sys.executable, "-c", code], log) == 0


# ── the trained adapter must not be bypassed ────────────────────────────────
# mlx_lm.server applies --adapter-path ONLY when a request asks for "default_model";
# a request naming the model explicitly silently gets the untrained base model.

def test_requests_to_the_local_server_ask_for_the_served_model():
    from backend.finetune import local_brain as lb
    assert lb.SERVED_MODEL == "default_model"
    assert lb.brain_env(port=8081)["RAPHI_QWEN_MODEL"] == "default_model"


def test_brain_lab_never_names_the_model_in_requests():
    from pathlib import Path
    src = Path("backend/finetune/brain_lab.py").read_text()
    assert "RAPHI_QWEN_MODEL=mlx-community" not in src
    assert "model=LOCAL_MODEL" not in src
