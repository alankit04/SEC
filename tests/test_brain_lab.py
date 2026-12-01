"""Brain Lab: one local page showing how the brain reasons, what it is trained on,
what is validated, how it scores, and how to test it yourself.

Runs are stored per source (e.g. local-qwen, claude) so the same question can be
asked of different brains. Every model-written string is HTML-escaped. Sections
with no data say so and give the command that fills them.
"""
import json

import pytest

from backend.finetune import brain_lab as bl

XSS = "<script>alert(1)</script>"


def _run(**over):
    rec = {"ticker": "AAPL", "as_of": "2019-06-30", "truth": "NOT_MATERIAL", "brain": "hf/qwen",
           "status": "UNCERTAIN", "reason": "iteration_cap", "verdict": None, "basis": None,
           "correct": None, "rejections": ["unverified_elimination"],
           "calls": [
               {"prompt": "P1", "output": "Need: decide\nThought: get numbers\nAction: financial_fundamentals"},
               {"prompt": "P1\n\nYour previous step was rejected: the quoted span does not refute H2\nTry again.",
                "output": f'Update:\nH2 [eliminated] obs=ev_1 span="x"\nThought: {XSS}'},
           ],
           "observations": {"ev_1": "Revenue (fiscal year ended 2018-09-29): 265 USD"},
           "evidence_status": {"ev_1": {"kind": "financial_fundamentals", "status": "ok"}}}
    rec.update(over)
    return rec


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


# ── step parsing ─────────────────────────────────────────────────────────────

def test_steps_mark_which_reply_the_loop_rejected_and_why():
    steps = bl.steps_of(_run())
    assert [s["rejected_because"] for s in steps] == [
        "the quoted span does not refute H2", None]
    assert steps[0]["text"].startswith("Need: decide")


def test_steps_fall_back_to_the_transcript_when_calls_were_not_recorded():
    rec = _run(calls=None, trajectory=[{"raw_text": "Need: a"}, {"raw_text": "Answer: b"}])
    assert [s["text"] for s in bl.steps_of(rec)] == ["Need: a", "Answer: b"]


# ── importing earlier batch runs ─────────────────────────────────────────────

def test_batch_run_files_import_as_lab_runs(tmp_path):
    state = {"transcript": [{"raw_text": "Need: x"}], "observations": {"ev_1": "obs"},
             "evidence_status": {}, "rejections": [{"reason": "gate_denied"}],
             "brain_descriptor": "anthropic/claude-opus-4-8"}
    row = {"ticker": "META", "as_of": "2021-12-31", "truth": "MATERIAL", "status": "UNCERTAIN",
           "reason": "iteration_cap", "verdict": None, "basis": None, "correct": None}
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "run_META_2021-12-31.json").write_text(json.dumps({"row": row, "state": state}))
    n = bl.import_runs(tmp_path / "in", lab_dir=tmp_path / "lab", source="claude")
    rec = json.loads((tmp_path / "lab" / "runs_claude.jsonl").read_text())
    assert n == 1 and rec["ticker"] == "META" and rec["brain"] == "anthropic/claude-opus-4-8"
    assert rec["trajectory"] == [{"raw_text": "Need: x"}] and rec["rejections"] == ["gate_denied"]


# ── training log ─────────────────────────────────────────────────────────────

def test_the_training_log_becomes_a_loss_curve():
    log = ("Iter 1: Val loss 2.900, Val took 3.1s\n"
           "Iter 10: Train loss 2.500, Learning Rate 1.000e-05, It/sec 0.2\n"
           "Iter 20: Train loss 2.100, Learning Rate 1.000e-05, It/sec 0.2\n"
           "Iter 20: Val loss 2.300, Val took 3.0s\n")
    assert bl.parse_training_log(log) == {"train": [(10, 2.5), (20, 2.1)], "val": [(1, 2.9), (20, 2.3)]}


# ── the page ─────────────────────────────────────────────────────────────────

def test_the_page_escapes_model_text_and_shows_the_run(tmp_path):
    lab = tmp_path / "lab"
    _write(lab / "runs_local-qwen.jsonl", [_run()])
    html = bl.render(lab_dir=lab, sft_path=tmp_path / "none.jsonl", mlx_dir=tmp_path / "none",
                     adapter_dir=tmp_path / "none", exam_dirs=[])
    assert XSS not in html and "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "AAPL" in html and "NOT_MATERIAL" in html and "local-qwen" in html
    assert "the quoted span does not refute H2" in html
    assert "Revenue (fiscal year ended 2018-09-29): 265 USD" in html


def test_empty_sections_say_so_and_give_the_command(tmp_path):
    html = bl.render(lab_dir=tmp_path / "lab", sft_path=tmp_path / "none.jsonl",
                     mlx_dir=tmp_path / "none", adapter_dir=tmp_path / "none", exam_dirs=[])
    for section in ("How the brain reasons", "Training data", "Validation", "Exam results",
                    "Test it yourself"):
        assert section in html
    assert "python -m backend.finetune.trajectories build-sft" in html
    assert "python -m backend.finetune.local_brain train" in html
    assert "python -m backend.finetune.scoreboard" in html


def test_the_page_summarises_training_data_and_exam_scores(tmp_path):
    sft = _write(tmp_path / "sft.jsonl", [
        {"prompt": [{"role": "user", "content": "P"}], "completion": [{"role": "assistant", "content": "C"}],
         "meta": {"ticker": "AAPL", "as_of": "2019-06-30", "verdict": "NOT_MATERIAL", "basis": "weighed", "step": 0}}])
    exam = tmp_path / "exam"
    exam.mkdir()
    (exam / "report.json").write_text(json.dumps({"questions": 4, "arms": {"local-base": {
        "questions": 4, "concluded": 2, "correct": 1, "coverage": 0.5, "accuracy_all": 0.25,
        "accuracy_concluded": 0.5, "by_basis": {"weighed": {"n": 2, "correct": 1}},
        "confusion": {"MATERIAL": {"MATERIAL": 0, "NOT_MATERIAL": 1, "UNCERTAIN": 1},
                      "NOT_MATERIAL": {"MATERIAL": 0, "NOT_MATERIAL": 1, "UNCERTAIN": 1}},
        "recall": {"MATERIAL": 0.0, "NOT_MATERIAL": 0.5}}}}))
    html = bl.render(lab_dir=tmp_path / "lab", sft_path=sft, mlx_dir=tmp_path / "none",
                     adapter_dir=tmp_path / "none", exam_dirs=[exam])
    assert "1 teaching example" in html
    assert "local-base" in html and "25.0%" in html and "50.0%" in html


def test_the_teaching_command_points_qwen_at_the_free_local_server(tmp_path):
    # Without these settings `--brain qwen` reaches the paid hosted router.
    html = bl.render(lab_dir=tmp_path / "lab", sft_path=tmp_path / "none.jsonl",
                     mlx_dir=tmp_path / "none", adapter_dir=tmp_path / "none", exam_dirs=[])
    assert ("RAPHI_QWEN_ENDPOINT=http://127.0.0.1:8080/v1 "
            "RAPHI_QWEN_MODEL=default_model \\\n"
            "python -m backend.finetune.trajectories generate --brain qwen") in html.replace("&#x27;", "'")


# ── inside the model ─────────────────────────────────────────────────────────

def _fake_model(tmp_path):
    """A tiny 4-bit model directory: config + one safetensors file (header only matters)."""
    import struct
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({
        "model_type": "qwen2", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 100,
        "quantization": {"group_size": 64, "bits": 4}}))
    hdr = {}
    def q(name, out, inp):   # 4-bit: 8 values per uint32 column
        hdr[name + ".weight"] = {"dtype": "U32", "shape": [out, inp // 8], "data_offsets": [0, 0]}
    q("model.embed_tokens", 100, 64)
    q("lm_head", 100, 64)
    for i in range(2):
        for n, o, k in (("self_attn.q_proj", 64, 64), ("self_attn.k_proj", 32, 64),
                        ("self_attn.v_proj", 32, 64), ("self_attn.o_proj", 64, 64),
                        ("mlp.gate_proj", 128, 64), ("mlp.up_proj", 128, 64), ("mlp.down_proj", 64, 128)):
            q(f"model.layers.{i}.{n}", o, k)
    raw = json.dumps(hdr).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    return d


def test_anatomy_counts_real_weights_per_part(tmp_path):
    a = bl.model_anatomy(_fake_model(tmp_path))
    assert a["layers"] == 2 and a["hidden"] == 64 and a["bits"] == 4
    assert a["parts"]["embedding"] == 100 * 64
    assert a["parts"]["attention_per_layer"] == 64 * 64 + 32 * 64 + 32 * 64 + 64 * 64
    assert a["parts"]["mlp_per_layer"] == 3 * 128 * 64
    assert a["total"] == 2 * 100 * 64 + 2 * (a["parts"]["attention_per_layer"] + a["parts"]["mlp_per_layer"])


def test_the_page_draws_the_network_when_a_model_is_given(tmp_path):
    html = bl.render(lab_dir=tmp_path / "lab", sft_path=tmp_path / "none.jsonl", mlx_dir=tmp_path / "none",
                     adapter_dir=tmp_path / "none", exam_dirs=[], model_dir=_fake_model(tmp_path))
    assert "Inside the model" in html and "<svg" in html
    assert "q_proj" in html and "down_proj" in html and "2 layers" in html


# ── before/after: behaviour and weight changes ───────────────────────────────

def _fake_adapter(tmp_path):
    """A LoRA adapter: per layer/matrix, lora_a (in x r) and lora_b (r x out), float32."""
    import struct
    import numpy as np
    d = tmp_path / "adapter"
    d.mkdir()
    tensors, blobs, offset = {}, [], 0
    for layer, scale in ((26, 1.0), (27, 3.0)):
        a = np.full((4, 2), scale, dtype=np.float32)
        b = np.ones((2, 3), dtype=np.float32)
        for name, arr in (("lora_a", a), ("lora_b", b)):
            raw = arr.tobytes()
            tensors[f"model.layers.{layer}.self_attn.q_proj.{name}"] = {
                "dtype": "F32", "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
            blobs.append(raw)
            offset += len(raw)
    header = json.dumps(tensors).encode()
    (d / "adapters.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"".join(blobs))
    (d / "adapter_config.json").write_text(json.dumps({"lora_parameters": {"rank": 2, "scale": 10.0}}))
    return d


def test_weight_changes_are_measured_per_layer_and_matrix(tmp_path):
    import math
    changes = bl.weight_changes(_fake_adapter(tmp_path))
    # delta = scale * A @ B: layer 26 -> every entry 10*2*1 = 20 over 4x3, layer 27 -> 60
    assert changes["by_layer"][26] == pytest.approx(10 * 2 * 1 * math.sqrt(12))
    assert changes["by_layer"][27] == pytest.approx(10 * 2 * 3 * math.sqrt(12))
    assert changes["by_matrix"]["self_attn.q_proj"] == pytest.approx(
        changes["by_layer"][26] + changes["by_layer"][27])
    assert changes["trained_weights"] == 2 * (4 * 2 + 2 * 3)


def test_the_page_compares_arms_on_behaviour_and_shows_weight_changes(tmp_path):
    exam = tmp_path / "exam"
    exam.mkdir()
    arm = lambda n_rej: {"questions": 2, "concluded": 0, "correct": 0, "coverage": 0.0,  # noqa: E731
                         "accuracy_all": 0.0, "accuracy_concluded": None, "by_basis": {},
                         "confusion": {}, "recall": {"MATERIAL": 0.0, "NOT_MATERIAL": 0.0},
                         "behaviour": {"steps_per_question": 8.0, "evidence_per_question": 1.5,
                                       "rejected_steps_per_question": n_rej,
                                       "nonexistent_evidence_citations": 1,
                                       "eliminations_judge_rejected": 3, "same_rejection_repeated": 2}}
    (exam / "report.json").write_text(json.dumps({"questions": 2, "arms": {"before": arm(6.5), "after": arm(1.0)}}))
    html = bl.render(lab_dir=tmp_path / "lab", sft_path=tmp_path / "none.jsonl", mlx_dir=tmp_path / "none",
                     adapter_dir=_fake_adapter(tmp_path), exam_dirs=[exam])
    assert "Rejected steps per question" in html and "6.5" in html and "1.0" in html
    assert "What training changed in the weights" in html and "layer 27" in html


def test_the_training_log_is_read_in_the_current_mlx_table_format():
    # mlx-lm 0.32 prints a coloured table: "<iter> <train loss> ▼ ..." and "<iter> val <loss> <time>"
    esc = "\x1b"
    log = (f"  {esc}[38;5;244m  20{esc}[0m    {esc}[1;32m0.594 ▼{esc}[0m    {esc}[1m    7{esc}[0m    {esc}[38;5;244m  1.7k{esc}[0m\n"
           f"  {esc}[38;5;244m  50{esc}[0m    {esc}[1;35mval{esc}[0m {esc}[1m0.076{esc}[0m    {esc}[38;5;244m150.51s{esc}[0m\n"
           f"  {esc}[38;5;244m  50{esc}[0m    {esc}[1;32m0.116 ▼{esc}[0m    {esc}[1m    7{esc}[0m    {esc}[38;5;244m  4.2k{esc}[0m\n"
           f"  {esc}[38;5;244m  60{esc}[0m    {esc}[1;31m0.130 ▲{esc}[0m    {esc}[1m    9{esc}[0m\n")
    assert bl.parse_training_log(log) == {"train": [(20, 0.594), (50, 0.116), (60, 0.13)], "val": [(50, 0.076)]}


def test_exam_reports_in_subfolders_are_found(tmp_path):
    (tmp_path / "exam1").mkdir()
    (tmp_path / "exam1" / "report.json").write_text("{}")
    (tmp_path / "empty").mkdir()
    assert bl.exam_report_dirs(tmp_path) == [tmp_path / "exam1"]
