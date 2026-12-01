"""Brain Lab — see how the reasoning brain thinks, what it learns from, what is
validated, how it scores, and how to test it yourself. One local, offline HTML page.

    ask          run one past question through the real loop with a brain and print
                 its reasoning; saved under data/finetune/lab/runs_<source>.jsonl
                   python -m backend.finetune.brain_lab ask AAPL 2019-06-30 --brain local   (free)
                   python -m backend.finetune.brain_lab ask AAPL 2019-06-30 --brain claude  (API spend)
    import-runs  bring earlier batch runs (run_<TICKER>_<date>.json) into the lab
    report       build data/finetune/lab/brain_lab.html from whatever data exists

Every model-written string is HTML-escaped. Sections with no data say so and name
the command that fills them.
"""
from __future__ import annotations

import argparse
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = ROOT / "data" / "finetune" / "lab"
SFT_PATH = ROOT / "data" / "finetune" / "brain_sft.jsonl"
MLX_DIR = ROOT / "data" / "finetune" / "mlx_data"
ADAPTER_DIR = ROOT / "data" / "finetune" / "mlx_adapter"
EXAM_DIR = ROOT / "data" / "finetune" / "scoreboard"
HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
LOCAL_MODEL_REPO = "models--mlx-community--Qwen2.5-7B-Instruct-4bit"
REJECTED = "Your previous step was rejected:"


def _e(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ── data helpers (pure, unit-tested) ─────────────────────────────────────────

def steps_of(rec: dict) -> list[dict]:
    """Each brain reply in order, marked with the reason the loop rejected it (taken
    from the next prompt), or None. Falls back to the transcript when exact calls
    were not recorded."""
    calls = rec.get("calls")
    if not calls:
        return [{"text": s.get("raw_text", ""), "rejected_because": None}
                for s in rec.get("trajectory") or []]
    steps = []
    for i, call in enumerate(calls):
        nxt = calls[i + 1]["prompt"] if i + 1 < len(calls) else ""
        reason = None
        if REJECTED in nxt:
            reason = nxt.split(REJECTED, 1)[1].strip().split("\nTry again.")[0].strip()
        steps.append({"text": call.get("output", ""), "rejected_because": reason})
    return steps


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse_training_log(text: str) -> dict:
    """Loss curve from an mlx-lm training log. Reads both the classic lines
    ("Iter 10: Train loss 2.5", "Iter 20: Val loss 2.3") and the coloured table that
    mlx-lm 0.32 prints ("<iter> <loss> ▼ ..." and "<iter> val <loss> <time>")."""
    text = _ANSI.sub("", text)
    train = [(int(i), float(v)) for i, v in re.findall(r"Iter (\d+): Train loss ([\d.]+)", text)]
    val = [(int(i), float(v)) for i, v in re.findall(r"Iter (\d+): Val loss ([\d.]+)", text)]
    for line in text.splitlines():
        m = re.match(r"^\s*(\d+)\s+val\s+([\d.]+)\s", line + " ")
        if m:
            val.append((int(m.group(1)), float(m.group(2))))
            continue
        m = re.match(r"^\s*(\d+)\s+([\d.]+)\s*[▼▲=–-]?\s", line + " ")
        if m:
            train.append((int(m.group(1)), float(m.group(2))))
    return {"train": train, "val": val}


def import_runs(src_dir: Path, *, lab_dir: Path = LAB_DIR, source: str) -> int:
    """Convert batch run files ({"row", "state"}) into lab run records."""
    lab_dir.mkdir(parents=True, exist_ok=True)
    out = lab_dir / f"runs_{source}.jsonl"
    n = 0
    with open(out, "a") as fh:
        for path in sorted(Path(src_dir).glob("run_*.json")):
            data = json.loads(path.read_text())
            row, state = data["row"], data["state"]
            rec = {**{k: row.get(k) for k in ("ticker", "as_of", "truth", "status", "reason",
                                              "verdict", "basis", "correct")},
                   "brain": state.get("brain_descriptor", source),
                   "rejections": [r.get("reason") for r in state.get("rejections") or []],
                   "calls": None,
                   "trajectory": [{"raw_text": s.get("raw_text", "")} for s in state.get("transcript") or []],
                   "observations": state.get("observations") or {},
                   "evidence_status": state.get("evidence_status") or {}}
            fh.write(json.dumps(rec, default=str) + "\n")
            n += 1
    return n


# ── inside the model (reads file headers only; never loads the weights) ──────

def default_model_dir() -> Path | None:
    snaps = sorted((HF_CACHE / LOCAL_MODEL_REPO / "snapshots").glob("*"))
    return snaps[-1] if snaps else None


def _tensor_shapes(model_dir: Path) -> dict[str, tuple[str, list[int]]]:
    import struct
    shapes = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for name, meta in header.items():
            if name != "__metadata__":
                shapes[name] = (meta["dtype"], meta["shape"])
    return shapes


def model_anatomy(model_dir: Path) -> dict:
    """Real weight counts per part, from config.json and safetensors headers. A
    4-bit matrix is stored as uint32 columns holding 32/bits values each."""
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    bits = (cfg.get("quantization") or {}).get("bits")
    shapes = _tensor_shapes(model_dir)

    def weights(name: str) -> int:
        dtype, shape = shapes.get(name + ".weight", ("", [0, 0]))
        rows, cols = shape[0], shape[1] if len(shape) > 1 else 1
        return rows * (cols * 32 // bits if dtype == "U32" and bits else cols)

    attn = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
    mlp = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    n_layers = cfg["num_hidden_layers"]
    per = {n: weights(f"model.layers.0.{n}") for n in attn + mlp}
    parts = {"embedding": weights("model.embed_tokens"), "output_head": weights("lm_head"),
             "attention_per_layer": sum(per[n] for n in attn),
             "mlp_per_layer": sum(per[n] for n in mlp)}
    total = parts["embedding"] + parts["output_head"] + n_layers * (
        parts["attention_per_layer"] + parts["mlp_per_layer"])
    return {"model_type": cfg.get("model_type"), "layers": n_layers, "hidden": cfg["hidden_size"],
            "ffn": cfg["intermediate_size"], "heads": cfg["num_attention_heads"],
            "kv_heads": cfg.get("num_key_value_heads"), "vocab": cfg["vocab_size"], "bits": bits,
            "per_matrix": per, "parts": parts, "total": total}


def _num(n: int) -> str:
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n / div:.2f}{unit}".replace(".00", "")
    return str(n)


def _model_section(model_dir: Path | None) -> str:
    if not model_dir or not (Path(model_dir) / "config.json").exists():
        return _empty("The local model is not downloaded yet:",
                      ".venv-mlx/bin/python -c \"from huggingface_hub import snapshot_download; "
                      "snapshot_download('mlx-community/Qwen2.5-7B-Instruct-4bit')\"")
    a = model_anatomy(Path(model_dir))
    P = a["parts"]
    layer_total = P["attention_per_layer"] + P["mlp_per_layer"]
    boxes = [
        ("Input text", "split into tokens (vocabulary of %s)" % f"{a['vocab']:,}", ""),
        ("Embedding", f"each token becomes {a['hidden']:,} numbers", _num(P["embedding"])),
        (f"{a['layers']} layers, each:", "the same structure repeated, with its own weights",
         f"{_num(layer_total)} per layer"),
        ("  Attention", f"q_proj · k_proj · v_proj · o_proj — {a['heads']} heads look at earlier tokens",
         _num(P["attention_per_layer"])),
        ("  Feed-forward", f"gate_proj · up_proj → {a['ffn']:,} → down_proj", _num(P["mlp_per_layer"])),
        ("Output layer", f"lm_head scores all {a['vocab']:,} possible next tokens", _num(P["output_head"])),
        ("Next token", "the most likely token is written; repeat for the next one", ""),
    ]
    y, h, gap, w = 10, 46, 12, 640
    rects = []
    for i, (title, sub, count) in enumerate(boxes):
        inner = title.startswith("  ")
        x = 70 if inner else 20
        rects.append(
            f'<rect x="{x}" y="{y}" width="{w - x - 20}" height="{h}" rx="6" class="box{" inner" if inner else ""}"/>'
            f'<text x="{x + 12}" y="{y + 19}" class="bt">{_e(title.strip())}</text>'
            f'<text x="{x + 12}" y="{y + 36}" class="bs">{_e(sub)}</text>'
            f'<text x="{w - 32}" y="{y + 28}" class="bc" text-anchor="end">{_e(count)}</text>')
        if i < len(boxes) - 1:
            rects.append(f'<line x1="44" y1="{y + h}" x2="44" y2="{y + h + gap}" class="flow"/>')
        y += h + gap
    svg = (f'<svg viewBox="0 0 {w} {y}" class="net" role="img" aria-label="Qwen network structure">'
           + "".join(rects) + "</svg>")
    rows = "".join(f"<tr><td><code>{_e(n)}</code></td><td>{v:,}</td></tr>" for n, v in a["per_matrix"].items())
    return (f'<p><strong>{_num(a["total"])} weights</strong> in {a["layers"]} layers '
            f'({_e(a["model_type"])}), stored in {a["bits"]}-bit. Text flows top to bottom once per '
            'generated token.</p>' + svg +
            f'<h4>Weights in one layer (all {a["layers"]} layers have the same shape)</h4>'
            f'<table><thead><tr><th>Weight matrix</th><th>Weights</th></tr></thead><tbody>{rows}</tbody></table>'
            '<h4>How training changes the weights</h4><p>Nobody edits individual weights by hand: '
            'with billions of them, each one means nothing on its own. Training shows the model '
            'correct examples and nudges the weights to make those replies more likely. LoRA keeps the '
            'original weights frozen and adds two small trainable matrices beside chosen projections '
            'in the top layers, so only a fraction of a percent of the network is learned — the '
            '"adapter". After training, this page shows how much each layer changed.</p>')


# ── what training changed (reads the trained LoRA adapter) ───────────────────

def _read_safetensors(path: Path) -> dict:
    import struct
    import numpy as np
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    data = raw[8 + n:]
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        a, b = meta["data_offsets"]
        buf = data[a:b]
        if meta["dtype"] == "BF16":
            arr = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            arr = np.frombuffer(buf, dtype={"F32": np.float32, "F16": np.float16}[meta["dtype"]])
        out[name] = arr.astype(np.float32).reshape(meta["shape"])
    return out


def weight_changes(adapter_dir: Path) -> dict:
    """How much training changed each layer: the size (Frobenius norm) of every
    learned LoRA update, scale * lora_a @ lora_b, summed per layer and per matrix.
    The 7.6B original weights are untouched; this is the change added on top."""
    import numpy as np
    tensors = _read_safetensors(Path(adapter_dir) / "adapters.safetensors")
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    scale = 1.0
    if cfg_path.exists():
        scale = float((json.loads(cfg_path.read_text()).get("lora_parameters") or {}).get("scale", 1.0))
    by_layer: dict[int, float] = {}
    by_matrix: dict[str, float] = {}
    trained = 0
    for name, a in tensors.items():
        if not name.endswith(".lora_a"):
            continue
        base = name[: -len(".lora_a")]
        b = tensors.get(base + ".lora_b")
        if b is None:
            continue
        trained += a.size + b.size
        delta = a @ b if a.shape[1] == b.shape[0] else b @ a
        size = float(scale * np.linalg.norm(delta))
        m = re.search(r"layers\.(\d+)\.(.+)$", base)
        if not m:
            continue
        layer, matrix = int(m.group(1)), m.group(2)
        by_layer[layer] = by_layer.get(layer, 0.0) + size
        by_matrix[matrix] = by_matrix.get(matrix, 0.0) + size
    return {"by_layer": dict(sorted(by_layer.items())), "by_matrix": by_matrix, "trained_weights": trained}


def _weights_section(adapter_dir: Path) -> str:
    if not (Path(adapter_dir) / "adapters.safetensors").exists():
        return _empty("Not trained yet. After training, this shows how much each layer's weights changed:",
                      "python -m backend.finetune.local_brain train --iters 200")
    c = weight_changes(Path(adapter_dir))
    if not c["by_layer"]:
        return '<p class="muted">The adapter holds no LoRA weights.</p>'
    top = max(c["by_layer"].values()) or 1.0
    bars = "".join(
        f'<div class="bar-row"><span class="bar-k">layer {k}</span>'
        f'<span class="bar"><span style="width:{v / top * 100:.1f}%"></span></span>'
        f'<span class="bar-v">{v:.3f}</span></div>' for k, v in c["by_layer"].items())
    rows = "".join(f"<tr><td><code>{_e(k)}</code></td><td>{v:.3f}</td></tr>"
                   for k, v in sorted(c["by_matrix"].items(), key=lambda kv: -kv[1]))
    return (f'<p>Training learned <strong>{c["trained_weights"]:,}</strong> adapter weights; the '
            '7.6B original weights were not changed. Each bar is the size of the change added to that '
            'layer (larger = training moved it more). Layers with no bar were not trained.</p>'
            f'<div class="bars">{bars}</div><h4>Change by weight matrix (all trained layers)</h4>'
            f'<table><thead><tr><th>Weight matrix</th><th>Size of change</th></tr></thead><tbody>{rows}'
            '</tbody></table>')


# ── page sections ────────────────────────────────────────────────────────────

def _empty(message: str, command: str) -> str:
    return (f'<div class="empty"><p>{_e(message)}</p>'
            f'<pre class="cmd">{_e(command)}</pre></div>')


def _badge(rec: dict) -> str:
    if rec.get("verdict") is None:
        return '<span class="badge neutral">Uncertain</span>'
    if rec.get("correct"):
        return '<span class="badge good">Correct</span>'
    return '<span class="badge bad">Wrong</span>'


def _run_card(source: str, rec: dict, open_: bool) -> str:
    steps = []
    for i, s in enumerate(steps_of(rec), 1):
        note = (f'<p class="rejected">Rejected by the loop: {_e(s["rejected_because"])}</p>'
                if s["rejected_because"] else "")
        steps.append(f'<li class="step{" is-rejected" if s["rejected_because"] else ""}">'
                     f'<div class="step-n">Step {i}</div><pre>{_e(s["text"].strip())}</pre>{note}</li>')
    status = rec.get("evidence_status") or {}
    evidence = "".join(
        f'<details class="ev"><summary><code>{_e(k)}</code> {_e(v.get("kind"))} '
        f'<span class="muted">· {_e(v.get("status"))}</span></summary>'
        f'<pre>{_e((rec.get("observations") or {}).get(k, ""))}</pre></details>'
        for k, v in status.items()) or '<p class="muted">No evidence was fetched.</p>'
    verdict = rec.get("verdict") or "none"
    basis = f' ({_e(rec["basis"])})' if rec.get("basis") else ""
    return f'''<details class="run"{" open" if open_ else ""}>
  <summary><span class="run-title">{_e(rec.get("ticker"))} · as of {_e(rec.get("as_of"))}</span>
    <span class="muted">{_e(source)} · {_e(rec.get("brain"))}</span>{_badge(rec)}</summary>
  <dl class="facts">
    <div><dt>Real outcome</dt><dd>{_e(rec.get("truth"))}</dd></div>
    <div><dt>Brain's verdict</dt><dd>{_e(verdict)}{basis}</dd></div>
    <div><dt>Outcome</dt><dd>{_e(rec.get("status"))} · {_e(rec.get("reason"))}</dd></div>
    <div><dt>Rejected steps</dt><dd>{len(rec.get("rejections") or [])}</dd></div>
  </dl>
  <h4>What the brain wrote, step by step</h4><ol class="steps">{"".join(steps)}</ol>
  <h4>Evidence it read (all dated on or before {_e(rec.get("as_of"))})</h4>{evidence}
</details>'''


def _runs_section(lab_dir: Path) -> tuple[str, dict]:
    runs = []
    for path in sorted(lab_dir.glob("runs_*.jsonl")):
        source = path.stem[len("runs_"):]
        runs += [(source, r) for r in _jsonl(path) if not r.get("error")]
    stats = {"runs": len(runs), "concluded": sum(1 for _, r in runs if r.get("verdict")),
             "correct": sum(1 for _, r in runs if r.get("correct"))}
    if not runs:
        return _empty("No runs yet. Ask the local brain a past question:",
                      "python -m backend.finetune.brain_lab ask AAPL 2019-06-30 --brain local"), stats
    rows = "".join(f'<tr><td>{_e(s)}</td><td>{_e(r.get("ticker"))}</td><td>{_e(r.get("as_of"))}</td>'
                   f'<td>{_e(r.get("truth"))}</td><td>{_e(r.get("verdict") or "—")}</td>'
                   f'<td>{_badge(r)}</td></tr>' for s, r in runs)
    table = ('<table><thead><tr><th>Brain</th><th>Ticker</th><th>As of</th><th>Real outcome</th>'
             f'<th>Verdict</th><th></th></tr></thead><tbody>{rows}</tbody></table>')
    cards = "".join(_run_card(s, r, i == 0) for i, (s, r) in enumerate(runs))
    return table + cards, stats


def _training_section(sft_path: Path) -> tuple[str, int]:
    rows = _jsonl(sft_path)
    if not rows:
        return _empty("No teaching examples yet. Generate runs, then keep the correct ones:",
                      "RAPHI_QWEN_ENDPOINT=http://127.0.0.1:8080/v1 "
                      "RAPHI_QWEN_MODEL=default_model \\\n"
                      "python -m backend.finetune.trajectories generate --brain qwen --max-questions 20\n"
                      "python -m backend.finetune.trajectories build-sft"), 0
    runs = {(r["meta"]["ticker"], r["meta"]["as_of"]): r["meta"]["verdict"] for r in rows}
    by_verdict: dict[str, int] = {}
    for v in runs.values():
        by_verdict[v] = by_verdict.get(v, 0) + 1
    balance = ", ".join(f"{_e(k)}: {v}" for k, v in sorted(by_verdict.items()))
    samples = "".join(
        f'<details class="ev"><summary>{_e(r["meta"]["ticker"])} {_e(r["meta"]["as_of"])} · step '
        f'{_e(r["meta"]["step"])} · verdict {_e(r["meta"]["verdict"])}</summary>'
        f'<h5>Prompt the brain saw</h5><pre>{_e(r["prompt"][-1]["content"][-3000:])}</pre>'
        f'<h5>Reply it learns to write</h5><pre>{_e(r["completion"][-1]["content"])}</pre></details>'
        for r in rows[:5])
    n = len(rows)
    return (f'<p><strong>{n} teaching example{"s" if n != 1 else ""}</strong> from {len(runs)} runs '
            f'that concluded and matched the real outcome. Runs by verdict: {balance}.</p>'
            '<p class="muted">Only the brain\'s replies are learned; the prompts are context. '
            'Replies the loop rejected are never used.</p>' + samples), n


def _svg_curve(curve: dict) -> str:
    points = curve["train"] + curve["val"]
    if not points:
        return ""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    x0, x1, y0, y1 = min(xs), max(xs) or 1, min(ys), max(ys)
    w, h, pad = 560, 180, 28

    def line(series, cls):
        if not series:
            return ""
        pts = " ".join(f"{pad + (x - x0) / ((x1 - x0) or 1) * (w - 2 * pad):.1f},"
                       f"{h - pad - (y - y0) / ((y1 - y0) or 1) * (h - 2 * pad):.1f}" for x, y in series)
        return f'<polyline class="{cls}" points="{pts}"/>'

    return (f'<svg viewBox="0 0 {w} {h}" class="curve" role="img" aria-label="Training and validation loss">'
            f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{h - pad}" class="axis"/>'
            f'{line(curve["train"], "train")}{line(curve["val"], "val")}'
            f'<text x="{pad}" y="14" class="lbl">loss {y1:.2f}</text>'
            f'<text x="{pad}" y="{h - 8}" class="lbl">{y0:.2f} · iter {x0}–{x1}</text></svg>'
            '<p class="legend"><span class="sw train"></span>training loss '
            '<span class="sw val"></span>validation loss (held-back companies)</p>')


def _validation_section(mlx_dir: Path, adapter_dir: Path) -> str:
    train, valid = _jsonl(mlx_dir / "train.jsonl"), _jsonl(mlx_dir / "valid.jsonl")
    log = adapter_dir / "train_log.txt"
    parts = []
    if train or valid:
        parts.append(f'<p><strong>{len(train)}</strong> examples to train on, <strong>{len(valid)}</strong> '
                     'held back for validation. Validation examples come from different companies, so the '
                     'validation loss shows whether the model generalises rather than memorises.</p>')
    else:
        parts.append(_empty("No training split yet:", "python -m backend.finetune.local_brain prepare"))
    if log.exists():
        curve = parse_training_log(log.read_text())
        last = lambda s: f"{s[-1][1]:.3f} at iter {s[-1][0]}" if s else "—"  # noqa: E731
        parts.append(_svg_curve(curve) + f'<p>Last training loss: {last(curve["train"])} · '
                     f'last validation loss: {last(curve["val"])}</p>')
    else:
        parts.append(_empty("Not trained yet (free, on this Mac):",
                            "python -m backend.finetune.local_brain train --iters 200"))
    return "".join(parts)


def _pct(x) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def exam_report_dirs(root: Path = EXAM_DIR) -> list[Path]:
    """Every exam folder (root or one level down) that holds a report.json."""
    root = Path(root)
    return sorted(p.parent for p in [*root.glob("report.json"), *root.glob("*/report.json")])


def _exam_section(exam_dirs: list[Path]) -> str:
    blocks = []
    for d in exam_dirs:
        report_path = Path(d) / "report.json"
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text())
        rows = "".join(
            f'<tr><td>{_e(name)}</td><td>{a["questions"]}</td><td>{a["concluded"]}</td><td>{a["correct"]}</td>'
            f'<td>{_pct(a["accuracy_all"])}</td><td>{_pct(a["accuracy_concluded"])}</td>'
            f'<td>{_pct(a["recall"]["MATERIAL"])}</td><td>{_pct(a["recall"]["NOT_MATERIAL"])}</td></tr>'
            for name, a in report["arms"].items())
        arms = report["arms"]
        behaviour_rows = ""
        if all("behaviour" in a for a in arms.values()):
            labels = (("steps_per_question", "Steps per question", "{:.1f}"),
                      ("evidence_per_question", "Evidence fetched per question", "{:.1f}"),
                      ("rejected_steps_per_question", "Rejected steps per question", "{:.1f}"),
                      ("nonexistent_evidence_citations", "Citations of evidence that does not exist", "{}"),
                      ("eliminations_judge_rejected", "Eliminations the judge rejected", "{}"),
                      ("same_rejection_repeated", "Same rejection repeated back to back", "{}"))
            head = "".join(f"<th>{_e(n)}</th>" for n in arms)
            body = "".join(f"<tr><td>{_e(label)}</td>" + "".join(
                f"<td>{fmt.format(a['behaviour'][key])}</td>" for a in arms.values()) + "</tr>"
                for key, label, fmt in labels)
            behaviour_rows = (f'<h4>Behaviour in the loop (lower is better except evidence)</h4>'
                              f'<table><thead><tr><th>Measure</th>{head}</tr></thead><tbody>{body}</tbody></table>')
        blocks.append(
            f'<p class="muted">{_e(Path(d).name)}: {report["questions"]} held-out questions, from companies '
            'never used for training.</p><table><thead><tr><th>Brain</th><th>Questions</th><th>Concluded</th>'
            '<th>Correct</th><th>Accuracy (all)</th><th>Accuracy (concluded)</th><th>Recall MATERIAL</th>'
            f'<th>Recall NOT_MATERIAL</th></tr></thead><tbody>{rows}</tbody></table>' + behaviour_rows)
    if not blocks:
        return _empty("No exam yet. Base vs trained local Qwen on held-out companies (free):",
                      "python -m backend.finetune.scoreboard "
                      "--arm qwen:mlx-community/Qwen2.5-7B-Instruct-4bit@http://127.0.0.1:8080/v1 "
                      "--per-class 10 --max-questions 20")
    return "".join(blocks) + ('<p class="muted">Accuracy (all) counts UNCERTAIN as not correct. '
                              'Recall per real answer exposes a brain that always says the same thing.</p>')


def _test_yourself() -> str:
    return '''<ol class="howto">
<li><strong>Start your local brain</strong> (free):<pre class="cmd">python -m backend.finetune.local_brain serve</pre></li>
<li><strong>Ask it a past question and watch it reason</strong> — the run appears on this page:
<pre class="cmd">python -m backend.finetune.brain_lab ask TSM 2019-06-30 --brain local
python -m backend.finetune.brain_lab report</pre></li>
<li><strong>Use it in the RAPHI app</strong>: restart the server with the local brain, open the Ask page and ask
about a company. The answer shows the hypotheses it tested and the evidence it used.
<pre class="cmd">RAPHI_BRAIN=qwen RAPHI_QWEN_ENDPOINT=http://127.0.0.1:8080/v1 \\
RAPHI_QWEN_MODEL=default_model \\
.venv/bin/uvicorn backend.raphi_server:app --host 127.0.0.1 --port 9999</pre></li>
<li><strong>After training</strong>, serve the trained version on another port and compare:
<pre class="cmd">python -m backend.finetune.local_brain serve --port 8081 --adapter data/finetune/mlx_adapter</pre></li>
</ol>'''


CSS = """
:root{--bg:#fbfbfa;--card:#fff;--text:#1c1c1a;--muted:#6b6b66;--line:#e5e4e0;--accent:#2b4acb;
--good:#1f7a4d;--bad:#b42318;--warn:#8a5a00;--code:#f4f3f0}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1c1c1a;--text:#ecebe7;--muted:#a3a29c;
--line:#2f2e2b;--accent:#8ea2ff;--good:#5cc28d;--bad:#ff8a80;--warn:#e0b45a;--code:#24231f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.55 "IBM Plex Sans",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1040px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:44px 0 12px;padding-top:20px;border-top:1px solid var(--line)}
h4{font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin:18px 0 8px}
h5{font-size:12px;color:var(--muted);margin:10px 0 4px}
.muted{color:var(--muted)}.lead{color:var(--muted);max-width:760px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:24px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.tile .v{font-size:22px;font-weight:600}.tile .k{font-size:12px;color:var(--muted)}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);margin:8px 0 16px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);font-size:14px}
th{font-size:12px;color:var(--muted);font-weight:600}
pre{background:var(--code);border-radius:6px;padding:10px 12px;margin:6px 0;white-space:pre-wrap;
word-break:break-word;font:12.5px/1.5 "IBM Plex Mono",ui-monospace,Menlo,monospace}
.cmd{border-left:3px solid var(--accent)}
details.run{background:var(--card);border:1px solid var(--line);border-radius:8px;margin:10px 0;padding:0 16px}
details.run>summary{cursor:pointer;padding:14px 0;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.run-title{font-weight:600}
.badge{font-size:12px;font-weight:600;padding:2px 8px;border-radius:999px;border:1px solid currentColor;margin-left:auto}
.badge.good{color:var(--good)}.badge.bad{color:var(--bad)}.badge.neutral{color:var(--muted)}
dl.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px;margin:0 0 6px}
dl.facts dt{font-size:12px;color:var(--muted)}dl.facts dd{margin:0;font-weight:500}
ol.steps{list-style:none;padding:0;margin:0}
.step{border-left:2px solid var(--line);padding:2px 0 8px 12px;margin-bottom:6px}
.step.is-rejected{border-left-color:var(--bad)}
.step-n{font-size:12px;color:var(--muted)}.rejected{color:var(--bad);font-size:13px;margin:2px 0 0}
details.ev{border:1px solid var(--line);border-radius:6px;padding:6px 10px;margin:6px 0;background:var(--card)}
details.ev summary{cursor:pointer;font-size:14px}
.empty{border:1px dashed var(--line);border-radius:8px;padding:12px 14px;background:var(--card)}
.empty p{margin:0 0 6px}
svg.net{width:100%;max-width:640px;height:auto}svg .box{fill:var(--card);stroke:var(--line)}
svg .box.inner{stroke:var(--accent)}svg .bt{fill:var(--text);font-size:13px;font-weight:600}
svg .bs{fill:var(--muted);font-size:11.5px}svg .bc{fill:var(--accent);font-size:13px;font-weight:600}
svg .flow{stroke:var(--muted);stroke-width:1.5}
svg.curve{width:100%;max-width:560px;height:auto;background:var(--card);border:1px solid var(--line);border-radius:8px}
svg .axis{stroke:var(--line)}svg .train{fill:none;stroke:var(--accent);stroke-width:2}
svg .val{fill:none;stroke:var(--warn);stroke-width:2;stroke-dasharray:5 4}svg .lbl{fill:var(--muted);font-size:11px}
.legend{font-size:13px;color:var(--muted)}.sw{display:inline-block;width:14px;height:3px;margin:0 4px 3px 10px;vertical-align:middle}
.sw.train{background:var(--accent)}.sw.val{background:var(--warn)}
.bars{max-width:640px}.bar-row{display:grid;grid-template-columns:70px 1fr 70px;gap:10px;align-items:center;font-size:13px;margin:3px 0}
.bar{background:var(--code);border-radius:3px;height:10px;overflow:hidden}.bar>span{display:block;height:100%;background:var(--accent)}
.bar-k,.bar-v{color:var(--muted)}.bar-v{text-align:right;font-family:"IBM Plex Mono",ui-monospace,monospace}
ol.howto li{margin-bottom:12px}code{font:12.5px "IBM Plex Mono",ui-monospace,monospace}
"""


def render(*, lab_dir: Path = LAB_DIR, sft_path: Path = SFT_PATH, mlx_dir: Path = MLX_DIR,
           adapter_dir: Path = ADAPTER_DIR, exam_dirs: list[Path] | None = None,
           model_dir: Path | None = None) -> str:
    exam_dirs = exam_report_dirs() if exam_dirs is None else exam_dirs
    runs_html, stats = _runs_section(Path(lab_dir))
    training_html, n_examples = _training_section(Path(sft_path))
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tiles = "".join(f'<div class="tile"><div class="v">{v}</div><div class="k">{_e(k)}</div></div>' for k, v in (
        ("Runs on this page", stats["runs"]), ("Concluded", stats["concluded"]),
        ("Correct vs real outcome", stats["correct"]), ("Teaching examples", n_examples)))
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>RAPHI Brain Lab</title>
<style>{CSS}</style></head><body><main>
<h1>RAPHI Brain Lab</h1>
<p class="lead">Your own model doing the reasoning inside RAPHI's agentic loop. Each question is asked as of a
past date, answered only from evidence dated on or before it, and scored against what really happened in the
following 12 months. Generated {generated}.</p>
<div class="tiles">{tiles}</div>
<h2>How the brain reasons</h2>
<p class="lead">Each step below is text the brain generated: what it thinks, which evidence it asks for, and how
it updates the two possible answers. The loop fetches the evidence, checks every quote, and rejects steps that
are not supported — those are marked in red with the reason.</p>
{runs_html}
<h2>Inside the model</h2>{_model_section(model_dir)}
<h2>Training data</h2>{training_html}
<h2>Validation</h2>{_validation_section(Path(mlx_dir), Path(adapter_dir))}
<h2>What training changed in the weights</h2>{_weights_section(Path(adapter_dir))}
<h2>Exam results</h2>{_exam_section([Path(d) for d in exam_dirs])}
<h2>Test it yourself</h2>{_test_yourself()}
</main></body></html>'''


# ── CLI ──────────────────────────────────────────────────────────────────────

def _ask(ticker: str, as_of: str, brain: str, port: int) -> None:
    from backend.finetune import trajectories as tj
    from backend.finetune.brain_dataset import BrainInstance, _query
    from raphi.orchestrators.grounding import SemanticVerifier
    if brain == "local":
        from backend.finetune.local_brain import SERVED_MODEL
        from raphi.brain.qwen import QwenBrain
        make = lambda _t="": QwenBrain(endpoint=f"http://127.0.0.1:{port}/v1",  # noqa: E731
                                       model=SERVED_MODEL, timeout_s=300)
        source = "local-qwen" if port == 8080 else f"local-qwen-{port}"
    else:
        from raphi.brain.factory import get_brain
        make = lambda _t="": get_brain(brain)  # noqa: E731
        source = brain
    ticker = ticker.upper()
    truth = tj.load_truth().get((ticker, as_of))
    out = LAB_DIR / f"runs_{source}.jsonl"
    tj.generate([BrainInstance(ticker, as_of, _query(ticker, as_of))], truth={(ticker, as_of): truth},
                out_path=out, brain_factory=make, verifier_factory=lambda: SemanticVerifier(make()),
                max_questions=1)
    rec = [r for r in _jsonl(out) if r["ticker"] == ticker and r["as_of"] == as_of][-1]
    if rec.get("error"):
        raise SystemExit(f"run failed: {rec['error']}")
    for i, s in enumerate(steps_of(rec), 1):
        print(f"\n--- step {i}{'  [REJECTED: ' + s['rejected_because'] + ']' if s['rejected_because'] else ''}")
        print(s["text"].strip())
    print(f"\nreal outcome: {truth} | verdict: {rec['verdict']} ({rec['basis']}) | "
          f"{rec['status']} {rec['reason']} | correct: {rec['correct']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("ticker")
    a.add_argument("as_of")
    a.add_argument("--brain", default="local", help="local (free, MLX server) | claude | qwen")
    a.add_argument("--port", type=int, default=8080)
    i = sub.add_parser("import-runs")
    i.add_argument("src_dir")
    i.add_argument("--source", required=True)
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "ask":
        _ask(args.ticker, args.as_of, args.brain, args.port)
    elif args.cmd == "import-runs":
        print(f"imported {import_runs(Path(args.src_dir), source=args.source)} runs")
    else:
        LAB_DIR.mkdir(parents=True, exist_ok=True)
        out = LAB_DIR / "brain_lab.html"
        out.write_text(render(model_dir=default_model_dir()))
        print(out)


if __name__ == "__main__":
    main()
