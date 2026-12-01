"""Free local path for Phase B: Qwen on this Mac via Apple MLX — no API, no GPU rental.

    serve     run the local Qwen as an OpenAI-compatible server on 127.0.0.1
              (optionally with a trained LoRA adapter). The reasoning loop reaches
              it through the existing QwenBrain — same loop, same prompts, same
              checks as Claude.
    prepare   convert step 3 teaching examples (brain_sft.jsonl) into MLX chat
              data: train.jsonl / valid.jsonl, validation split BY COMPANY,
              held-out exam companies refused
    train     LoRA-train the local 4-bit model on that data, learning only the
              teacher's replies (--mask-prompt)

The MLX runtime lives in .venv-mlx (separate from the project venv):
    .venv-mlx/bin/python -m pip install mlx-lm
    python -m backend.finetune.local_brain serve              # base model on :8080
    python -m backend.finetune.local_brain prepare
    python -m backend.finetune.local_brain train --iters 200
    python -m backend.finetune.local_brain serve --port 8081 --adapter data/finetune/mlx_adapter
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MLX_BIN = ROOT / ".venv-mlx" / "bin"
LOCAL_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# What requests to the local server must ask for. mlx_lm.server applies --adapter-path
# ONLY to "default_model"; naming the model explicitly silently serves the untrained base.
SERVED_MODEL = "default_model"
SFT_PATH = ROOT / "data" / "finetune" / "brain_sft.jsonl"
MLX_DATA_DIR = ROOT / "data" / "finetune" / "mlx_data"
ADAPTER_DIR = ROOT / "data" / "finetune" / "mlx_adapter"


def brain_env(*, port: int = 8080, model: str = SERVED_MODEL) -> dict[str, str]:
    """Settings that point RAPHI's QwenBrain at the local server."""
    return {"RAPHI_BRAIN": "qwen", "RAPHI_QWEN_ENDPOINT": f"http://127.0.0.1:{port}/v1",
            "RAPHI_QWEN_MODEL": model}


def serve_command(*, port: int = 8080, model: str = LOCAL_MODEL,
                  adapter: str | None = None) -> list[str]:
    cmd = [str(MLX_BIN / "mlx_lm.server"), "--model", model, "--host", "127.0.0.1", "--port", str(port)]
    if adapter:
        cmd += ["--adapter-path", str(adapter)]
    return cmd


def train_command(*, data_dir, adapter, iters: int, model: str = LOCAL_MODEL,
                  batch_size: int = 1, max_seq_length: int = 4096, num_layers: int = 16,
                  learning_rate: float = 1e-5) -> list[str]:
    return [str(MLX_BIN / "mlx_lm.lora"), "--model", model, "--train",
            "--data", str(data_dir), "--adapter-path", str(adapter),
            "--fine-tune-type", "lora", "--mask-prompt", "--grad-checkpoint",
            "--iters", str(iters), "--batch-size", str(batch_size),
            "--num-layers", str(num_layers), "--learning-rate", str(learning_rate),
            "--max-seq-length", str(max_seq_length),
            "--steps-per-report", "10", "--steps-per-eval", "50", "--save-every", "50"]


def run_and_log(cmd: list[str], log_path: Path) -> int:
    """Run a command, echoing its output live and saving it (the Brain Lab reads
    the training loss curve from this log)."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log, subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()   # the Brain Lab and watchers read the log while training runs
        return proc.wait()


def prepare_mlx_data(sft_path: Path, out_dir: Path, *, val_fraction: float = 0.15,
                     seed: int = 42, eval_tickers: set[str] | None = None) -> dict:
    eval_tickers = eval_tickers or set()
    rows = [json.loads(line) for line in Path(sft_path).read_text().splitlines() if line.strip()]
    for r in rows:
        t = (r.get("meta") or {}).get("ticker")
        if t in eval_tickers:
            raise ValueError(f"teaching example for held-out exam company {t!r}: never train on it")
    companies = sorted({(r.get("meta") or {}).get("ticker", "") for r in rows})
    rng = random.Random(seed)
    rng.shuffle(companies)
    n_val = max(1, round(len(companies) * val_fraction)) if len(companies) > 1 else 0
    if n_val == 0:
        raise ValueError("need examples from at least 2 companies so validation is a separate company")
    val_companies = set(companies[:n_val])

    def record(r):
        return {"messages": [*r["prompt"], *r["completion"]]}

    train = [record(r) for r in rows if r["meta"]["ticker"] not in val_companies]
    valid = [record(r) for r in rows if r["meta"]["ticker"] in val_companies]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in (("train", train), ("valid", valid)):
        (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    return {"train_examples": len(train), "valid_examples": len(valid),
            "train_companies": len(companies) - n_val, "valid_companies": n_val}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--adapter", default="")
    p = sub.add_parser("prepare")
    p.add_argument("--src", default=str(SFT_PATH))
    p.add_argument("--out", default=str(MLX_DATA_DIR))
    t = sub.add_parser("train")
    t.add_argument("--data", default=str(MLX_DATA_DIR))
    t.add_argument("--adapter", default=str(ADAPTER_DIR))
    t.add_argument("--iters", type=int, required=True)
    args = ap.parse_args()

    if args.cmd == "serve":
        cmd = serve_command(port=args.port, adapter=args.adapter or None)
        print("Running:", " ".join(cmd))
        print("Point RAPHI at it with:", " ".join(f"{k}={v}" for k, v in brain_env(port=args.port).items()))
        os.execv(cmd[0], cmd)
    elif args.cmd == "prepare":
        from backend.finetune.trajectories import universe_split
        _, eval_t = universe_split()
        print(json.dumps(prepare_mlx_data(Path(args.src), Path(args.out), eval_tickers=set(eval_t)), indent=2))
    else:
        cmd = train_command(data_dir=args.data, adapter=args.adapter, iters=args.iters)
        print("Running:", " ".join(cmd))
        raise SystemExit(run_and_log(cmd, Path(args.adapter) / "train_log.txt"))


if __name__ == "__main__":
    main()
