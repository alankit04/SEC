# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "transformers>=5.0",
#     "trl>=1.0",
#     "peft>=0.15",
#     "datasets>=3.0",
#     "accelerate",
#     "bitsandbytes; sys_platform == 'linux'",
#     "huggingface_hub",
# ]
# ///
"""Phase B step 4 — train the student brain: LoRA SFT of a Qwen instruct model on
the teaching examples from step 3 (backend/finetune/trajectories.py build-sft).

Standalone on purpose: Hugging Face Jobs runs this file on its own, without the
RAPHI repo, so it imports nothing from raphi/ or backend/.

  * Data: prompt/completion conversational JSONL (local path, or a file in a Hub
    dataset repo). Loss is on the completion only — the student learns the
    teacher's replies, never the prompts.
  * Held-out tickers (--eval-tickers) are refused: they belong to the step 5 exam.
  * Examples longer than --max-length are DROPPED, not truncated: truncation cuts
    from the end, which would remove the very reply being taught.
  * On CUDA the base model loads in 4-bit (QLoRA); elsewhere in float32 (smoke tests).
  * --push-to writes the adapter to a PRIVATE Hub model repo.

Local smoke test (free, CPU, tiny model):
    python backend/finetune/train_brain.py --data sft.jsonl --out /tmp/brain \
        --base-model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 --max-steps 2 --cpu
Hugging Face Jobs (spends money on the account that launches it):
    hf jobs uv run --flavor a10g-large --secrets HF_TOKEN backend/finetune/train_brain.py \
        --data hf://datasets/<user>/<repo>/brain_sft.jsonl --push-to <user>/raphi-brain-lora
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Callable

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


# ── data (pure: no torch, unit-tested) ───────────────────────────────────────

def _is_messages(value, role: str) -> bool:
    return (isinstance(value, list) and bool(value)
            and all(isinstance(m, dict) and m.get("role") and isinstance(m.get("content"), str)
                    for m in value)
            and value[-1]["role"] == role)


def load_examples(path, *, eval_tickers: set[str] | None = None) -> list[dict]:
    """Prompt/completion examples, validated line by line; held-out tickers refused."""
    eval_tickers = eval_tickers or set()
    rows = []
    with open(path) as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not (_is_messages(row.get("prompt"), "user")
                    and _is_messages(row.get("completion"), "assistant")):
                raise ValueError(f"{path} line {n}: expected prompt (ending in a user message) "
                                 "and completion (an assistant message) as message lists")
            ticker = (row.get("meta") or {}).get("ticker")
            if ticker in eval_tickers:
                raise ValueError(f"{path} line {n}: example for held-out ticker {ticker!r}; "
                                 "eval tickers must never be trained on")
            rows.append(row)
    return rows


def drop_too_long(rows: list[dict], *, max_length: int,
                  length_of: Callable[[dict], int]) -> tuple[list[dict], int]:
    kept = [r for r in rows if length_of(r) <= max_length]
    return kept, len(rows) - len(kept)


def check_enough(rows: list[dict], *, minimum: int) -> None:
    if len(rows) < minimum:
        raise ValueError(f"only {len(rows)} usable examples; need at least {minimum} to train")


def split_by_ticker(rows: list[dict], *, fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Validation examples come from whole tickers, so no run is split across sides."""
    tickers = sorted({(r.get("meta") or {}).get("ticker", "") for r in rows})
    rng = random.Random(seed)
    rng.shuffle(tickers)
    n_val = int(len(tickers) * fraction)
    val_t = set(tickers[:n_val])
    return ([r for r in rows if (r.get("meta") or {}).get("ticker", "") not in val_t],
            [r for r in rows if (r.get("meta") or {}).get("ticker", "") in val_t])


def _resolve_data(data: str) -> str:
    if data.startswith("hf://datasets/"):
        from huggingface_hub import hf_hub_download
        repo_and_file = data[len("hf://datasets/"):]
        owner, name, filename = repo_and_file.split("/", 2)
        return hf_hub_download(repo_id=f"{owner}/{name}", filename=filename, repo_type="dataset")
    return data


# ── training ─────────────────────────────────────────────────────────────────

def train(args) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    eval_tickers = {t.strip().upper() for t in (args.eval_tickers or "").split(",") if t.strip()}
    rows = load_examples(_resolve_data(args.data), eval_tickers=eval_tickers)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    def length_of(row: dict) -> int:
        text = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=False)
        return len(tokenizer(text)["input_ids"])

    rows, too_long = drop_too_long(rows, max_length=args.max_length, length_of=length_of)
    check_enough(rows, minimum=args.min_examples)
    train_rows, val_rows = split_by_ticker(rows, fraction=args.val_fraction, seed=args.seed)

    def to_dataset(items):
        return Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]}
                                  for r in items])

    cuda = torch.cuda.is_available() and not args.cpu
    quant = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=torch.bfloat16,
                                bnb_4bit_use_double_quant=True) if cuda else None)
    config = SFTConfig(
        output_dir=args.out,
        completion_only_loss=True,           # learn the teacher's replies, not the prompts
        max_length=args.max_length,          # too-long examples were dropped above
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps else -1,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        logging_steps=1,
        eval_strategy="epoch" if val_rows else "no",
        save_strategy="epoch",
        save_total_limit=1,
        bf16=cuda,
        gradient_checkpointing=cuda,
        use_cpu=not cuda,
        report_to="none",
        seed=args.seed,
        model_init_kwargs={"dtype": torch.bfloat16 if cuda else torch.float32},
        push_to_hub=bool(args.push_to),
        hub_model_id=args.push_to or None,
        hub_private_repo=True if args.push_to else None,
    )
    trainer = SFTTrainer(
        model=args.base_model,
        args=config,
        train_dataset=to_dataset(train_rows),
        eval_dataset=to_dataset(val_rows) if val_rows else None,
        processing_class=tokenizer,
        quantization_config=quant,
        peft_config=LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                               target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    result = trainer.train()
    trainer.save_model(args.out)

    report = {
        "base_model": args.base_model, "examples_used": len(rows),
        "train_examples": len(train_rows), "val_examples": len(val_rows),
        "dropped_too_long": too_long, "max_length": args.max_length,
        "train_loss": float(result.training_loss), "steps": int(result.global_step),
        "quantized_4bit": bool(quant), "pushed_to": args.push_to or None,
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "raphi_brain_training.json").write_text(json.dumps(report, indent=2))
    if args.push_to:
        trainer.push_to_hub()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="LoRA SFT of the RAPHI student brain")
    ap.add_argument("--data", required=True, help="local JSONL or hf://datasets/<user>/<repo>/<file>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--eval-tickers", default="", help="comma-separated held-out tickers to refuse")
    ap.add_argument("--push-to", default="", help="private Hub model repo for the adapter")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--min-examples", type=int, default=10)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true", help="force CPU (local smoke tests)")
    print(json.dumps(train(ap.parse_args()), indent=2))


if __name__ == "__main__":
    main()
