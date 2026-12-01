"""Phase B step 3 — teaching examples (trajectories) for the student brain.

    generate   run the reasoning loop on past questions with a recording brain,
               score each run against the real outcome, append one JSONL record
               per question (resumable, hard question cap)
    build-sft  keep only runs that CONCLUDED and were CORRECT, drop replies the
               loop rejected, refuse held-out tickers, write prompt/completion
               pairs for supervised fine-tuning, report the answer balance

Questions come from the TRAIN side of the company split only: every company in the
answer key with a label (8,282), 80% train / 20% held out (`universe_split`). The
held-out side is reserved for the step 5 scoreboard.

Usage (free dry run with the scripted brain is what the tests do; a real brain
spends API money, so --max-questions is required and has no default):
    python -m backend.finetune.trajectories generate --brain claude --max-questions 25
    python -m backend.finetune.trajectories build-sft
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from backend.finetune.brain_dataset import BrainInstance, _query, answer_hypotheses

ROOT = Path(__file__).resolve().parents[2]
LABELS_PATH = ROOT / "data" / "finetune" / "ground_truth_labels.jsonl"
TRAJECTORIES_PATH = ROOT / "data" / "finetune" / "brain_trajectories.jsonl"
SFT_PATH = ROOT / "data" / "finetune" / "brain_sft.jsonl"

REJECTED_MARKER = "Your previous step was rejected:"
EVAL_FRACTION = 0.2        # share of labelled companies held out for the step 5 exam
SPLIT_SEED = 42

# Questions watched while the loop's rules were tuned on 2026-11-29. They may be
# used for training if their company is on the train side, but never as exam
# questions: rules adjusted while looking at them would flatter the score.
TUNING_QUESTIONS = frozenset({
    ("AAPL", "2019-06-30"), ("BA", "2019-06-30"), ("META", "2021-12-31"),
    ("TSM", "2021-12-31"), ("TSM", "2019-06-30"), ("JPM", "2021-12-31"),
})
MIN_CLASS_SHARE = 0.2      # below this share of kept runs, one answer is under-taught


# ── question selection ───────────────────────────────────────────────────────

def load_truth(labels_path: Path = LABELS_PATH) -> dict[tuple[str, str], str]:
    truth: dict[tuple[str, str], str] = {}
    with open(labels_path) as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            for as_of, lab in (rec.get("labels") or {}).items():
                # null = a date that could not be labelled (e.g. not yet listed)
                if isinstance(lab, dict) and lab.get("label") in ("MATERIAL", "NOT_MATERIAL"):
                    truth[(rec["ticker"], as_of)] = lab["label"]
    return truth


def universe_split(labels_path: Path = LABELS_PATH, *, eval_fraction: float = EVAL_FRACTION,
                   seed: int = SPLIT_SEED) -> tuple[list[str], list[str]]:
    """Every company with at least one real-outcome label, split BY COMPANY into
    (train, held-out). Seeded and independent of file order, so it is reproducible."""
    tickers = sorted({t for t, _ in load_truth(labels_path)})
    rng = random.Random(seed)
    rng.shuffle(tickers)
    n_eval = round(len(tickers) * eval_fraction)
    return sorted(tickers[n_eval:]), sorted(tickers[:n_eval])


def select_instances(labels_path: Path, *, tickers: Iterable[str], per_class: int,
                     seed: int = 42, exclude: Iterable[tuple[str, str]] = ()
                     ) -> tuple[list[BrainInstance], dict[tuple[str, str], str]]:
    """Up to `per_class` MATERIAL and `per_class` NOT_MATERIAL questions drawn from
    `tickers` only (seeded), interleaved so a capped run stays balanced."""
    allowed, excluded = set(tickers), set(exclude)
    truth = {k: v for k, v in load_truth(labels_path).items()
             if k[0] in allowed and k not in excluded}
    rng = random.Random(seed)
    by_class: dict[str, list[tuple[str, str]]] = {"MATERIAL": [], "NOT_MATERIAL": []}
    for key in sorted(truth):
        by_class[truth[key]].append(key)
    for keys in by_class.values():
        rng.shuffle(keys)
    material, not_material = by_class["MATERIAL"][:per_class], by_class["NOT_MATERIAL"][:per_class]
    picked: list[tuple[str, str]] = []
    for i in range(max(len(material), len(not_material))):
        picked += [k for k in (material[i:i + 1] + not_material[i:i + 1])]
    instances = [BrainInstance(ticker=t, as_of_date=d, query=_query(t, d)) for t, d in picked]
    return instances, {k: truth[k] for k in picked}


# ── generation ───────────────────────────────────────────────────────────────

def _done_keys(out_path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if not rec.get("error"):
                    done.add((rec["ticker"], rec["as_of"]))
    return done


def _run_one(inst: BrainInstance, brain, verifier):
    from raphi.orchestrators.react_loop import run_react_loop
    return run_react_loop(
        inst.query, brain=brain, verifier=verifier,
        user_context={"validated_tickers": [inst.ticker], "as_of": inst.as_of_date,
                      "fixed_hypotheses": answer_hypotheses(inst.ticker, inst.as_of_date)})


def generate(instances: list[BrainInstance], *, truth: dict[tuple[str, str], str],
             out_path: Path, brain_factory: Callable[[str], object],
             verifier_factory: Callable[[], object] | None = None,
             max_questions: int) -> dict:
    """Run at most `max_questions` not-yet-finished questions and append one record
    each. Failed questions are recorded with `error` and retried on a later run."""
    from raphi.brain.recording import RecordingBrain
    from raphi.orchestrators.trajectory import serialize_trajectory

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done_keys(out_path)
    summary = {"ran": 0, "skipped_done": 0, "errors": 0, "concluded": 0, "correct": 0}
    started = 0
    for inst in instances:
        key = (inst.ticker, inst.as_of_date)
        if key in done:
            summary["skipped_done"] += 1
            continue
        if started >= max_questions:
            break
        started += 1
        gt = truth.get(key)
        base = {"ticker": inst.ticker, "as_of": inst.as_of_date, "query": inst.query, "truth": gt,
                "generated_at": datetime.now(timezone.utc).isoformat()}
        try:
            brain = RecordingBrain(brain_factory(inst.ticker))
            verifier = verifier_factory() if verifier_factory else None
            state = _run_one(inst, brain, verifier)
        except Exception as exc:
            summary["errors"] += 1
            record = {**base, "error": f"{type(exc).__name__}: {exc}"}
        else:
            summary["ran"] += 1
            verdict = state.outcome.get("verdict")
            correct = (verdict == gt) if (verdict and gt) else None
            summary["concluded"] += bool(verdict)
            summary["correct"] += bool(correct)
            record = {**base, "brain": brain.descriptor,
                      "status": state.outcome.get("status"), "reason": state.outcome.get("reason"),
                      "verdict": verdict, "basis": state.outcome.get("basis"), "correct": correct,
                      "rejections": [r.get("reason") for r in state.rejections],
                      "calls": brain.calls, "trajectory": serialize_trajectory(state),
                      "observations": state.observations,
                      "evidence_status": state.evidence_status}
        with open(out_path, "a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    return summary


# ── supervised fine-tuning file ──────────────────────────────────────────────

def build_sft(trajectories_path: Path, out_path: Path, *, eval_tickers: set[str]) -> dict:
    """Prompt/completion pairs from runs that concluded and were correct. A reply
    whose next prompt says it was rejected is dropped, so the student never learns
    a rejected step. Held-out tickers are refused outright."""
    kept_runs: list[dict] = []
    for line in trajectories_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("error"):
            continue
        if rec["ticker"] in eval_tickers:
            raise ValueError(f"trajectory for held-out ticker {rec['ticker']!r}: eval tickers "
                             "must never be used for training")
        if rec.get("status") == "CONCLUDED" and rec.get("correct") is True:
            kept_runs.append(rec)

    examples, dropped = [], 0
    for rec in kept_runs:
        calls = rec.get("calls") or []
        for i, call in enumerate(calls):
            nxt = calls[i + 1]["prompt"] if i + 1 < len(calls) else ""
            if REJECTED_MARKER in nxt:
                dropped += 1
                continue
            examples.append({
                "prompt": [{"role": "user", "content": call["prompt"]}],
                "completion": [{"role": "assistant", "content": call["output"]}],
                "meta": {"ticker": rec["ticker"], "as_of": rec["as_of"], "verdict": rec["verdict"],
                         "basis": rec.get("basis"), "step": i},
            })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        for ex in examples:
            fh.write(json.dumps(ex) + "\n")

    by_verdict = dict(sorted(Counter(r["verdict"] for r in kept_runs).items()))
    smallest = min((by_verdict.get(v, 0) for v in ("MATERIAL", "NOT_MATERIAL")), default=0)
    return {
        "runs_kept": len(kept_runs), "examples": len(examples),
        "rejected_replies_dropped": dropped, "runs_by_verdict": by_verdict,
        "imbalanced": bool(kept_runs) and smallest / len(kept_runs) < MIN_CLASS_SHARE,
    }


# ── CLI ──────────────────────────────────────────────────────────────────────

def _brain_factory(name: str):
    from raphi.brain.factory import get_brain
    return lambda ticker: get_brain(name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--brain", required=True, help="claude | qwen (real API spend) | scripted")
    g.add_argument("--max-questions", type=int, required=True,
                   help="hard cap on questions run in this invocation (no default: it spends money)")
    g.add_argument("--per-class", type=int, default=100)
    g.add_argument("--verify", action="store_true", help="check eliminations with a second brain call")
    g.add_argument("--out", default=str(TRAJECTORIES_PATH))
    s = sub.add_parser("build-sft")
    s.add_argument("--src", default=str(TRAJECTORIES_PATH))
    s.add_argument("--out", default=str(SFT_PATH))
    args = ap.parse_args()

    train_t, eval_t = universe_split(LABELS_PATH)
    if args.cmd == "generate":
        instances, truth = select_instances(LABELS_PATH, tickers=train_t, per_class=args.per_class)
        verifier_factory = None
        if args.verify:
            from raphi.orchestrators.grounding import SemanticVerifier
            from raphi.brain.factory import get_brain
            verifier_factory = lambda: SemanticVerifier(get_brain(args.brain))  # noqa: E731
        summary = generate(instances, truth=truth, out_path=Path(args.out),
                           brain_factory=_brain_factory(args.brain),
                           verifier_factory=verifier_factory, max_questions=args.max_questions)
        print(json.dumps(summary, indent=2))
    else:
        print(json.dumps(build_sft(Path(args.src), Path(args.out), eval_tickers=set(eval_t)),
                         indent=2))


if __name__ == "__main__":
    main()
