"""Phase B step 5 — the final exam (scoreboard).

Every arm answers the SAME held-out questions (held-out companies from
trajectories.universe_split only, never trained on; TUNING_QUESTIONS excluded)
through the same reasoning loop and evidence as step 3, and is scored against the
real outcome. Reported per arm:
    coverage            share of questions that concluded at all
    accuracy_all        correct / all questions (UNCERTAIN counts as not correct)
    accuracy_concluded  correct / concluded (None if nothing concluded)
    by_basis            eliminated vs weighed conclusions, kept apart
    confusion, recall   per real answer, so a brain that always says NOT_MATERIAL
                        cannot look good on a NOT_MATERIAL-heavy exam

Arms (each spends API money; a hard --max-questions cap applies per arm):
    claude                              ClaudeBrain
    qwen                                hosted Qwen from RAPHI_QWEN_* settings (untrained base)
    qwen:<model>[@<endpoint /v1 URL>]   a specific model, e.g. the trained adapter's endpoint

    python -m backend.finetune.scoreboard --arm claude --arm qwen --per-class 20 --max-questions 40
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from backend.finetune.brain_dataset import BrainInstance
from backend.finetune.trajectories import (
    LABELS_PATH, TUNING_QUESTIONS, generate, select_instances, universe_split,
)

ROOT = Path(__file__).resolve().parents[2]
EXAM_DIR = ROOT / "data" / "finetune" / "scoreboard"
ANSWERS = ("MATERIAL", "NOT_MATERIAL")


def parse_arm(spec: str) -> tuple[str, str | None, str | None]:
    brain, _, rest = spec.partition(":")
    if not rest:
        return brain, None, None
    model, _, endpoint = rest.partition("@")
    return brain, model or None, endpoint or None


def arm_name_and_spec(arg: str) -> tuple[str, str]:
    """`name=spec` names an arm explicitly (base and trained Qwen share a model name);
    a bare spec is its own name."""
    if "=" in arg.split("@")[0]:
        name, spec = arg.split("=", 1)
        return name, spec
    return arg, arg


def verifier_factory_for(spec: str) -> Callable[[], object]:
    """A constant judge for eliminations: `claude` (API spend) or a Qwen spec such as
    qwen:<model>@http://127.0.0.1:8080/v1 (free, local)."""
    from raphi.orchestrators.grounding import SemanticVerifier
    brain = _factory(spec)
    return lambda: SemanticVerifier(brain(""))


def _factory(spec: str) -> Callable[[str], object]:
    brain, model, endpoint = parse_arm(spec)
    if brain == "qwen" and (model or endpoint):
        from raphi.brain.qwen import QwenBrain
        return lambda ticker: QwenBrain(endpoint=endpoint, model=model)
    from raphi.brain.factory import get_brain
    return lambda ticker: get_brain(brain)


REJECTED_MARKER = "Your previous step was rejected:"


def _rejection_messages(calls: list[dict]) -> list[str | None]:
    """For each brain reply, the loop's rejection message (read from the next prompt) or None."""
    out = []
    for i in range(len(calls)):
        nxt = calls[i + 1]["prompt"] if i + 1 < len(calls) else ""
        out.append(nxt.split(REJECTED_MARKER, 1)[1].split("\nTry again.")[0].strip()
                   if REJECTED_MARKER in nxt else None)
    return out


def behaviour(records: list[dict]) -> dict:
    """How the brain behaves in the loop, per question — the three failure patterns
    seen in the untrained local Qwen, plus how much evidence it gathers."""
    n = len(records) or 1
    nonexistent = repeated = steps = 0
    for r in records:
        calls = r.get("calls") or []
        steps += len(calls)
        msgs = _rejection_messages(calls)
        nonexistent += sum(1 for m in msgs if m and "does not exist" in m)
        repeated += sum(1 for a, b in zip(msgs, msgs[1:]) if a and b and a == b)
    return {
        "steps_per_question": steps / n,
        "evidence_per_question": sum(len(r.get("evidence_status") or {}) for r in records) / n,
        "rejected_steps_per_question": sum(len(r.get("rejections") or []) for r in records) / n,
        "nonexistent_evidence_citations": nonexistent,
        "eliminations_judge_rejected": sum((r.get("rejections") or []).count("unverified_elimination")
                                           for r in records),
        "same_rejection_repeated": repeated,
    }


def score(records: list[dict]) -> dict:
    n = len(records)
    concluded = [r for r in records if r.get("verdict")]
    correct = [r for r in concluded if r.get("correct")]
    by_basis: dict[str, dict] = {}
    for r in concluded:
        b = by_basis.setdefault(r.get("basis") or "unknown", {"n": 0, "correct": 0})
        b["n"] += 1
        b["correct"] += bool(r.get("correct"))
    confusion = {t: {"MATERIAL": 0, "NOT_MATERIAL": 0, "UNCERTAIN": 0} for t in ANSWERS}
    for r in records:
        if r.get("truth") in confusion:
            confusion[r["truth"]][r.get("verdict") or "UNCERTAIN"] += 1
    recall = {t: (confusion[t][t] / sum(confusion[t].values()) if sum(confusion[t].values()) else None)
              for t in ANSWERS}
    return {
        "questions": n, "concluded": len(concluded), "correct": len(correct),
        "coverage": len(concluded) / n if n else 0.0,
        "accuracy_all": len(correct) / n if n else 0.0,
        "accuracy_concluded": len(correct) / len(concluded) if concluded else None,
        "by_basis": by_basis, "confusion": confusion, "recall": recall,
        "behaviour": behaviour(records),
    }


def run_exam(instances: list[BrainInstance], *, truth: dict, out_dir: Path,
             eval_tickers: set[str], arms: dict[str, Callable[[str], object]],
             verifier_factory: Callable[[], object] | None = None,
             max_questions: int) -> dict:
    outside = sorted({i.ticker for i in instances} - set(eval_tickers))
    if outside:
        raise ValueError(f"exam questions must come from held-out tickers only; not held-out: {outside}")
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {(i.ticker, i.as_of_date) for i in instances}
    report = {"questions": len(instances), "arms": {}}
    for name, factory in arms.items():
        path = out_dir / f"{name}.jsonl"
        generate(instances, truth=truth, out_path=path, brain_factory=factory,
                 verifier_factory=verifier_factory, max_questions=max_questions)
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        records = [r for r in records if not r.get("error") and (r["ticker"], r["as_of"]) in wanted]
        report["arms"][name] = score(records)
    return report


def _pct(x) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def to_markdown(report: dict) -> str:
    lines = ["| Arm | Questions | Concluded | Correct | Accuracy (all) | Accuracy (concluded) "
             "| Recall MATERIAL | Recall NOT_MATERIAL |",
             "|---|---|---|---|---|---|---|---|"]
    for name, a in report["arms"].items():
        lines.append(f"| {name} | {a['questions']} | {a['concluded']} | {a['correct']} | "
                     f"{_pct(a['accuracy_all'])} | {_pct(a['accuracy_concluded'])} | "
                     f"{_pct(a['recall']['MATERIAL'])} | {_pct(a['recall']['NOT_MATERIAL'])} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True,
                    help="claude | qwen | qwen:<model>[@<endpoint>] (repeatable; each spends API money)")
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--max-questions", type=int, required=True,
                    help="hard cap per arm per invocation (no default: it spends money)")
    ap.add_argument("--verifier", default="",
                    help="judge for eliminations: claude | qwen:<model>@<endpoint> (keep it the same "
                         "for every arm and every run you compare)")
    ap.add_argument("--out-dir", default=str(EXAM_DIR))
    args = ap.parse_args()

    _, eval_t = universe_split(LABELS_PATH)
    instances, truth = select_instances(LABELS_PATH, tickers=eval_t, per_class=args.per_class,
                                        exclude=TUNING_QUESTIONS)
    verifier_factory = verifier_factory_for(args.verifier) if args.verifier else None
    report = run_exam(instances, truth=truth, out_dir=Path(args.out_dir), eval_tickers=set(eval_t),
                      arms={name: _factory(spec)
                            for name, spec in map(arm_name_and_spec, args.arm)},
                      verifier_factory=verifier_factory, max_questions=args.max_questions)
    (Path(args.out_dir) / "report.json").write_text(json.dumps(report, indent=2))
    print(to_markdown(report))


if __name__ == "__main__":
    main()
