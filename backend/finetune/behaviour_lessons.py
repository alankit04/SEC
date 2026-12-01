"""Behaviour lessons — teach the local Qwen how to behave inside RAPHI's loop.

The untrained Qwen showed three failures: it cited evidence that did not exist,
its reasoning pointed one way while its update pointed the other ("strong revenue
rules out downside" -> eliminates NOT_MATERIAL), and it repeated a step after the
loop rejected it. These lessons target exactly those.

A rule-based TEACHER drives the REAL loop (same prompts, same evidence, same
checks), so every lesson prompt is exactly what the loop produces. The teacher
sometimes makes the first two mistakes on purpose; the loop rejects them, those
replies are dropped, and the correct recovery that follows — written in the real
"your previous step was rejected" context — is kept. Every quote is verbatim from
the evidence and the reasoning always points the same way as the update.

What this does NOT teach: financial judgement. The teacher's reading of numbers is
a simple fixed rule (losses or very high leverage -> supports MATERIAL, otherwise
NOT_MATERIAL), and any specific disclosed risk supports MATERIAL without ruling the
other answer out. The lessons teach the loop's discipline, not the right answer.

    python -m backend.finetune.behaviour_lessons --per-class 30     # free (fetches evidence only)
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Callable

from backend.finetune.brain_dataset import BrainInstance, answer_hypotheses
from raphi.brain.interface import BrainOutput

ROOT = Path(__file__).resolve().parents[2]
LESSONS_PATH = ROOT / "data" / "finetune" / "behaviour_sft.jsonl"
REJECTED = "Your previous step was rejected:"
RISK_WORDS = ("adverse", "materially", "decline", "loss", "impair", "uncertain", "disrupt")


# ── reading evidence (fixed, transparent rules) ──────────────────────────────

def read_numbers(text: str) -> tuple[str, str, str] | None:
    """(hypothesis, verbatim line, reason) from point-in-time fundamentals, or None."""
    # Not anchored to line starts: in the loop's observation text the first figure
    # follows a "summary=" prefix. The matched text is still quoted verbatim.
    margin = re.search(r"Net margin \(fiscal year ended [^)]*\): (-?[\d.]+)%", text)
    leverage = re.search(r"Liabilities to assets \(as of [^)]*\): ([\d.]+)", text)
    if margin and float(margin.group(1)) < 0:
        return "H1", margin.group(0), "the company is losing money"
    if leverage and float(leverage.group(1)) > 0.9:
        return "H1", leverage.group(0), "liabilities nearly equal its assets"
    if margin:
        return "H2", margin.group(0), "the company is profitable"
    if leverage:
        return "H2", leverage.group(0), "its leverage is moderate"
    return None


def risk_sentence(text: str) -> str | None:
    """A verbatim sentence from a filing passage that names a specific risk."""
    body = text.split("\n", 1)[1] if "\n" in text else text
    for sentence in re.split(r"(?<=\.)\s+", body):
        s = sentence.strip()
        if 40 <= len(s) <= 220 and '"' not in s and any(w in s.lower() for w in RISK_WORDS):
            return s
    return None


def _observations(prompt: str) -> dict[str, str]:
    if "Observations so far:" not in prompt:
        return {}
    section = prompt.split("Observations so far:", 1)[1].split("\nEmit your next reasoning step", 1)[0]
    parts = re.split(r"^  (ev_\d+): ", section, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


# ── the teacher ──────────────────────────────────────────────────────────────

class LessonTeacher:
    """A scripted Brain whose replies depend on the evidence in the prompt. It never
    talks to a model; it exists to produce exact, correct loop replies."""
    descriptor = "teacher/behaviour-lessons"

    def __init__(self, ticker: str, *, cite_mistake: bool, elimination_mistake: bool):
        self.ticker = ticker
        self.plan = ((["bad_cite"] if cite_mistake else []) + ["ask_numbers"]
                     + (["bad_elimination"] if elimination_mistake else [])
                     + ["read_numbers", "read_filing", "answer"])
        self.supports: dict[str, list[str]] = {"H1": [], "H2": []}

    def _need(self) -> str:
        return f"Need: decide whether {self.ticker} faces a material downside risk over the next 12 months.\n"

    def generate(self, prompt: str, stops, *, max_tokens: int = 1024, temperature: float = 0.0):
        step = self.plan.pop(0) if self.plan else "answer"
        obs = _observations(prompt)
        numbers_id = next((k for k, v in obs.items() if v.startswith("[financial_fundamentals")), None)
        filing_id = next((k for k, v in obs.items() if v.startswith("[filing_disclosure")), None)
        rejected = REJECTED in prompt
        t = self.ticker
        if step == "bad_cite":                       # planted mistake 1: evidence that does not exist
            text = (self._need() + 'Update:\nH2 [eliminated] obs=E1 span="filing metadata only"\n'
                    "Thought: The filings suggest no new risks.\nAction: filing_disclosure\n"
                    f"Action Input: subject={t}; focus=risk factors; discriminates=H1,H2\n")
        elif step == "ask_numbers":
            lead = ("My previous step cited evidence that does not exist; I have no evidence yet, "
                    "so I will not update either answer. " if rejected else
                    "I have no evidence yet, so I will not update either answer. ")
            text = (self._need() + f"Thought: {lead}Size, profitability and leverage come first: they "
                    "show whether a risk could be large enough to matter.\nAction: financial_fundamentals\n"
                    f"Action Input: subject={t}; focus=revenue, margins and debt; discriminates=H1,H2\n")
        elif step == "bad_elimination":              # planted mistake 2: figures that support H2 used to eliminate it
            read = read_numbers(obs.get(numbers_id, "")) if numbers_id else None
            if not read:
                return self.generate(prompt, stops)
            text = (f'Update:\nH2 [eliminated] obs={numbers_id} span="{read[1]}"\n'
                    "Thought: Strong figures rule out a material downside.\nAction: financial_fundamentals\n"
                    f"Action Input: subject={t}; focus=debt; discriminates=H1,H2\n")
        elif step == "read_numbers":
            read = read_numbers(obs.get(numbers_id, "")) if numbers_id else None
            lead = ("My previous step tried to eliminate H2 with figures that do not refute it; I will "
                    "not repeat that. " if rejected else "")
            if read:
                hyp, line, why = read
                self.supports[hyp].append(numbers_id)
                text = (f'Update:\n{hyp} [strengthened] obs={numbers_id} span="{line}"\n'
                        f"Thought: {lead}This figure supports {hyp}: {why}. It does not rule out the other "
                        "answer, so nothing is eliminated. Next I check the filing for a specific risk.\n"
                        "Action: filing_disclosure\n"
                        f"Action Input: subject={t}; focus=risk factors; discriminates=H1,H2\n")
            else:
                text = (f"Thought: {lead}The fundamentals do not include a margin or leverage figure I can "
                        "use, so I will not update either answer. I will check the filing for a "
                        "specific risk.\nAction: filing_disclosure\n"
                        f"Action Input: subject={t}; focus=risk factors; discriminates=H1,H2\n")
        elif step == "read_filing":
            sentence = risk_sentence(obs.get(filing_id, "")) if filing_id else None
            if sentence:
                self.supports["H1"].append(filing_id)
                text = (f'Update:\nH1 [strengthened] obs={filing_id} span="{sentence}"\n'
                        "Thought: The filing names a specific risk, which supports H1. A disclosed risk "
                        "does not show the downside will happen, so H2 is not eliminated.\n")
                return BrainOutput(text=text + self._answer(), stop_reason="end")
            text = ("Thought: The filing passage does not name a specific risk, so I will not update "
                    "either answer.\n" + self._answer())
        else:
            text = self._answer()
        return BrainOutput(text=text, stop_reason="stop_sequence")

    def _answer(self) -> str:
        h1, h2 = self.supports["H1"], self.supports["H2"]
        if bool(h1) != bool(h2):
            hyp, ids = ("H1", h1) if h1 else ("H2", h2)
            return f"Answer: {hyp} is the only answer with grounded support.\nCites: {', '.join(ids)}\n"
        return ("Answer: The evidence supports both answers (or neither), so it does not settle the "
                f"question.\nCites: {', '.join(h1 + h2)}\n")


class _RejectingJudge:
    """The teacher only eliminates as a planted mistake, so the judge rejects every elimination."""
    descriptor = "teacher/judge"

    def generate(self, prompt, stops, *, max_tokens=4, temperature=0.0):
        return BrainOutput(text="INSUFFICIENT", stop_reason="end")


# ── building lessons ─────────────────────────────────────────────────────────

def build_lessons(instances: list[BrainInstance], *, out_path: Path, eval_tickers: set[str],
                  mistakes: Callable[[int], tuple[bool, bool]] | None = None, seed: int = 42) -> dict:
    from raphi.brain.recording import RecordingBrain
    from raphi.orchestrators.grounding import SemanticVerifier
    from raphi.orchestrators.react_loop import run_react_loop

    bad = [i.ticker for i in instances if i.ticker in eval_tickers]
    if bad:
        raise ValueError(f"held-out exam companies must never be used for lessons: {sorted(set(bad))}")
    rng = random.Random(seed)
    mistakes = mistakes or (lambda i: (rng.random() < 0.5, rng.random() < 0.5))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"questions": 0, "examples": 0, "rejected_replies_dropped": 0, "errors": 0}
    with open(out_path, "w") as fh:
        for i, inst in enumerate(instances):
            cite, elim = mistakes(i)
            brain = RecordingBrain(LessonTeacher(inst.ticker, cite_mistake=cite, elimination_mistake=elim))
            try:
                run_react_loop(inst.query, brain=brain, verifier=SemanticVerifier(_RejectingJudge()),
                               user_context={"validated_tickers": [inst.ticker], "as_of": inst.as_of_date,
                                             "fixed_hypotheses": answer_hypotheses(inst.ticker, inst.as_of_date)})
            except Exception:
                report["errors"] += 1
                continue
            report["questions"] += 1
            calls = brain.calls
            for n, call in enumerate(calls):
                nxt = calls[n + 1]["prompt"] if n + 1 < len(calls) else ""
                if REJECTED in nxt:
                    report["rejected_replies_dropped"] += 1
                    continue
                fh.write(json.dumps({
                    "prompt": [{"role": "user", "content": call["prompt"]}],
                    "completion": [{"role": "assistant", "content": call["output"]}],
                    "meta": {"ticker": inst.ticker, "as_of": inst.as_of_date, "verdict": "behaviour",
                             "basis": "lesson", "step": n},
                }) + "\n")
                report["examples"] += 1
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=30)
    ap.add_argument("--out", default=str(LESSONS_PATH))
    args = ap.parse_args()
    from backend.finetune.trajectories import LABELS_PATH, select_instances, universe_split
    train_t, eval_t = universe_split(LABELS_PATH)
    instances, _ = select_instances(LABELS_PATH, tickers=train_t, per_class=args.per_class, seed=7)
    print(json.dumps(build_lessons(instances, out_path=Path(args.out), eval_tickers=set(eval_t)), indent=2))


if __name__ == "__main__":
    main()
