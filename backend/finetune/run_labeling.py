"""Run the ground-truth downside-risk labeler over a ticker universe.

Calibration:  python -m backend.finetune.run_labeling --sample 100
Full run:     python -m backend.finetune.run_labeling

SPY is fetched once and reused. One download per ticker; all as-of dates labeled
from that single history. Checkpoint/resume so a multi-hour run survives yfinance
throttling and can be re-launched to pick up where it stopped.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import date
from pathlib import Path

from backend.finetune.brain_dataset import AS_OF_DATES
from backend.finetune.ground_truth import _label_from_series, _PRE, _MIN_POST

BASE = Path(__file__).resolve().parents[2]
TICKERS_JSON = BASE / "company_tickers.json"
OUT = BASE / "data" / "finetune" / "ground_truth_labels.jsonl"
DONE = BASE / "data" / "finetune" / "ground_truth_labels.done.json"

_FETCH_START = "2018-01-01"   # ≥130d before earliest as_of (2018-06-30)


def load_universe() -> list[str]:
    d = json.load(open(TICKERS_JSON))
    rows = d.values() if isinstance(d, dict) else d
    out, seen = [], set()
    for r in rows:
        t = r.get("ticker", "").strip().upper() if isinstance(r, dict) else ""
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _close_series(df):
    import pandas as pd
    if df is None or getattr(df, "empty", True) or "Close" not in df:
        return None
    s = df["Close"]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    return s


def label_ticker(stock_close, spy_close) -> dict:
    import pandas as pd
    aligned = pd.concat([stock_close, spy_close], axis=1, keys=["s", "b"]).dropna()
    if len(aligned) < _PRE + _MIN_POST:
        return {d: None for d in AS_OF_DATES}
    s_arr = aligned["s"].to_numpy()
    b_arr = aligned["b"].to_numpy()
    idx = aligned.index
    out = {}
    for asof in AS_OF_DATES:
        mask = idx >= pd.Timestamp(asof)
        if not mask.any():
            out[asof] = None
            continue
        lbl = _label_from_series(s_arr, b_arr, int(mask.argmax()))
        out[asof] = None if lbl is None else {
            "label": lbl.label, "min_alpha": round(lbl.min_alpha, 4),
            "barrier": round(lbl.barrier, 4), "beta": round(lbl.beta, 2),
            "day_hit": lbl.day_hit,
        }
    return out


def _load_done() -> set[str]:
    if DONE.exists():
        try:
            return set(json.loads(DONE.read_text()))
        except Exception:
            return set()
    return set()


def main():
    import yfinance as yf

    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, help="random N tickers (0 = full universe)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    end = date.today().isoformat()

    universe = load_universe()
    if args.sample:
        random.Random(args.seed).shuffle(universe)
        universe = sorted(universe[: args.sample])

    done = _load_done()
    todo = [t for t in universe if t not in done]
    print(f"universe={len(universe)} already_done={len(done)} todo={len(todo)}", flush=True)

    spy = _close_series(yf.download("SPY", start=_FETCH_START, end=end,
                                    progress=False, auto_adjust=True, actions=False))
    if spy is None:
        print("FATAL: could not fetch SPY", flush=True)
        return

    t0 = time.time()
    fetch_fail = scorable_cells = material = not_material = none_cells = 0
    done_list = list(done)

    with OUT.open("a", encoding="utf-8") as fh:
        for i, tk in enumerate(todo, 1):
            try:
                stock = _close_series(yf.download(tk, start=_FETCH_START, end=end,
                                                  progress=False, auto_adjust=True, actions=False))
            except Exception:
                stock = None
            if stock is None or len(stock) < _PRE + _MIN_POST:
                fetch_fail += 1
                labels = {d: None for d in AS_OF_DATES}
            else:
                labels = label_ticker(stock, spy)
            for d in AS_OF_DATES:
                v = labels[d]
                if v is None:
                    none_cells += 1
                else:
                    scorable_cells += 1
                    material += (v["label"] == "MATERIAL")
                    not_material += (v["label"] == "NOT_MATERIAL")
            fh.write(json.dumps({"ticker": tk, "labels": labels}) + "\n")
            fh.flush()
            done_list.append(tk)
            if i % 20 == 0 or i == len(todo):
                DONE.write_text(json.dumps(done_list))
                el = time.time() - t0
                print(f"[{i}/{len(todo)}] {el:.0f}s  ~{el/i:.2f}s/tkr  "
                      f"scorable_cells={scorable_cells} MATERIAL={material} "
                      f"NOT={not_material} none={none_cells} fetch_fail={fetch_fail}",
                      flush=True)

    el = time.time() - t0
    n = max(1, len(todo))
    print("=" * 60, flush=True)
    print(f"DONE {len(todo)} tickers in {el:.0f}s ({el/n:.2f}s/ticker)", flush=True)
    print(f"fetch_fail={fetch_fail} ({100*fetch_fail/n:.0f}%)  "
          f"scorable_cells={scorable_cells}  MATERIAL={material}  NOT_MATERIAL={not_material}",
          flush=True)
    full = 10368
    print(f"EXTRAPOLATION to full {full} tickers: ~{el/n*full/60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
