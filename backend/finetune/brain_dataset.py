"""Ground-truth instance builder for the Phase B "beat Claude" experiment (design B).

Each instance is a POINT-IN-TIME, per-ticker question:
    "As of <date>, does <ticker> face a material downside risk over the next 12 months?"

The truth label is the ACTUAL forward price outcome (Piece 2, reusing label_builder's
beta-adjusted abnormal-return / barrier logic) — independent of Claude. We deliberately
do NOT attribute the outcome to a specific risk topic, because that attribution can't be
verified from price data; the 6 risk areas below are given to the model only as "areas to
weigh," not as separate labeled units.

The split is BY TICKER (seeded, reproducible) so the held-out exam is on companies the
model never trained on — generalization, not memorization, and no train/eval leakage.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

# Curated, version-pinned universe: 65 liquid large/mid caps with real SEC filings.
TICKERS = [
    # Technology (20)
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "ORCL", "CRM",
    "ADBE", "AMD", "INTC", "QCOM", "CSCO", "IBM", "TXN", "NOW", "INTU", "MU",
    # Financials (10)
    "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "V", "MA", "BLK",
    # Healthcare (10)
    "UNH", "JNJ", "LLY", "PFE", "MRK", "ABBV", "TMO", "ABT", "BMY", "AMGN",
    # Consumer (10)
    "WMT", "COST", "HD", "PG", "KO", "PEP", "MCD", "NKE", "SBUX", "TGT",
    # Energy (3)
    "XOM", "CVX", "COP",
    # Industrials (7)
    "BA", "CAT", "GE", "HON", "UPS", "LMT", "DE",
    # Communications (5)
    "DIS", "NFLX", "CMCSA", "T", "VZ",
]

# Areas the model is prompted to weigh when reasoning — NOT separate labeled units.
RISK_AREAS = [
    "supply chain",
    "customer concentration",
    "litigation",
    "regulatory",
    "liquidity and debt",
    "foreign exchange",
]

# Semiannual historical anchors, 2018 → 2025-06-30. Each is old enough that a
# (near-)complete 12-month forward outcome is already known (today is mid-2026);
# we deliberately do NOT anchor after 2025-06-30, because a question "as of 2026"
# has no finished outcome yet. More anchors per ticker → more training data.
# NOTE: 12-month forward windows of consecutive (6-months-apart) anchors overlap,
# so labels for the same ticker across adjacent anchors are correlated — fine for
# training volume, but not statistically independent observations.
AS_OF_DATES = [
    "2018-06-30", "2018-12-31",
    "2019-06-30", "2019-12-31",
    "2020-06-30", "2020-12-31",
    "2021-06-30", "2021-12-31",
    "2022-06-30", "2022-12-31",
    "2023-06-30", "2023-12-31",
    "2024-06-30", "2024-12-31",
    "2025-06-30",
]

SPLIT_SEED = 42
N_EVAL_TICKERS = 15


@dataclass(frozen=True)
class BrainInstance:
    ticker: str
    as_of_date: str
    query: str


def _query(ticker: str, as_of: str) -> str:
    return (f"As of {as_of}, does {ticker} face a material downside risk "
            f"over the next 12 months?")


def answer_hypotheses(ticker: str, as_of: str) -> list[dict]:
    """The two possible answers to the instance question, as fixed hypotheses for
    the reasoning loop. Labels match ground_truth labels, so a concluded run's
    verdict is directly comparable with the real outcome."""
    return [
        {"id": "H1", "label": "MATERIAL",
         "claim": f"{ticker} faces a material downside risk over the next 12 months"},
        {"id": "H2", "label": "NOT_MATERIAL",
         "claim": f"{ticker} does not face a material downside risk over the next 12 months"},
    ]


def build_instances(tickers, *, as_of_dates=AS_OF_DATES) -> list[BrainInstance]:
    return [
        BrainInstance(ticker=t, as_of_date=d, query=_query(t, d))
        for t in tickers for d in as_of_dates
    ]


def split_tickers(tickers=TICKERS, *, seed: int = SPLIT_SEED,
                  n_eval: int = N_EVAL_TICKERS) -> tuple[list[str], list[str]]:
    """Seeded, reproducible ticker split. Returns (train, eval) — disjoint."""
    rng = random.Random(seed)
    shuffled = list(tickers)
    rng.shuffle(shuffled)
    eval_t = sorted(shuffled[:n_eval])
    train_t = sorted(shuffled[n_eval:])
    return train_t, eval_t


def build_split(*, tickers=TICKERS, seed: int = SPLIT_SEED,
                n_eval: int = N_EVAL_TICKERS, as_of_dates=AS_OF_DATES
                ) -> tuple[list[BrainInstance], list[BrainInstance]]:
    train_t, eval_t = split_tickers(tickers, seed=seed, n_eval=n_eval)
    return (build_instances(train_t, as_of_dates=as_of_dates),
            build_instances(eval_t, as_of_dates=as_of_dates))
