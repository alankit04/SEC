from backend.finetune.brain_dataset import (
    TICKERS, RISK_AREAS, AS_OF_DATES, BrainInstance, build_instances,
    split_tickers, build_split,
)


def test_universe_is_unique_and_sized():
    assert len(TICKERS) == len(set(TICKERS))     # no duplicate tickers
    assert len(TICKERS) == 65


def test_risk_areas_present():
    # Topics are now "areas to weigh" in the prompt, not labeled units.
    assert len(RISK_AREAS) == 6
    assert len(RISK_AREAS) == len(set(RISK_AREAS))


def test_as_of_dates_span_2018_to_2025_with_complete_windows():
    assert len(AS_OF_DATES) == len(set(AS_OF_DATES))
    assert len(AS_OF_DATES) == 15
    assert min(AS_OF_DATES).startswith("2018")           # extended back to 2018
    # No anchor after mid-2025: a 2026 question has no finished 12mo outcome yet.
    assert all(d <= "2025-06-30" for d in AS_OF_DATES)


def test_build_instances_per_ticker_per_asof():
    insts = build_instances(["AAPL", "MSFT"])
    assert len(insts) == 2 * len(AS_OF_DATES)           # one per (ticker, as_of), NOT per topic
    assert all(isinstance(i, BrainInstance) for i in insts)
    aapl = [i for i in insts if i.ticker == "AAPL"][0]
    assert aapl.as_of_date in AS_OF_DATES
    assert "AAPL" in aapl.query and aapl.as_of_date in aapl.query
    assert "material downside risk" in aapl.query


def test_split_is_disjoint_no_leak():
    train_t, eval_t = split_tickers()
    assert set(train_t).isdisjoint(set(eval_t))          # the leak guard
    assert len(eval_t) == 15
    assert len(train_t) == 50
    assert set(train_t) | set(eval_t) == set(TICKERS)    # nothing dropped


def test_split_is_reproducible_and_seed_sensitive():
    assert split_tickers(seed=42) == split_tickers(seed=42)
    assert split_tickers(seed=1) != split_tickers(seed=42)


def test_build_split_instances_have_disjoint_tickers():
    train_i, eval_i = build_split()
    train_ticks = {i.ticker for i in train_i}
    eval_ticks = {i.ticker for i in eval_i}
    assert train_ticks.isdisjoint(eval_ticks)            # no ticker leaks across splits
    assert len(train_i) == 50 * len(AS_OF_DATES)
    assert len(eval_i) == 15 * len(AS_OF_DATES)
