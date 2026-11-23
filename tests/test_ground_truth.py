import numpy as np

from backend.finetune.ground_truth import _label_from_series, DownsideLabel

EVENT = 100          # as-of trading day
N = 100 + 1 + 200    # 61 pre + event + 200 post → plenty


def _prices_from_returns(returns):
    return 100.0 * np.exp(np.cumsum(returns))


def _base(seed=0):
    """Beta~1 stock with modest idiosyncratic noise; SPY random walk. No crash."""
    rng = np.random.default_rng(seed)
    spy_ret = rng.normal(0, 0.01, N)
    idio = rng.normal(0, 0.005, N)
    stock_ret = spy_ret + idio
    return stock_ret, spy_ret


def test_no_abnormal_move_is_not_material():
    stock_ret, spy_ret = _base(seed=1)
    out = _label_from_series(_prices_from_returns(stock_ret),
                             _prices_from_returns(spy_ret), EVENT)
    assert isinstance(out, DownsideLabel)
    assert out.label == "NOT_MATERIAL"
    assert out.day_hit == 0


def test_stock_specific_crash_is_material():
    stock_ret, spy_ret = _base(seed=2)
    # Inject a big STOCK-SPECIFIC drop ~40 trading days after the event.
    stock_ret[EVENT + 40] -= 0.45     # SPY untouched → this is pure abnormal downside
    out = _label_from_series(_prices_from_returns(stock_ret),
                             _prices_from_returns(spy_ret), EVENT)
    assert out.label == "MATERIAL"
    assert out.day_hit > 0
    assert out.min_alpha <= -out.barrier


def test_market_wide_crash_is_not_material():
    # The validity test: BOTH stock and SPY crash together (beta-driven, not
    # company-specific). Beta adjustment must cancel it → NOT a material risk.
    stock_ret, spy_ret = _base(seed=3)
    spy_ret[EVENT + 30] -= 0.30
    stock_ret[EVENT + 30] -= 0.30     # moves with the market, no abnormal component
    out = _label_from_series(_prices_from_returns(stock_ret),
                             _prices_from_returns(spy_ret), EVENT)
    assert out.label == "NOT_MATERIAL"


def test_insufficient_pre_history_returns_none():
    stock_ret, spy_ret = _base(seed=4)
    out = _label_from_series(_prices_from_returns(stock_ret),
                             _prices_from_returns(spy_ret), event_idx=10)  # < 61 pre
    assert out is None


def test_insufficient_post_window_returns_none():
    stock_ret, spy_ret = _base(seed=5)
    out = _label_from_series(_prices_from_returns(stock_ret),
                             _prices_from_returns(spy_ret), event_idx=N - 10)  # < 60 post
    assert out is None
