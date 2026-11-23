"""Ground-truth labeler for Phase B (design B): did a MATERIAL, STOCK-SPECIFIC
downside risk actually materialize in the 12 months after `as_of`?

Reuses label_builder's proven methodology — beta-adjusted abnormal return vs SPY,
threshold scaled by pre-event volatility — but over a 12-month forward window
instead of a 21-day filing reaction. "Material" = the cumulative BETA-ADJUSTED
(abnormal) return breaches a downside barrier at some point in the window. The
beta adjustment is the whole point: a market-wide crash is NOT a company's
material risk, and the labeler must not count it as one.

The math lives in a pure function `_label_from_series` (fully unit-tested, no
network). `label_downside_risk` is the thin yfinance wrapper around it.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

_PRE = 61          # pre-event prices → 60 differential log returns for vol/beta
_MIN_POST = 60     # need a real forward window to make a call
_DEFAULT_HORIZON = 252   # ~12 trading months
_K = 1.5           # barrier in sigmas (matches label_builder's triple barrier)

_yf_lock = threading.Lock()   # yfinance is not thread-safe


@dataclass(frozen=True)
class DownsideLabel:
    label: str          # "MATERIAL" | "NOT_MATERIAL"
    min_alpha: float    # most-negative cumulative abnormal return reached
    barrier: float      # downside threshold (negative of this)
    beta: float
    day_hit: int        # first day the barrier was breached, else 0
    horizon_days: int   # days actually evaluated


def _label_from_series(stock, spy, event_idx: int, *,
                       horizon_days: int = _DEFAULT_HORIZON, k: float = _K
                       ) -> DownsideLabel | None:
    """Pure core. `stock`/`spy` are aligned price arrays; `event_idx` is the
    as-of trading day. Returns None when there isn't enough clean data."""
    stock = np.asarray(stock, dtype=float)
    spy = np.asarray(spy, dtype=float)
    n = len(stock)
    if len(spy) != n or event_idx < _PRE:
        return None
    post_avail = n - 1 - event_idx
    if post_avail < _MIN_POST:
        return None

    pre_s = stock[event_idx - _PRE: event_idx + 1]
    pre_b = spy[event_idx - _PRE: event_idx + 1]
    if (pre_s <= 0).any() or (pre_b <= 0).any():
        return None
    s_log = np.diff(np.log(pre_s))
    b_log = np.diff(np.log(pre_b))
    diff = s_log - b_log
    diff = diff[np.isfinite(diff)]
    if len(diff) < 30:
        return None
    daily_vol = float(diff.std())
    if not np.isfinite(daily_vol) or daily_vol <= 0:
        return None

    spy_var = float(np.var(b_log))
    if spy_var <= 0 or not np.isfinite(spy_var):
        beta = 1.0
    else:
        raw_beta = float(np.cov(s_log, b_log)[0, 1]) / spy_var
        beta = max(0.0, min(raw_beta, 3.0))   # clamp: outside [0,3] is bad data

    horizon_vol = daily_vol * np.sqrt(horizon_days)
    barrier = k * horizon_vol

    s0 = float(stock[event_idx])
    b0 = float(spy[event_idx])
    if s0 <= 0 or b0 <= 0:
        return None

    last_day = min(horizon_days, post_avail)
    min_alpha = 0.0
    day_hit = 0
    for d in range(1, last_day + 1):
        s = float(stock[event_idx + d])
        b = float(spy[event_idx + d])
        if s <= 0 or b <= 0:
            continue
        cum_alpha = np.log(s / s0) - beta * np.log(b / b0)   # beta-adjusted (abnormal)
        if cum_alpha < min_alpha:
            min_alpha = cum_alpha
        if day_hit == 0 and cum_alpha <= -barrier:
            day_hit = d

    label = "MATERIAL" if min_alpha <= -barrier else "NOT_MATERIAL"
    return DownsideLabel(label=label, min_alpha=float(min_alpha), barrier=float(barrier),
                         beta=float(beta), day_hit=int(day_hit), horizon_days=int(last_day))


def label_downside_risk(ticker: str, as_of: str, *,
                        horizon_days: int = _DEFAULT_HORIZON) -> DownsideLabel | None:
    """Thin network wrapper: fetch prices around `as_of` and label via the pure
    core. Returns None on any data problem (caller treats None as 'unscorable')."""
    import pandas as pd
    import yfinance as yf
    from datetime import date, timedelta

    as_of_d = date.fromisoformat(as_of)
    start = (as_of_d - timedelta(days=130)).isoformat()
    end = (as_of_d + timedelta(days=int(horizon_days * 1.6) + 30)).isoformat()

    with _yf_lock:
        try:
            data = yf.download([ticker, "SPY"], start=start, end=end,
                               progress=False, auto_adjust=True, actions=False)
        except Exception:
            return None
    if data is None or data.empty or "Close" not in data:
        return None
    close = data["Close"]
    if ticker not in close.columns or "SPY" not in close.columns:
        return None
    aligned = close[[ticker, "SPY"]].dropna()
    if getattr(aligned.index, "tz", None) is not None:
        aligned.index = aligned.index.tz_localize(None)
    if len(aligned) < _PRE + _MIN_POST:
        return None

    event_mask = aligned.index >= pd.Timestamp(as_of)
    if not event_mask.any():
        return None
    event_idx = int(event_mask.argmax())
    return _label_from_series(aligned[ticker].to_numpy(), aligned["SPY"].to_numpy(),
                              event_idx, horizon_days=horizon_days)
