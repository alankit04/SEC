"""
portfolio_manager.py  —  Portfolio with real-time P&L and historical VaR.
"""

import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

try:
    from paths import PORTFOLIO_FILE
    from user_data_store import load_json, path_lock, save_json
except ImportError:  # pragma: no cover - package import path
    from backend.paths import PORTFOLIO_FILE
    from backend.user_data_store import load_json, path_lock, save_json


def _safe_float(v) -> "float | None":
    """Convert NaN/Inf to None so JSON serialization doesn't fail."""
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None

TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.-]{0,9}$")


def _load(portfolio_file: Path | None = None) -> dict:
    """Missing file -> empty portfolio; corrupt file -> CorruptStoreError (never reset)."""
    path = Path(portfolio_file or PORTFOLIO_FILE)
    return load_json(path, {"positions": []})


def _save(data: dict, portfolio_file: Path | None = None):
    path = Path(portfolio_file or PORTFOLIO_FILE)
    save_json(path, data)


# ──────────────────────────────────────────────────────────────────────
class PortfolioManager:
    def __init__(self):
        self._price_cache:  dict = {}
        self._price_ts:     dict = {}
        self._hist_cache:   dict = {}
        self._hist_ts:      dict = {}
        self._PRICE_TTL = 60
        self._HIST_TTL  = 3600

    # ------------------------------------------------------------------
    def _current_price(self, ticker: str) -> float | None:
        key = ticker
        if key in self._price_ts and (time.time() - self._price_ts[key]) < self._PRICE_TTL:
            return self._price_cache[key]
        try:
            t    = yf.Ticker(ticker)
            hist = t.history(period="5d")
            if len(hist) == 0:
                return None
            price = _safe_float(hist["Close"].iloc[-1])
            if price is None:
                return None
            self._price_cache[key] = price
            self._price_ts[key]    = time.time()
            return price
        except Exception:
            return None

    def _hist_returns(self, ticker: str) -> pd.Series:
        key = ticker
        if key in self._hist_ts and (time.time() - self._hist_ts[key]) < self._HIST_TTL:
            return self._hist_cache[key]
        try:
            hist = yf.Ticker(ticker).history(period="1y")
            ret  = hist["Close"].pct_change().dropna()
            self._hist_cache[key] = ret
            self._hist_ts[key]    = time.time()
            return ret
        except Exception:
            return pd.Series(dtype=float)

    # ------------------------------------------------------------------
    def snapshot(self, portfolio_file: Path | None = None) -> dict:
        data      = _load(portfolio_file)
        positions = data.get("positions", [])

        enriched     = []
        total_value  = 0.0
        total_cost   = 0.0
        returns_map  = {}

        for pos in positions:
            ticker  = str(pos.get("ticker", "")).strip().upper()
            if not TICKER_RE.match(ticker):
                continue
            shares  = pos.get("shares", 0)
            entry   = pos.get("entry_price", 0)
            direct  = pos.get("direction", "LONG")

            cur_price = self._current_price(ticker)
            if cur_price is None:
                cur_price = entry

            mv = abs(shares) * cur_price
            if direct == "LONG":
                pnl    = (cur_price - entry) * shares
                pnl_pct = (cur_price - entry) / entry * 100 if entry else 0
            elif direct == "SHORT":
                pnl    = (entry - cur_price) * abs(shares)
                pnl_pct = (entry - cur_price) / entry * 100 if entry else 0
            else:
                pnl     = 0
                pnl_pct = 0

            total_value += mv
            total_cost  += abs(shares) * entry

            ret = self._hist_returns(ticker)
            if len(ret) > 10:
                returns_map[ticker] = ret * (1 if direct == "LONG" else -1)

            enriched.append({
                **pos,
                "ticker": ticker,
                "current_price": round(cur_price, 2),
                "market_value":  round(mv, 0),
                "pnl":           round(pnl, 2),
                "pnl_pct":       round(pnl_pct, 2),
                "weight":        0,   # filled below
            })

        # Weights
        for p in enriched:
            p["weight"] = round(p["market_value"] / total_value * 100, 1) if total_value else 0

        # Total P&L
        total_pnl     = total_value - total_cost
        total_pnl_pct = total_pnl / total_cost * 100 if total_cost else 0

        # VaR (historical simulation)
        var_95, var_99 = self._compute_var(enriched, total_value, returns_map)

        # Sharpe (annualised)
        sharpe = self._compute_sharpe(enriched, returns_map)

        # Portfolio vs SPY alpha
        alpha_pct = self._portfolio_alpha(total_value, total_cost, enriched, returns_map)

        return {
            "positions":     enriched,
            "total_value":   round(total_value,  0),
            "total_cost":    round(total_cost,   0),
            "total_pnl":     round(total_pnl,    2),
            "total_pnl_pct": round(total_pnl_pct, 2),
            "var_95":        round(var_95,  0),
            "var_99":        round(var_99,  0),
            "sharpe":        round(sharpe, 2),
            "alpha_pct":     round(alpha_pct, 2),
        }

    # ------------------------------------------------------------------
    def _compute_var(self, positions: list, total_value: float,
                     returns_map: dict) -> tuple[float, float]:
        if not returns_map or total_value == 0:
            return 0, 0
        weights = {}
        for p in positions:
            t = p["ticker"]
            if t in returns_map:
                weights[t] = p["market_value"] / total_value

        tickers = list(weights.keys())
        df      = pd.DataFrame({t: returns_map[t] for t in tickers}).dropna()
        if df.empty:
            return 0, 0

        w       = np.array([weights[t] for t in tickers])
        port_ret = df.values @ w
        var_95  = -np.percentile(port_ret, 5)  * total_value
        var_99  = -np.percentile(port_ret, 1)  * total_value
        return max(var_95, 0), max(var_99, 0)

    def _compute_sharpe(self, positions: list, returns_map: dict) -> float:
        if not returns_map:
            return 0.0
        combined = pd.concat(returns_map.values(), axis=1).mean(axis=1).dropna()
        if combined.std() == 0:
            return 0.0
        return float(combined.mean() / combined.std() * np.sqrt(252))

    def _portfolio_alpha(
        self,
        total_value: float,
        total_cost: float,
        enriched: list,
        returns_map: dict,
    ) -> float:
        if total_cost == 0:
            return 0.0

        # Use trailing 1-year returns already in returns_map so both sides
        # cover the identical date range (fixes mismatched-horizon comparison).
        if returns_map and total_value > 0:
            try:
                weights = {
                    p["ticker"]: p["market_value"] / total_value
                    for p in enriched
                    if p["ticker"] in returns_map
                }
                if weights:
                    port_series = sum(
                        returns_map[t] * w for t, w in weights.items()
                    ).dropna()
                    spy_hist = yf.Ticker("SPY").history(period="1y")
                    spy_series = spy_hist["Close"].pct_change().dropna()
                    common = port_series.index.intersection(spy_series.index)
                    if len(common) > 20:
                        port_1y = float((1 + port_series.loc[common]).prod() - 1) * 100
                        spy_1y  = float((1 + spy_series.loc[common]).prod() - 1) * 100
                        return round(port_1y - spy_1y, 2)
            except Exception:
                pass

        # Fallback when returns_map unavailable: P&L since entry vs 1-year SPY
        port_ret = (total_value - total_cost) / total_cost * 100
        try:
            spy = yf.Ticker("SPY").history(period="1y")
            if len(spy) >= 2:
                spy_ret = (float(spy["Close"].iloc[-1]) - float(spy["Close"].iloc[0])) \
                          / float(spy["Close"].iloc[0]) * 100
                return round(port_ret - spy_ret, 2)
        except Exception:
            pass
        return round(port_ret, 2)

    # ------------------------------------------------------------------
    def update_positions(self, positions: list, portfolio_file: Path | None = None):
        path = Path(portfolio_file or PORTFOLIO_FILE)
        clean = []
        for pos in positions:
            ticker = str(pos.get("ticker", "")).strip().upper()
            if not TICKER_RE.match(ticker):
                continue
            clean.append({**pos, "ticker": ticker})
        with path_lock(path):
            data = _load(path)
            data["positions"] = clean
            _save(data, path)

    def get_positions(self, portfolio_file: Path | None = None) -> list:
        return _load(portfolio_file).get("positions", [])
