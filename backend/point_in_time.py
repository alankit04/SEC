"""point_in_time.py — numbers as they were known on a past date.

Two evidence sources for questions asked "as of T":

* fundamentals_from_facts: EDGAR XBRL company facts, counting only facts FILED on
  or before T. A later restatement of an older year is therefore invisible, exactly
  as it was to an investor at T. Revenue is read across every name it has been
  reported under (e.g. SalesRevenueNet before ASC 606, RevenueFromContract... after).

* market_from_closes: daily closes ending at T, reported as RATIOS only. yfinance
  back-adjusts old prices for splits and dividends that happened later, so an
  absolute price would carry post-T information; returns, drawdown, volatility and
  beta inside the window are unchanged by those adjustments.

The math is pure; fundamentals_as_of / market_state_as_of are thin network wrappers.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from datetime import date, datetime, timedelta

# US domestic filers (10-K/10-Q) and foreign private issuers (20-F/40-F annual,
# 6-K interim), with their amendments.
PERIODIC_FORMS = frozenset({
    "10-K", "10-Q", "10-K/A", "10-Q/A",
    "20-F", "40-F", "6-K", "20-F/A", "40-F/A", "6-K/A",
})

GAAP, IFRS = "us-gaap", "ifrs-full"

REVENUE_CONCEPTS = (
    (GAAP, "Revenues"),
    (GAAP, "RevenueFromContractWithCustomerExcludingAssessedTax"),
    (GAAP, "RevenueFromContractWithCustomerIncludingAssessedTax"),
    (GAAP, "SalesRevenueNet"),
    (IFRS, "Revenue"),
    (IFRS, "RevenueFromContractsWithCustomers"),
)

# Unit kinds: "money" = any ISO currency (USD, EUR, TWD...); "per_share" = <ccy>/shares.
# (label, (taxonomy, concept)..., unit kind) — period ("flow") items. IFRS net income
# is the amount attributable to owners of the parent, the equivalent of NetIncomeLoss;
# plain ProfitLoss also includes non-controlling interests and is not used.
FLOW_ITEMS = (
    ("Revenue", REVENUE_CONCEPTS, "money"),
    ("Operating income", ((GAAP, "OperatingIncomeLoss"),
                          (IFRS, "ProfitLossFromOperatingActivities")), "money"),
    ("Net income", ((GAAP, "NetIncomeLoss"),
                    (IFRS, "ProfitLossAttributableToOwnersOfParent")), "money"),
    ("Diluted EPS", ((GAAP, "EarningsPerShareDiluted"),
                     (IFRS, "DilutedEarningsLossPerShare")), "per_share"),
)

# Point-in-time ("instant") balance-sheet items.
INSTANT_ITEMS = (
    ("Total assets", ((GAAP, "Assets"), (IFRS, "Assets")), "money"),
    ("Total liabilities", ((GAAP, "Liabilities"), (IFRS, "Liabilities")), "money"),
    ("Stockholders' equity", ((GAAP, "StockholdersEquity"),
                              (IFRS, "EquityAttributableToOwnersOfParent")), "money"),
    ("Cash and equivalents", ((GAAP, "CashAndCashEquivalentsAtCarryingValue"),
                              (IFRS, "CashAndCashEquivalents")), "money"),
    ("Long-term debt", ((GAAP, "LongTermDebt"), (GAAP, "LongTermDebtNoncurrent"),
                        (IFRS, "LongtermBorrowings")), "money"),
)

_UNIT_PATTERNS = {
    "money": re.compile(r"^[A-Z]{3}$"),
    "per_share": re.compile(r"^[A-Z]{3}/shares$"),
}

ANNUAL_DAYS = (350, 380)
QUARTER_DAYS = (80, 100)

TRADING_DAYS = {"1-month": 21, "3-month": 63, "12-month": 252}
MIN_CLOSES = 64          # at least ~3 months of history for any market ratio


# ── fundamentals ─────────────────────────────────────────────────────────────

def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def _known_facts(facts: dict, concepts, unit_kind: str, as_of: str) -> tuple[str, list]:
    """Facts filed by as_of for these (taxonomy, concept) pairs, in ONE currency.

    Many foreign filers report in their own currency plus a USD "convenience
    translation" of the latest year. The reporting currency is the one with the
    most facts known by as_of; every figure for this item uses it, so growth is
    never computed across currencies. Returns (unit, [(concept, fact), ...])."""
    pattern = _UNIT_PATTERNS[unit_kind]
    all_facts = (facts or {}).get("facts") or {}
    by_unit: dict[str, list] = {}
    for taxonomy, concept in concepts:
        units = ((all_facts.get(taxonomy) or {}).get(concept) or {}).get("units") or {}
        for unit, rows in units.items():
            if not pattern.match(unit):
                continue
            for fact in rows or []:
                if (fact.get("form") in PERIODIC_FORMS and fact.get("end")
                        and str(fact.get("filed", "")) <= as_of
                        and fact.get("val") is not None):
                    by_unit.setdefault(unit, []).append((concept, fact))
    if not by_unit:
        return "", []
    counts = Counter({unit: len(rows) for unit, rows in by_unit.items()})
    unit = max(counts, key=lambda u: (counts[u], u != "USD"))
    return unit, by_unit[unit]


def _with_duration(known, bounds):
    low, high = bounds
    return [(c, f) for c, f in known
            if f.get("start") and low <= _days(f["start"], f["end"]) <= high]


def _latest(known):
    """Latest period; for the same period, the latest filing known by as_of."""
    return max(known, key=lambda cf: (cf[1]["end"], cf[1]["filed"])) if known else None


def _fmt_value(val) -> str:
    if isinstance(val, float) and not val.is_integer():
        return f"{val:,.2f}"
    return f"{int(val):,}"


def _source(fact: dict) -> str:
    return f"[{fact['form']} filed {fact['filed']}, accession {fact.get('accn', '')}]"


def _citation(concept: str, fact: dict) -> dict:
    return {"concept": concept, "period_end": fact["end"], "value": fact["val"],
            "source_form": fact["form"], "source_filed": fact["filed"],
            "accession": fact.get("accn", "")}


def fundamentals_from_facts(facts: dict, as_of: str) -> dict:
    lines: list[str] = []
    citations: list[dict] = []
    annual: dict[str, tuple[str, dict]] = {}
    instant: dict[str, tuple[str, dict]] = {}
    units: dict[str, str] = {}

    for label, concepts, unit_kind in FLOW_ITEMS:
        unit, known = _known_facts(facts, concepts, unit_kind, as_of)
        year = _latest(_with_duration(known, ANNUAL_DAYS))
        if year:
            concept, fact = year
            annual[label] = year
            units[label] = unit
            lines.append(f"{label} (fiscal year ended {fact['end']}): "
                         f"{_fmt_value(fact['val'])} {unit} {_source(fact)}")
            citations.append(_citation(concept, fact))
            if label == "Revenue":
                prior = _latest([
                    (c, f) for c, f in _with_duration(known, ANNUAL_DAYS)
                    if 350 <= _days(f["end"], fact["end"]) <= 380
                ])
                if prior and prior[1]["val"]:
                    growth = fact["val"] / prior[1]["val"] - 1
                    lines.append(f"Revenue growth vs prior fiscal year: {growth * 100:+.1f}% "
                                 f"(prior fiscal year ended {prior[1]['end']}: "
                                 f"{_fmt_value(prior[1]['val'])} {unit} {_source(prior[1])})")
                    citations.append(_citation(prior[0], prior[1]))
        quarter = _latest(_with_duration(known, QUARTER_DAYS))
        if quarter and (not year or quarter[1]["end"] > year[1]["end"]):
            concept, fact = quarter
            lines.append(f"{label} (latest quarter ended {fact['end']}): "
                         f"{_fmt_value(fact['val'])} {unit} {_source(fact)}")
            citations.append(_citation(concept, fact))

    for label, concepts, unit_kind in INSTANT_ITEMS:
        unit, known = _known_facts(facts, concepts, unit_kind, as_of)
        latest = _latest(known)
        if latest:
            concept, fact = latest
            instant[label] = latest
            units[label] = unit
            lines.append(f"{label} (as of {fact['end']}): "
                         f"{_fmt_value(fact['val'])} {unit} {_source(fact)}")
            citations.append(_citation(concept, fact))

    revenue = annual.get("Revenue")
    for label, name in (("Operating income", "Operating margin"), ("Net income", "Net margin")):
        item = annual.get(label)
        if (revenue and item and item[1]["end"] == revenue[1]["end"] and revenue[1]["val"]
                and units.get(label) == units.get("Revenue")):
            margin = item[1]["val"] / revenue[1]["val"]
            lines.append(f"{name} (fiscal year ended {revenue[1]['end']}): {margin * 100:.1f}%")

    assets, liabilities = instant.get("Total assets"), instant.get("Total liabilities")
    if (assets and liabilities and assets[1]["end"] == liabilities[1]["end"] and assets[1]["val"]
            and units.get("Total assets") == units.get("Total liabilities")):
        lines.append(f"Liabilities to assets (as of {assets[1]['end']}): "
                     f"{liabilities[1]['val'] / assets[1]['val']:.2f}")

    out = {"as_of": as_of, "source_type": "sec",
           "provider": "SEC EDGAR XBRL company facts (filed on or before as_of)",
           "citations": citations}
    if lines:
        out["summary"] = "\n".join(lines)
    return out


def fundamentals_as_of(ticker: str, as_of: str) -> dict:
    try:
        from backend.edgar_live import get_company_facts
    except ImportError:  # pragma: no cover - flat import path
        from edgar_live import get_company_facts
    facts = get_company_facts(ticker)
    if not facts:
        return {"error": f"XBRL company facts unavailable for {ticker}"}
    out = fundamentals_from_facts(facts, as_of)
    out["ticker"] = ticker.upper()
    return out


# ── debt and leverage ────────────────────────────────────────────────────────

_LT_NONCURRENT = ((GAAP, "LongTermDebtNoncurrent"), (GAAP, "LongTermDebtAndCapitalLeaseObligations"))
_LT_CURRENT = ((GAAP, "LongTermDebtCurrent"), (GAAP, "LongTermDebtAndCapitalLeaseObligationsCurrent"))
_LT_TOTAL = ((GAAP, "LongTermDebt"), (IFRS, "LongtermBorrowings"))
_SHORT_TERM = ((GAAP, "ShortTermBorrowings"), (GAAP, "CommercialPaper"), (IFRS, "ShorttermBorrowings"))
_INTEREST = ((GAAP, "InterestExpense"), (GAAP, "InterestExpenseNonoperating"), (GAAP, "InterestExpenseDebt"),
             (GAAP, "InterestAndDebtExpense"), (IFRS, "FinanceCosts"))
_OPERATING = ((GAAP, "OperatingIncomeLoss"), (IFRS, "ProfitLossFromOperatingActivities"))
_EQUITY = ((GAAP, "StockholdersEquity"), (IFRS, "EquityAttributableToOwnersOfParent"))
_CASH = ((GAAP, "CashAndCashEquivalentsAtCarryingValue"), (IFRS, "CashAndCashEquivalents"))
_STATEMENT_DATES = ((GAAP, "Assets"), (IFRS, "Assets"))


def _at(known, end: str):
    """The latest filing's figure for a balance-sheet date; concepts in the order given."""
    return _latest([cf for cf in known if cf[1]["end"] == end])


def _first_concept(facts, concepts, as_of, pick):
    """One figure from the first concept that has one (later concepts are alternatives,
    not parts, so they are never mixed)."""
    for concept in concepts:
        unit, known = _known_facts(facts, (concept,), "money", as_of)
        found = pick(known)
        if found:
            return unit, found
    return "", None


def debt_from_facts(facts: dict, as_of: str) -> dict:
    """Debt, interest and leverage from XBRL facts filed by as_of. Every computed figure
    states its inputs; figures from different dates or currencies are never combined."""
    lines: list[str] = []
    out_facts: list[dict] = []
    used: list[dict] = []

    def add(name, label, value, unit, period, shown_period, how="", source=None) -> None:
        shown = f"{_fmt_value(value)} {unit}" if unit not in ("x", "ratio") else (
            f"{value:.1f} times" if unit == "x" else f"{value:.2f}")
        lines.append(f"{label} ({shown_period}): {shown}" + (f" = {how}" if how else "")
                     + (f" {_source(source)}" if source else ""))
        out_facts.append({"name": name, "value": value, "unit": unit, "period": period})
        if source:
            used.append(source)

    statement = _latest(_known_facts(facts, _STATEMENT_DATES, "money", as_of)[1])
    newest_end = statement[1]["end"] if statement else as_of

    def current_enough(end: str, days: int) -> bool:
        return _days(end, newest_end) <= days   # a company that stopped reporting an item has no figure

    latest_ends = []
    for concept in _LT_NONCURRENT + _LT_TOTAL:
        latest = _latest(_known_facts(facts, (concept,), "money", as_of)[1])
        if latest and current_enough(latest[1]["end"], 200):
            latest_ends.append(latest[1]["end"])
    total = None
    if latest_ends:
        end = max(latest_ends)
        parts: list[tuple[str, dict]] = []
        unit, noncurrent = _first_concept(facts, _LT_NONCURRENT, as_of, lambda k: _at(k, end))
        if noncurrent:
            parts.append(("long-term debt", noncurrent[1]))
            u, current = _first_concept(facts, _LT_CURRENT, as_of, lambda k: _at(k, end))
            if current and u == unit:
                parts.append(("current maturities", current[1]))
        else:
            unit, whole = _first_concept(facts, _LT_TOTAL, as_of, lambda k: _at(k, end))
            if whole:
                parts.append(("long-term debt including current maturities", whole[1]))
        u, short = _first_concept(facts, _SHORT_TERM, as_of, lambda k: _at(k, end))
        if short and u == unit and parts:
            parts.append(("short-term borrowings", short[1]))
        if parts:
            total = sum(f["val"] for _, f in parts)
            add("total_debt", "Total debt", total, unit, end, f"as of {end}",
                " + ".join(f"{label} {_fmt_value(f['val'])}" for label, f in parts), parts[0][1])
            u, equity = _first_concept(facts, _EQUITY, as_of, lambda k: _at(k, end))
            if equity and u == unit and equity[1]["val"] > 0:
                add("debt_to_equity", "Debt to equity", total / equity[1]["val"], "ratio", end, f"as of {end}",
                    f"total debt / stockholders' equity {_fmt_value(equity[1]['val'])}")
            u, cash = _first_concept(facts, _CASH, as_of, lambda k: _at(k, end))
            if cash and u == unit:
                add("cash", "Cash and equivalents", cash[1]["val"], unit, end, f"as of {end}", source=cash[1])

    def annual(known):
        return _latest(_with_duration(known, ANNUAL_DAYS))

    candidates = []
    for concept in _INTEREST:
        unit, known = _known_facts(facts, (concept,), "money", as_of)
        found = annual(known)
        if found and found[1]["val"] > 0 and current_enough(found[1]["end"], 460):
            candidates.append((found[1]["end"], unit, found))
    if candidates:
        end, unit, interest = max(candidates, key=lambda c: c[0])
        add("interest_expense", "Interest expense", interest[1]["val"], unit, f"FY{end}",
            f"fiscal year ended {end}", source=interest[1])
        u, operating = _first_concept(facts, _OPERATING, as_of,
                                      lambda k: _latest([cf for cf in _with_duration(k, ANNUAL_DAYS) if cf[1]["end"] == end]))
        if operating and u == unit:
            add("interest_coverage", "Interest coverage", operating[1]["val"] / interest[1]["val"], "x", f"FY{end}",
                f"fiscal year ended {end}",
                f"operating income {_fmt_value(operating[1]['val'])} / interest expense {_fmt_value(interest[1]['val'])}")

    out = {"as_of": as_of, "source_type": "sec", "provider": "SEC EDGAR XBRL company facts"}
    if lines:
        newest = max(used, key=lambda f: f["filed"])
        out.update({"summary": "\n".join(lines), "facts": out_facts, "form": newest["form"], "filed": newest["filed"],
                    "accession": newest.get("accn", ""), "report_date": max((f["period"] for f in out_facts if f["period"][:2] != "FY"), default=""),
                    "latest_statement": statement[1]["end"] if statement else ""})
    return out


def debt_as_of(ticker: str, as_of: str | None = None) -> dict:
    from backend.edgar_live import _archive_base, _cik_from_ticker, get_company_facts
    facts = get_company_facts(ticker)
    if not facts:
        return {"error": f"XBRL company facts unavailable for {ticker}"}
    out = debt_from_facts(facts, as_of or date.today().isoformat())
    out["ticker"] = ticker.upper()
    cik = _cik_from_ticker(ticker)
    if out.get("accession") and cik:
        out["url"] = _archive_base(out["accession"], cik)
    return out


# ── market state ─────────────────────────────────────────────────────────────

def _upto(series, as_of: str):
    import pandas as pd

    s = series.dropna()
    index = pd.DatetimeIndex(s.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    s = pd.Series(s.values, index=index.normalize())
    return s[s.index <= pd.Timestamp(as_of)]


def market_from_closes(stock, spy, as_of: str) -> dict:
    out = {"as_of": as_of, "source_type": "market",
           "provider": "daily closes ending at as_of (ratios only)"}
    s = _upto(stock, as_of)
    if len(s) < MIN_CLOSES:
        return out
    m = _upto(spy, as_of)

    last = s.index[-1].date().isoformat()
    lines = [f"Daily closes through {last}. Absolute prices are withheld: they are "
             "back-adjusted for later splits and dividends."]
    for label, n in TRADING_DAYS.items():
        if len(s) > n:
            lines.append(f"{label} return: {(s.iloc[-1] / s.iloc[-1 - n] - 1) * 100:+.1f}%")
    if len(s) > 252 and len(m) > 252:
        rel = (s.iloc[-1] / s.iloc[-253] - 1) - (m.iloc[-1] / m.iloc[-253] - 1)
        lines.append(f"12-month return vs SPY: {rel * 100:+.1f} percentage points")

    window = s.iloc[-252:]
    lines.append(f"Drawdown from 52-week high: {(s.iloc[-1] / window.max() - 1) * 100:+.1f}%")

    returns = window.pct_change().dropna()
    if len(returns) > 1:
        lines.append(f"Annualized volatility (1 year): "
                     f"{returns.std() * math.sqrt(252) * 100:.1f}%")

    joined = returns.to_frame("stock").join(
        m.iloc[-253:].pct_change().rename("spy"), how="inner").dropna()
    if len(joined) >= MIN_CLOSES - 1 and joined["spy"].var() > 0:
        beta = joined["stock"].cov(joined["spy"]) / joined["spy"].var()
        lines.append(f"Beta vs SPY (1 year): {beta:.2f}")

    out["last_close_date"] = last
    out["summary"] = "\n".join(lines)
    return out


def _daily_closes(ticker: str, start: str, end: str):
    import yfinance as yf

    return yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)["Close"]


def market_state_as_of(ticker: str, as_of: str) -> dict:
    end_day = datetime.strptime(as_of, "%Y-%m-%d").date()
    start = (end_day - timedelta(days=400)).isoformat()
    end = (end_day + timedelta(days=1)).isoformat()      # yfinance end is exclusive
    stock = _daily_closes(ticker, start, end)
    spy = _daily_closes("SPY", start, end)
    out = market_from_closes(stock, spy, as_of)
    out["ticker"] = ticker.upper()
    return out
