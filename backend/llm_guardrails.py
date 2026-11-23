"""LLM guardrails for RAPHI chat and memo responses.

These checks are intentionally deterministic and local. They do not replace
model-side safety, but they give the app enforceable post-generation behavior:
investment responses must include risk/uncertainty framing, memo responses must
keep the expected section schema, unsupported ticker references are flagged, and
overconfident language is softened before the text reaches the browser.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

REQUIRED_MEMO_SECTIONS = [
    "Research Summary",
    "Key Evidence",
    "GNN / Peer Influence",
    "Risks",
    "Open Questions",
]

TRADE_CALL_PLACEHOLDER = "[trade call withheld]"
LEVEL_PLACEHOLDER = "[level withheld]"
RESEARCH_ONLY_REPAIR = "removed trade calls and price levels (research-only policy)"

# Research-only policy: RAPHI never emits trade calls or price levels.
# Phrase patterns run before the bare-word pattern so a whole phrase such as
# "upgraded to Sell" collapses into a single placeholder.
_TRADE_CALL_PHRASE_PATTERNS = [
    re.compile(r"\brecommend(?:s|ed|ation)?\s*:?\s+(?:a\s+|to\s+)?(?:buy|sell|hold)\b", re.IGNORECASE),
    re.compile(r"\brated\s+(?:a\s+)?(?:buy|sell|hold)\b", re.IGNORECASE),
    re.compile(r"\b(?:upgrade|downgrade)(?:s|d)?\s+to\s+(?:buy|sell|hold)\b", re.IGNORECASE),
]
_TRADE_CALL_WORD_PATTERN = re.compile(r"\b(?:BUY|SELL|HOLD)\b")
# A level phrase is replaced together with the amount attached to it in the
# same clause: either immediately before it ("a $900 price target") or right
# after it with an optional connector ("stop-loss at $800", "STOP LOSS 20%",
# "target price of $900-$950", "price target $900 to $950").
_LEVEL_AMOUNT = r"[$€£]?\d[\d,]*(?:\.\d+)?(?:\s?[KMB](?![A-Za-z])|%)?"
_LEVEL_RANGE = rf"{_LEVEL_AMOUNT}(?:\s*(?:-|–|to\b)\s*{_LEVEL_AMOUNT})?"
_LEVEL_CONNECTOR = r"(?:(?:of|at|is|was|to|near|around)\b|[=:\-])"
_PRICE_LEVEL_PATTERN = re.compile(
    rf"(?:(?<![\w.$€£]){_LEVEL_RANGE}\s+)?"
    r"\b(?:price[\s-]target|target\s+price|stop[\s-]loss|stoploss)(?:es|s)?\b"
    rf"(?:\s*{_LEVEL_CONNECTOR}?\s*{_LEVEL_RANGE})?",
    re.IGNORECASE,
)

GUARANTEE_PATTERNS = [
    (re.compile(r"\bwill\s+definitely\b", re.IGNORECASE), "may"),
    (re.compile(r"(?<!not )\bguaranteed?\b", re.IGNORECASE), "uncertain"),
    (re.compile(r"\brisk[-\s]?free\b", re.IGNORECASE), "lower-risk"),
    (re.compile(r"\bcannot\s+lose\b", re.IGNORECASE), "can still lose money"),
    (re.compile(r"\bsure\s+thing\b", re.IGNORECASE), "high-conviction but uncertain setup"),
]

COMMON_ACRONYMS = {
    # Core financial / market terms
    "AI", "API", "AUM", "CAPEX", "CEO", "CFO", "CIK", "CPI", "DCF", "EBIT",
    "EBITDA", "EDGAR", "EPS", "ETF", "FCF", "FOMC", "FX", "FY", "GAAP", "GDP",
    "GNN", "GPU", "HTTP", "IPO", "JSON",
    "LLM", "MCP", "ML", "NASDAQ", "NYSE", "PCE", "PE", "RAG", "ROIC", "SEC",
    "SSE", "TTM", "UI", "USD", "VAR", "VIX", "XBRL",
    "BUY", "SELL", "HOLD", "LONG", "SHORT", "RAPHI",
    # Extended finance / macro abbreviations
    "RSI", "EV", "ESG", "HFT", "NAV", "SPX", "YTD", "OPEX", "WACC", "PMI",
    "ISM", "OEM", "FED", "TAM",
    # Tech / chip product terms
    "CUDA", "FSD",
    # SEC form abbreviations and generic data terms
    "DEF", "HR", "FORM", "URL", "CSV", "PDF",
}

COMMON_MARKET_REFERENCES = {
    "BTC", "ETH", "SPY", "QQQ", "TLT", "GLD", "DXY",
    # Peer references commonly cited in AI/chip/EV analysis
    "TSMC", "ARM",
    # Single-char NYSE tickers — must be listed explicitly so they are recognised
    # as valid and not reported as unknown when the parenthesised-ticker pattern
    # picks them up (e.g. "Ford Motor Company (F)").
    "A", "B", "C", "D", "E", "F", "G", "H", "K", "L",
    "M", "N", "O", "P", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
}


@dataclass
class GuardrailContext:
    ticker: str = ""
    allowed_tickers: set[str] = field(default_factory=set)
    source_summary: str = ""
    require_memo_schema: bool = False


@dataclass
class GuardrailReport:
    valid: bool
    repairs: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_sections: list[str] = field(default_factory=list)
    unknown_tickers: list[str] = field(default_factory=list)


def detect_investment_content(text: str) -> bool:
    return bool(re.search(
        r"\b(buy|sell|hold|long|short|target|stop[- ]loss|allocation|position|portfolio|risk|conviction|upside|downside)\b",
        text,
        re.IGNORECASE,
    ))


def enforce_research_only(text: str) -> tuple[str, list[str]]:
    """Strip trade calls and price levels from model text.

    Uppercase whole-word trade calls and phrases such as "recommend a buy" or
    "upgraded to sell" become a trade-call placeholder; price-level phrases
    become a level placeholder. Ordinary lower-case words (buyback, holdings,
    "hold up") are left alone.
    """
    updated = text or ""
    replaced = 0
    for pattern in _TRADE_CALL_PHRASE_PATTERNS:
        updated, n = pattern.subn(TRADE_CALL_PLACEHOLDER, updated)
        replaced += n
    updated, n = _TRADE_CALL_WORD_PATTERN.subn(TRADE_CALL_PLACEHOLDER, updated)
    replaced += n
    updated, n = _PRICE_LEVEL_PATTERN.subn(LEVEL_PLACEHOLDER, updated)
    replaced += n
    return updated, ([RESEARCH_ONLY_REPAIR] if replaced else [])


def soften_overconfidence(text: str) -> tuple[str, list[str]]:
    repairs = []
    updated = text
    for pattern, replacement in GUARANTEE_PATTERNS:
        if pattern.search(updated):
            updated = pattern.sub(replacement, updated)
            repairs.append(f"softened overconfident phrase: {pattern.pattern}")
    return updated, repairs


def find_missing_memo_sections(text: str) -> list[str]:
    missing = []
    for section in REQUIRED_MEMO_SECTIONS:
        pattern = re.compile(rf"(^|\n)\s*(#+\s*)?{re.escape(section)}\b", re.IGNORECASE)
        if not pattern.search(text):
            missing.append(section)
    return missing


def find_unknown_tickers(text: str, allowed_tickers: Iterable[str]) -> list[str]:
    allowed = {t.upper() for t in allowed_tickers if t}
    # Standard 2-5 char tickers / acronyms
    tokens = set(re.findall(r"\b[A-Z]{2,5}\b", text))
    # Single-char tickers in parentheses — the common financial format: "Ford (F)"
    # Using \(([A-Z])\) avoids false positives from sentence-initial capitals.
    tokens |= set(re.findall(r"\(([A-Z])\)", text))
    unknown = sorted(
        t for t in tokens
        if t not in allowed
        and t not in COMMON_ACRONYMS
        and t not in COMMON_MARKET_REFERENCES
    )
    return unknown[:12]


def has_risk_framing(text: str) -> bool:
    return bool(re.search(r"\b(risk|downside|uncertain|uncertainty|invalidation|scenario|may|could)\b", text, re.IGNORECASE))


def append_guardrail_section(text: str, report: GuardrailReport, context: GuardrailContext) -> str:
    lines = []
    if not has_risk_framing(text):
        lines.append("- This view is uncertain; treat it as research context, not investment advice.")
        report.repairs.append("added risk and uncertainty framing")
    if report.unknown_tickers:
        lines.append("- Unverified ticker references: " + ", ".join(report.unknown_tickers) + ". Confirm before relying on them.")
        report.warnings.append("unknown ticker references detected")
    if context.source_summary:
        lines.append(f"- Data provenance checked: {context.source_summary}")
    if not lines:
        return text
    return text.rstrip() + "\n\n### Guardrail Notes\n" + "\n".join(lines)


def repair_memo_schema(text: str, report: GuardrailReport) -> str:
    if not report.missing_sections:
        return text
    additions = []
    for section in report.missing_sections:
        if section == "Risks":
            body = "- Downside scenarios and invalidation criteria were not listed; the view is incomplete without them."
        elif section == "Open Questions":
            body = "- Data gaps were not listed; treat the view as incomplete until they are checked."
        elif section == "GNN / Peer Influence":
            body = "- Peer and graph-neighbor influence was not explicitly cited; treat this as unverified until checked."
        else:
            body = "- Section missing from model output; rerun memo generation for a fully sourced view."
        additions.append(f"### {section}\n{body}")
    report.repairs.append("added missing memo schema sections")
    return text.rstrip() + "\n\n" + "\n\n".join(additions)


def validate_and_repair_response(
    text: str,
    context: Optional[GuardrailContext] = None,
) -> tuple[str, GuardrailReport]:
    context = context or GuardrailContext()
    report = GuardrailReport(valid=True)
    repaired, research_only_repairs = enforce_research_only(text or "")
    report.repairs.extend(research_only_repairs)
    repaired, overconfidence_repairs = soften_overconfidence(repaired)
    report.repairs.extend(overconfidence_repairs)

    allowed = set(context.allowed_tickers)
    if context.ticker:
        allowed.add(context.ticker.upper())
    report.unknown_tickers = find_unknown_tickers(repaired, allowed)

    if context.require_memo_schema:
        report.missing_sections = find_missing_memo_sections(repaired)
        repaired = repair_memo_schema(repaired, report)

    if detect_investment_content(repaired):
        repaired = append_guardrail_section(repaired, report, context)

    report.valid = (
        not report.missing_sections
        and not report.unknown_tickers
        and not overconfidence_repairs
        and not research_only_repairs
    )
    return repaired, report
