"""Dispatch only: an EvidenceRequest (an evidence kind, never a tool name) goes to its
adapter, then its normalizer, bounded in time. How evidence is fetched, worded and judged
lives in raphi/evidence.

Retrieval fails loudly: when no evidence could be retrieved, the result carries a
typed EvidenceUnavailable and an explicit observation saying so — never metadata
or a cover page dressed up as evidence."""
from __future__ import annotations

import os
import threading
from datetime import date

from raphi.evidence import adapters, normalizer
from raphi.evidence.adapters import AS_OF_EVENT_DAYS, AS_OF_FILING_DAYS, _pick_filing, _search_exhibits  # noqa: F401
from raphi.evidence.normalizer import (  # noqa: F401
    _IDENTIFIER_KEYS, _filing_url, _format_record, _is_empty_result, _is_metadata_only, _record_lines, _summarize,
    evidence_sources,
)
from raphi.evidence.passages import (  # noqa: F401
    PHRASE_SCORE, _clip_to_sentences, _extract_passages, _find_passages, _focus_patterns, _is_strong_match,
)
from raphi.evidence.result import (  # noqa: F401
    UNAVAILABLE_REASONS, EvidenceUnavailable, ResolvedEvidence, unavailable_observation,
    unavailable_result as _unavailable,
)
from raphi.orchestrators.tool_executor import call_tool

EVIDENCE_KINDS = {
    "filing_disclosure", "financial_fundamentals", "material_events",
    "market_state", "model_signal", "portfolio_context", "web_research",
    "filing_search", "debt_and_leverage", "news",
}

# The kinds the reasoning brain may request. model_signal is excluded: it makes a
# hidden extra Claude call (the filing classifier) and returns a directional
# signal, which is not evidence about a disclosure.
BRAIN_OFFERED_KINDS = EVIDENCE_KINDS - {"model_signal"}
# Training and exam runs (fixed answers, usually dated) keep the kinds they were built
# with; today's web would also leak what happened after the question's date.
FIXED_ANSWER_KINDS = frozenset({
    "filing_disclosure", "financial_fundamentals", "material_events", "market_state", "portfolio_context"})

# Kinds that only have a CURRENT data source (the user's live portfolio, the live
# model signal). For an as_of query they fail loudly instead of leaking
# post-as_of information.
NO_POINT_IN_TIME_SOURCE = frozenset({"portfolio_context", "model_signal", "web_research", "filing_search", "news"})

DEFAULT_TIMEOUT_S = 30.0


def _today() -> str:
    return date.today().isoformat()


def _tools(name, **kwargs):
    return call_tool(name, **kwargs)


def _resolve_filing(request, as_of: str | None = None) -> ResolvedEvidence:
    return normalizer.normalize_filing(adapters.filing_text(request, as_of, _tools))


def _resolve_web(request, as_of: str | None = None) -> ResolvedEvidence:
    return normalizer.normalize_web(adapters.web_research(request, as_of, _tools, day=_today()))


def _route(adapter, normalize):
    return lambda request, as_of=None: normalize(adapter(request, as_of, _tools))


def _tool_route(adapter):
    return _route(adapter, normalizer.normalize_tool)


_ROUTES = {
    "filing_disclosure":      lambda request, as_of=None: _resolve_filing(request, as_of),
    "financial_fundamentals": _tool_route(adapters.financial_fundamentals),
    "material_events":        _tool_route(adapters.material_events),
    "market_state":           _tool_route(adapters.market_state),
    "model_signal":           _tool_route(adapters.model_signal),
    "portfolio_context":      _tool_route(adapters.portfolio_context),
    "filing_search":          _route(adapters.filing_search, normalizer.normalize_filing_search),
    "debt_and_leverage":      _route(adapters.debt_and_leverage, normalizer.normalize_debt),
    "news":                   _route(adapters.news, normalizer.normalize_news),
    "web_research":           lambda request, as_of=None: _resolve_web(request, as_of),
}


def evidence_timeout_s() -> float:
    try:
        value = float(os.environ.get("RAPHI_EVIDENCE_TIMEOUT_S", "") or DEFAULT_TIMEOUT_S)
    except ValueError:
        return DEFAULT_TIMEOUT_S
    return value if value > 0 else DEFAULT_TIMEOUT_S


def resolve(request, state) -> ResolvedEvidence:
    """Fetch the evidence, bounded in time: a hung source becomes EVIDENCE UNAVAILABLE.
    The abandoned fetch is left on a daemon thread, which cannot block shutdown."""
    limit, box = evidence_timeout_s(), {}

    def work() -> None:
        try:
            box["result"] = _resolve(request, state)
        except BaseException as exc:   # re-raised below, on the caller's thread
            box["error"] = exc

    worker = threading.Thread(target=work, name=f"evidence-{request.kind}", daemon=True)
    worker.start()
    worker.join(limit)
    if "error" in box:
        raise box["error"]
    if "result" in box:
        return box["result"]
    return _unavailable(request.kind, request.subject, "timed_out",
                        f"the source did not answer within {limit:g} seconds")


def _resolve(request, state) -> ResolvedEvidence:
    route = _ROUTES.get(request.kind)
    if route is None:
        return _unavailable(request.kind, request.subject, "unknown_kind",
                            f"evidence type {request.kind!r} is not in the evidence ontology")
    as_of = getattr(state, "as_of", None)
    if as_of and request.kind in NO_POINT_IN_TIME_SOURCE:
        return _unavailable(request.kind, request.subject, "not_point_in_time",
                            f"no source for {request.kind} as of {as_of} exists yet; "
                            "current data would leak information from after that date")
    return route(request, as_of)
